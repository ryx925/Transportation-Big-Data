"""Train the corrected 10 m highway DQN architecture on occluded urban scenes."""
from pathlib import Path
from functools import partial
from contextlib import contextmanager
import argparse
import hashlib
import json
import os
import random
import shutil
import time
import traceback

import numpy as np
import torch
import yaml
from adapter import UrbanSearchEnv,DATASET,ROOT,load_split
from sb3_custom.custom_dqn_algorithm import CustomDQN as AuthorDQN
from sb3_custom.policies import LocalGlobalSoftmaxScalingPolicy
from stable_baselines3.common.vec_env import SubprocVecEnv,DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

DEFAULT_STEPS=2918604  # Actual corrected-budget 10 m highway run.


class CustomDQN(AuthorDQN):
    def train(self,gradient_steps,batch_size=100):
        super().train(gradient_steps,batch_size)
        # SB3 log dumping clears name_to_value between episodes. Retain the last
        # actually computed loss without changing optimization or inventing data.
        loss=float(self.logger.name_to_value.get('train/loss',float('nan')))
        if np.isfinite(loss):self.last_finite_loss=loss


def write_json(path,value):
    path=Path(path)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def make_env(rank,output):
    env=UrbanSearchEnv(split='train',online=True)
    env.reset(seed=1234+rank)
    return Monitor(env,str(output/f'env_{rank:02d}.monitor.csv'),
                   info_keywords=('cwp','path_m','road_coverage','n_objects','target_fraction'))


@contextmanager
def isolated_rng():
    saved=random.getstate(),np.random.get_state(),torch.get_rng_state()
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(saved[0]);np.random.set_state(saved[1]);torch.set_rng_state(saved[2])
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)


def evaluate(model,split,count=None,deterministic=True,progress=None):
    count=len(load_split(split)['scenario_seed']) if count is None else count
    records=[]
    with isolated_rng():
        random.seed(1234);np.random.seed(1234);torch.manual_seed(1234)
        envs=[UrbanSearchEnv(split=split) for _ in range(min(12,count))]
        try:
            for offset in range(0,count,len(envs)):
                active=[]
                for j,i in enumerate(range(offset,min(offset+len(envs),count))):
                    obs,info=envs[j].reset(seed=1234+i,options={'scenario_index':i})
                    active.append([j,i,obs,0,{t:None for t in (100,200,300,375,500,600,750)},0,int(info['cw'])])
                while active:
                    batch={k:np.stack([row[2][k] for row in active]) for k in active[0][2]}
                    actions,_,_=model.predict(batch,deterministic=deterministic)
                    next_active=[]
                    for row,action in zip(active,actions):
                        j,i,_,steps,milestones,invalid,initial_found=row
                        env=envs[j]
                        old=env.drone.position.copy()
                        obs,_,done,trunc,info=env.step(int(action))
                        invalid+=int(int(action)<4 and np.array_equal(old,env.drone.position))
                        steps+=1
                        if steps in milestones:milestones[steps]=float(info['cwp'])
                        if done or trunc:
                            for k in milestones:
                                if milestones[k] is None:milestones[k]=float(info['cwp'])
                            records.append({'scenario_index':i,'scenario_seed':int(info['scenario_seed']),
                                'n_objects':int(info['n_objects']),'target_fraction':float(info['target_fraction']),
                                'initial_found':initial_found,'found':int(info['cw']),
                                'found_fraction':float(info['cwp']),'reward':float(info['rew']),
                                'path_m':float(info['path_m']),'steps':steps,
                                'road_coverage':float(info['road_coverage']),'invalid_moves':invalid,
                                'battery_exhausted':bool(info['bat']<=0),'found_at_steps':milestones,
                                'path_rc':env.drone.flight_path.array.tolist()})
                        else:
                            next_active.append([j,i,obs,steps,milestones,invalid,initial_found])
                    active=next_active
                if progress is not None:progress(len(records),count)
        finally:
            for env in envs:env.close()
    records.sort(key=lambda r:r['scenario_index'])
    result={'split':split,'episodes':count,'deterministic':deterministic,'policy':'author_dqn',
        'density_fraction_bounds':[.10,.20],'object_count_bounds_inclusive':json.loads((DATASET/'data/manifest.json').read_text())['object_count_bounds_inclusive'],
        'milestone_rule':'After termination, final found fraction is carried forward'}
    for name in ('found_fraction','reward','path_m','steps','road_coverage','invalid_moves','battery_exhausted'):
        a=np.array([r[name] for r in records],dtype=float)
        result['mean_'+name]=float(a.mean())
        result['std_'+name]=float(a.std(ddof=1)) if len(a)>1 else 0.
    return result,records


class Tracking(BaseCallback):
    def __init__(self,output,target,smoke=False):
        super().__init__()
        self.output,self.target,self.smoke=output,target,smoke
        self.last_status=self.last_eval=self.last_save=0
        self.best=-float('inf')
        self.slot=0
        self.start=time.perf_counter()

    def recovery(self):
        stem=self.output/f'recovery_{self.slot}'
        temporary=self.output/f'recovery_{self.slot}_pending'
        self.model.save(temporary)
        self.model.save_replay_buffer(str(temporary)+'.pkl')
        (temporary.with_suffix('.zip')).replace(stem.with_suffix('.zip'))
        (temporary.with_suffix('.pkl')).replace(stem.with_suffix('.pkl'))
        write_json(self.output/'recovery.json',{'model':stem.name+'.zip','replay':stem.name+'.pkl',
            'timesteps':self.num_timesteps,'gradient_updates':int(self.model._n_updates),
            'weights_optimizer_replay_saved':True,'environment_and_rng_state_saved':False,
            'exact_continuation':False})
        # A directly accessible weights/optimizer checkpoint, as in the highway run.
        shutil.copy2(stem.with_suffix('.zip'),self.output/'checkpoint.zip')
        self.slot=1-self.slot

    def _on_step(self):
        if self.num_timesteps-self.last_status>=1000 or self.num_timesteps>=self.target:
            self.last_status=self.num_timesteps
            loss=float(getattr(self.model,'last_finite_loss',float('nan')))
            episodes=list(self.model.ep_info_buffer)
            state={'status':'running','phase':'replay_warmup' if self.num_timesteps<=self.model.learning_starts else 'learning',
                'pid':os.getpid(),'timesteps':self.num_timesteps,'target_timesteps':self.target,
                'gradient_updates':int(self.model._n_updates),'loss':loss if np.isfinite(loss) else None,
                'elapsed_seconds':time.perf_counter()-self.start,
                'mean_recent_reward':float(np.mean([e['r'] for e in episodes])) if episodes else None,
                'mean_recent_found_fraction':float(np.mean([e['cwp'] for e in episodes])) if episodes else None,
                'recent_object_count_min':min(int(e['n_objects']) for e in episodes) if episodes else None,
                'recent_object_count_max':max(int(e['n_objects']) for e in episodes) if episodes else None}
            write_json(self.output/'status.json',state)
            with (self.output/'progress.jsonl').open('a') as f:f.write(json.dumps(state)+'\n')
            print(json.dumps(state),flush=True)
        if not self.smoke and self.num_timesteps-self.last_save>=50000:
            self.last_save=self.num_timesteps
            self.recovery()
        if not self.smoke and self.num_timesteps-self.last_eval>=10000:
            self.last_eval=self.num_timesteps
            result,_=evaluate(self.model,'validation',deterministic=False)
            result['timesteps']=self.num_timesteps
            with (self.output/'validation.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
            if result['mean_reward']>self.best:
                self.best=result['mean_reward']
                self.model.save(self.output/'best_model')
                write_json(self.output/'best_validation.json',result)
            print('Validation '+json.dumps(result),flush=True)
        # Stop at the requested vector-step boundary, without rollout overshoot.
        # The last partial rollout is not followed by a new optimization block.
        return self.num_timesteps<self.target


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int)
    p.add_argument('--device',default='cuda')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume-from',type=Path,help='Run directory with last_model.zip and last_replay.pkl; --steps is additional transitions')
    args=p.parse_args()
    target=args.steps if args.steps is not None else (514 if args.smoke else DEFAULT_STEPS)
    n=2 if args.smoke else 12
    if target<=32 or target%n:
        p.error('Budget must exceed warmup smoke size and be divisible by n_envs')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    write_json(output/'status.json',{'status':'initializing','pid':os.getpid(),
        'timesteps':0,'target_timesteps':target,'n_envs':n,'smoke':args.smoke})
    torch.set_num_threads(2)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device unavailable')
    params=yaml.safe_load((DATASET/'configs/author_dqn_land.yaml').read_text())['DroneGridEnv-v0']
    settings={k:params[k] for k in ('learning_rate','buffer_size','learning_starts','batch_size',
        'gamma','tau','target_update_interval','train_freq','gradient_steps')}
    baseline=ROOT.parents[1]/'highway_search/runs/highway10m_energy01_7h_20261210/settings.json'
    historical=json.loads(baseline.read_text())
    assert settings==historical['settings']
    kwargs=dict(params['policy_kwargs'])
    kwargs['features_extractor_kwargs']={'verbose':False,**kwargs['features_extractor_kwargs']}
    assert kwargs==historical['policy_kwargs']
    if args.resume_from:
        previous=json.loads((args.resume_from/'settings.json').read_text())
        current=yaml.safe_load((DATASET/'configs/author_env_config_land.yaml').read_text())
        if previous.get('mode')!=('smoke' if args.smoke else 'highway_matched_parameters') or previous.get('n_envs')!=n:
            p.error('Resume requires matching training mode and vector environment count')
        if previous.get('environment_config')!=current or previous.get('policy_kwargs')!=kwargs:
            p.error('Resume requires the same 10 m environment and network configuration')
        if not (args.resume_from/'last_replay.pkl').is_file():p.error('Resume requires a saved replay buffer')
    if args.smoke:
        settings.update(buffer_size=1024,learning_starts=32,batch_size=16,train_freq=4,gradient_steps=1)
    density=json.loads((DATASET/'data/manifest.json').read_text())
    write_json(output/'settings.json',{'mode':'smoke' if args.smoke else 'highway_matched_parameters',
        'steps':target,'budget_unit':'aggregate environment transitions, not episode count',
        'budget_reference':'Corrected 10 m highway run: 2,918,604 transitions',
        'exact_budget_callback':True,'last_partial_rollout_trained':False,
        'n_envs':n,'seed':1234,'device':args.device,'stop_mode':'land','training_from_scratch':args.resume_from is None,
        'settings':settings,'policy_kwargs':kwargs,'exploration_epsilon':0.,
        'density':{'eligible_target_cells':density['eligible_target_cells'],
            'fraction_bounds':density['target_fraction_bounds'],'count_bounds':density['object_count_bounds_inclusive'],
            'rule':density['count_rule']},
        'building_movement_constraint':True,'building_visual_occlusion':True,
        'cell_m':10,'fov_cells':5,'environment_config':yaml.safe_load((DATASET/'configs/author_env_config_land.yaml').read_text()),
        'validation':{'episodes':120,'frequency':10000,'deterministic':False,'selection':'mean_reward'},
        'test':{'episodes':1000,'deterministic':True,'only_after_validation_selection':True},
        'torch':torch.__version__,'stable_baselines3':__import__('stable_baselines3').__version__,
        'gymnasium':__import__('gymnasium').__version__,
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    src=output/'source';src.mkdir()
    files=[Path(__file__),ROOT/'adapter.py',ROOT.parent/'prepare_10m_dataset.py',
           ROOT/'urban10m.py',ROOT/'urban_generation.py',DATASET/'data/manifest.json',
           DATASET/'configs/author_dqn_land.yaml',DATASET/'configs/author_env_config_land.yaml']
    hashes={}
    for f in files:
        shutil.copy2(f,src/f.name);hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    write_json(output/'source_manifest.json',hashes)
    factories=[partial(make_env,i,output) for i in range(n)]
    env=SubprocVecEnv(factories,start_method='spawn') if n>1 else DummyVecEnv(factories)
    model=None
    start=time.perf_counter()
    try:
        additional=target
        if args.resume_from:
            model=CustomDQN.load(args.resume_from/'last_model.zip',env=env,device=args.device)
            model.load_replay_buffer(args.resume_from/'last_replay.pkl')
            target+=model.num_timesteps
            write_json(output/'resume.json',{'source':str(args.resume_from),'restored_steps':model.num_timesteps,
                'restored_updates':model._n_updates,'replay_restored':True,'target_timesteps':target,
                'exact_continuation':False})
        else:
            model=CustomDQN(LocalGlobalSoftmaxScalingPolicy,env,**settings,
                exploration_initial_eps=0.,exploration_final_eps=0.,exploration_fraction=1.,
                policy_kwargs=kwargs,seed=1234,device=args.device,verbose=0)
        before=[t.detach().cpu().clone() for t in model.q_net.parameters()] if args.smoke else None
        assert sum(t.numel() for t in model.q_net.parameters())==2507173
        tracker=Tracking(output,target,args.smoke)
        if args.resume_from:
            tracker.last_status=tracker.last_eval=tracker.last_save=model.num_timesteps
            for name in ['best_model.zip','best_validation.json']:
                if (args.resume_from/name).is_file():shutil.copy2(args.resume_from/name,output/name)
            if (output/'best_validation.json').is_file():tracker.best=json.loads((output/'best_validation.json').read_text())['mean_reward']
        model.learn(total_timesteps=additional,reset_num_timesteps=args.resume_from is None,callback=tracker)
        assert model.num_timesteps==target
        model.save(output/'last_model')
        model.save_replay_buffer(output/'last_replay.pkl')
        loss=float(getattr(model,'last_finite_loss',float('nan')))
        result={'status':'training_complete','smoke':args.smoke,'timesteps':model.num_timesteps,
            'gradient_updates':int(model._n_updates),'loss':loss if np.isfinite(loss) else None,
            'q_network_parameters':sum(t.numel() for t in model.q_net.parameters()),
            'elapsed_seconds':time.perf_counter()-start}
        if args.smoke:
            result['parameters_changed']=any(not torch.equal(a,b.detach().cpu())
                                            for a,b in zip(before,model.q_net.parameters()))
            probe=UrbanSearchEnv(split='validation')
            restored=CustomDQN.load(output/'last_model',env=probe,device=args.device)
            restored.load_replay_buffer(output/'last_replay.pkl')
            result['replay_restored']=restored.replay_buffer.size()>0
            obs,_=probe.reset(seed=7,options={'scenario_index':0})
            action,values,_=restored.predict(obs,deterministic=True)
            result.update(reload_action=int(action),reload_q_shape=list(values.shape))
            probe.close()
            assert result['parameters_changed'] and result['gradient_updates']>0 and np.isfinite(loss)
        else:
            write_json(output/'status.json',{**result,'status':'evaluating_test'})
            probe=UrbanSearchEnv(split='validation')
            selected=CustomDQN.load(output/'best_model',env=probe,device=args.device)
            summary,records=evaluate(selected,'test',deterministic=True)
            write_json(output/'test_summary.json',summary)
            write_json(output/'test_episodes.json',records)
            probe.close()
        result['status']='complete'
        write_json(output/'run_report.json',result)
        write_json(output/'status.json',result)
        print(json.dumps(result),flush=True)
    except BaseException:
        error=traceback.format_exc()
        if model is not None:
            model.save(output/'interrupted_model')
            if not args.smoke:model.save_replay_buffer(output/'interrupted_replay.pkl')
        write_json(output/'status.json',{'status':'failed_or_interrupted','error':error,
            'timesteps':int(model.num_timesteps) if model is not None else 0,'target_timesteps':target})
        raise
    finally:
        env.close()


if __name__=='__main__':main()
