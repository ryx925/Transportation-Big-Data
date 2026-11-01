"""Train the author's CustomDQN/softmax policy on processed road scenes."""
from pathlib import Path
from functools import partial
import argparse,json,time
import numpy as np
import yaml
import torch
import bootstrap
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_custom.custom_dqn_algorithm import CustomDQN
from sb3_custom.policies import LocalGlobalSoftmaxScalingPolicy
from highway_env import HighwaySearchEnv,load_split

ROOT=Path(__file__).resolve().parent

def make_env(stop_mode,rank):
    env=HighwaySearchEnv(split='train',online=True,stop_mode=stop_mode)
    env.reset(seed=1234+rank)
    return Monitor(env)

class Validation(BaseCallback):
    def __init__(self,output,stop_mode,frequency=10000):
        super().__init__()
        self.output=output;self.frequency=frequency;self.best=-float('inf')
        self.env=HighwaySearchEnv(split='validation',stop_mode=stop_mode)
        self.last_eval=0

    def _on_step(self):
        if self.num_timesteps-self.last_eval<self.frequency: return True
        self.last_eval=self.num_timesteps
        returns=[];found=[];length=[]
        for i in range(len(load_split('validation')['scenario_seed'])):
            obs,_=self.env.reset(seed=7000+i,options={'scenario_index':i})
            done=False;total=0.
            while not done:
                action,_,_=self.model.predict(obs,deterministic=False)
                obs,reward,done,truncated,info=self.env.step(int(action))
                total+=reward;done=done or truncated
            returns.append(total);found.append(info['cwp']);length.append(info['path_m'])
        result={'timesteps':self.num_timesteps,'episodes':len(returns),
            'mean_reward':float(np.mean(returns)),'mean_found_fraction':float(np.mean(found)),
            'mean_path_m':float(np.mean(length))}
        with (self.output/'validation.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(result)+'\n')
        if result['mean_reward']>self.best:
            self.best=result['mean_reward'];self.model.save(self.output/'best_model')
        print('Validation',result,flush=True)
        return True

    def _on_training_end(self): self.env.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true',help='512-step interface/update check, NOT full training')
    p.add_argument('--steps',type=int,default=None)
    p.add_argument('--n-envs',type=int,default=12)
    p.add_argument('--stop-mode',choices=['land','all_objects'],default='land')
    p.add_argument('--device',default='auto')
    args=p.parse_args()
    torch.set_num_threads(2)
    params=yaml.safe_load((ROOT/f'configs/author_dqn_{args.stop_mode}.yaml').read_text())['DroneGridEnv-v0']
    output=ROOT/('smoke_run' if args.smoke else 'training_run');output.mkdir(exist_ok=True)
    n=1 if args.smoke else args.n_envs
    factories=[partial(make_env,args.stop_mode,i) for i in range(n)]
    env=DummyVecEnv(factories) if n==1 else SubprocVecEnv(factories,start_method='spawn')
    policy_kwargs=dict(params['policy_kwargs'])
    policy_kwargs['features_extractor_kwargs']={'verbose':False,**policy_kwargs['features_extractor_kwargs']}
    model=CustomDQN(LocalGlobalSoftmaxScalingPolicy,env,learning_rate=params['learning_rate'],
        buffer_size=1024 if args.smoke else params['buffer_size'],
        learning_starts=32 if args.smoke else params['learning_starts'],
        batch_size=16 if args.smoke else params['batch_size'],
        gamma=params['gamma'],tau=params['tau'],target_update_interval=params['target_update_interval'],
        train_freq=4 if args.smoke else params['train_freq'],
        gradient_steps=1 if args.smoke else params['gradient_steps'],
        exploration_initial_eps=0.,exploration_final_eps=0.,exploration_fraction=1.,
        policy_kwargs=policy_kwargs,seed=1234,device=args.device,verbose=0)
    steps=args.steps if args.steps is not None else (512 if args.smoke else params['n_timesteps'])
    before=[t.detach().clone() for t in model.q_net.parameters()]
    start=time.perf_counter()
    print(f'Training mode={"smoke" if args.smoke else "full"}, steps={steps}, envs={n}',flush=True)
    model.learn(total_timesteps=steps,callback=None if args.smoke else Validation(output,args.stop_mode))
    elapsed=time.perf_counter()-start
    changed=any(not torch.equal(a,b) for a,b in zip(before,model.q_net.parameters()))
    loss=float(model.logger.name_to_value.get('train/loss',float('nan')))
    updates=int(model._n_updates)
    model.save(output/'last_model')
    reload_env=HighwaySearchEnv(split='validation',stop_mode=args.stop_mode)
    restored=CustomDQN.load(output/'last_model',env=reload_env,device='cpu')
    obs,_=reload_env.reset(seed=7)
    action,qvalues,_=restored.predict(obs,deterministic=True)
    result={'mode':'smoke' if args.smoke else 'full','timesteps':int(model.num_timesteps),
        'gradient_updates':updates,'last_loss':loss if np.isfinite(loss) else None,'finite_loss':bool(np.isfinite(loss)),
        'parameters_changed':changed,'q_network_parameter_count':sum(t.numel() for t in model.q_net.parameters()),
        'elapsed_seconds':elapsed,'reload_action':int(action),'reload_q_shape':list(qvalues.shape),
        'versions':{'torch':torch.__version__,'stable_baselines3':__import__('stable_baselines3').__version__,
                    'gymnasium':__import__('gymnasium').__version__},
        'claims':'Interface/gradient/save-reload validation only' if args.smoke else 'Training run; evaluate separately on untouched test split'}
    (output/'run_report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    env.close()
    reload_env.close()
    if args.smoke:
        assert changed and updates>0 and np.isfinite(loss), 'No valid gradient update'
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
