"""Collect exact frozen-test discovery curves without any optimizer update."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import run
from adapter import UrbanSearchEnv

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    assert not (a.output/'dqn_episodes.json').exists(), 'Completed output already exists'
    torch.set_num_threads(2);captured={};started=time.time()
    class CurveEnv(UrbanSearchEnv):
        def reset(self,**kw):
            obs,info=super().reset(**kw)
            self.rec={'scenario_index':int(kw['options']['scenario_index']),
                      'scenario_seed':int(info['scenario_seed']),
                      'start_rc':list(map(int,info['position_rc'])),
                      'curve':[float(info['cwp'])],'actions':[]}
            return obs,info
        def step(self,action):
            obs,reward,done,trunc,info=super().step(action)
            self.rec['curve'].append(float(info['cwp']));self.rec['actions'].append(int(action))
            if done or trunc:
                captured[self.rec['scenario_index']]=self.rec
            return obs,reward,done,trunc,info
    run.UrbanSearchEnv=CurveEnv
    model_path=a.run/'best_model.zip'
    load_env=UrbanSearchEnv(split='validation')
    model=run.CustomDQN.load(model_path,env=load_env,device='cuda')
    load_env.close()
    before=model.num_timesteps,model._n_updates
    def progress(done,total):
        run.write_json(a.output/'status.json',{'status':'evaluating','done':done,'total':total})
        if done%120==0 or done==total: print('frozen replay',done,total,flush=True)
    summary,records=run.evaluate(model,'test',deterministic=True,progress=progress)
    reference=json.loads(a.reference.read_text())
    assert len(records)==len(reference)==len(captured)==1000
    assert before==(model.num_timesteps,model._n_updates)
    for rec,ref in zip(records,reference):
        for field in ('scenario_index','scenario_seed','n_objects','initial_found','found','steps','invalid_moves'):
            assert rec[field]==ref[field],(field,rec['scenario_index'],rec[field],ref[field])
        for field in ('found_fraction','reward','path_m','road_coverage'):
            assert np.isclose(rec[field],ref[field],atol=1e-10),(field,rec['scenario_index'])
        detail=captured[rec['scenario_index']]
        assert len(detail['actions'])==rec['steps']
        rec.update(detail)
        rec['curve'] += [rec['found_fraction']]*(751-len(rec['curve']))
    run.write_json(a.output/'dqn_episodes.json',records)
    run.write_json(a.output/'summary.json',summary)
    run.write_json(a.output/'provenance.json',{'reference':str(a.reference),'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'selected_step':before[0],'training_updates_unchanged':True,'reference_all_1000_matched':True,'elapsed_seconds':time.time()-started})
    run.write_json(a.output/'status.json',{'status':'complete','done':1000,'total':1000})
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
