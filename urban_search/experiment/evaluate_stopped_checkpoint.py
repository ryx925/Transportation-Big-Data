"""Evaluate a validation-selected frozen model after user-requested stop."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from run import CustomDQN,evaluate,write_json
from adapter import UrbanSearchEnv


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    best=json.loads((args.run/'best_validation.json').read_text())
    path=args.run/'best_model.zip';env=UrbanSearchEnv(split='validation')
    started=time.time()
    try:
        model=CustomDQN.load(path,env=env,device='cuda')
        steps=model.num_timesteps;updates=model._n_updates
        assert steps==best['timesteps']
        def progress(done,count):
            write_json(args.output/'status.json',{'phase':'frozen_model_test','episodes':done,'total':count})
            if done%120==0 or done==count:print('test',done,count,flush=True)
        summary,records=evaluate(model,'test',deterministic=True,progress=progress)
        assert model.num_timesteps==steps and model._n_updates==updates
        write_json(args.output/'test_summary.json',summary);write_json(args.output/'test_episodes.json',records)
        write_json(args.output/'provenance.json',{'run':str(args.run),'model':'best_model.zip','model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'selected_by':'validation mean reward only','selected_step':steps,'gradient_updates_unchanged':True,
            'training_stopped_before_test':True,'validation':best})
        write_json(args.output/'status.json',{'status':'complete','episodes':1000,'elapsed_seconds':time.time()-started})
        print(json.dumps(summary,indent=2),flush=True)
    finally:env.close()


if __name__=='__main__':main()
