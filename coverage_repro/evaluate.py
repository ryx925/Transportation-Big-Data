"""Re-evaluate saved policies on additional starts without retraining."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .model import QNetwork
from .run import evaluate, save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--random-starts',type=int,default=10)
    parser.add_argument('--seed',type=int,default=1042)
    args=parser.parse_args()
    if args.random_starts<1:
        parser.error('random-starts must be positive')
    torch.set_num_threads(1)
    data=np.load(args.directory/'map.npz')
    labels=data['labels']
    config=json.loads((args.directory/'config.json').read_text(encoding='utf-8'))
    results={}
    for variant in config['variants']:
        agents=[]
        for agent in range(config['agents']):
            region=labels==agent
            net=QNetwork(region.shape,variant)
            checkpoint=torch.load(args.directory/f'{variant}_uav{agent}.pt',map_location='cpu',weights_only=True)
            net.load_state_dict(checkpoint['model'])
            net.eval()
            coords=np.argwhere(region)
            local_rng=np.random.default_rng(args.seed+agent)
            indices=local_rng.choice(len(coords),size=args.random_starts,replace=args.random_starts>len(coords))
            metrics=[evaluate(region,tuple(coords[index]),net,config['frontier'])[0] for index in indices]
            agents.append(dict(agent=agent,mean_coverage=float(np.mean([m['coverage'] for m in metrics])),
                               complete_fraction=float(np.mean([m['complete'] for m in metrics])),episodes=metrics))
        results[variant]=dict(mean_coverage=float(np.mean([a['mean_coverage'] for a in agents])),
                             complete_fraction=float(np.mean([a['complete_fraction'] for a in agents])),agents=agents)
    output=dict(seed=args.seed,random_starts_per_agent=args.random_starts,results=results,
                note='Random initial positions on the training map; not held-out-map generalization.')
    save_json(args.directory/'random_start_evaluation.json',output)
    print(json.dumps({k:{x:y for x,y in v.items() if x!='agents'} for k,v in results.items()},indent=2))


if __name__=='__main__':
    main()
