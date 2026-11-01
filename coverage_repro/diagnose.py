"""Tiny task sanity check, intentionally separate from paper-sized experiments."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
from .run import train, evaluate, save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('outputs/tiny_diagnostic_new'))
    args=parser.parse_args()
    if (args.output/'training.jsonl').exists():
        parser.error('Choose an unused output directory')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    config=SimpleNamespace(seed=42,device='cpu',episodes=500,frontier='new',batch_size=32,train_every=1)
    net=train(np.ones((2,2),bool),(0,0),config,'improved',0,args.output,[])
    metrics=[dict(start=list(p),**evaluate(np.ones((2,2),bool),p,net)[0]) for p in [(0,0),(0,1),(1,0),(1,1)]]
    save_json(args.output/'evaluation.json',metrics)
    print(json.dumps(metrics,indent=2))
    if not all(m['complete'] and m['invalid_moves']==0 for m in metrics):
        raise RuntimeError('Tiny task did not pass learning sanity criterion')


if __name__=='__main__':
    main()
