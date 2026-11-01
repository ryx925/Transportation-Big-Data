import argparse
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from .maps import make_map, preprocess, select_starts, partition
from .environment import CoverageEnv
from .model import QNetwork
from .replay import ReplayBuffer
from .baselines import nearest_unvisited
from .visuals import draw_map, write_report


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def train(region, anchor, args, variant, agent, out, rows):
    seed_all(args.seed+agent)
    rng=np.random.default_rng(args.seed+agent)
    env=CoverageEnv(region,anchor,frontier_mode=args.frontier)
    network=QNetwork(region.shape,variant).to(args.device)
    target=QNetwork(region.shape,variant).to(args.device)
    target.load_state_dict(network.state_dict())
    target.eval()
    optimizer=torch.optim.Adam(network.parameters(),lr=1e-4)
    alpha=0.6 if variant in ('improved','no_encoding') else 0.
    buffer=ReplayBuffer(4096,alpha,args.seed+agent)
    global_step=0
    optimizer_updates=0
    coords=np.argwhere(region)
    started=time.perf_counter()
    best_coverage=-1.
    for episode in range(1,args.episodes+1):
        epsilon=max(.05,1.-.95*(episode-1)/max(1,args.episodes*.8))
        beta=.4+.6*(episode-1)/max(1,args.episodes-1)
        state=env.reset(tuple(coords[rng.integers(len(coords))]))
        total_reward=0.
        losses=[]
        while not env.done:
            if rng.random()<epsilon:
                action=int(rng.integers(4))
            else:
                with torch.no_grad():
                    action=int(network(torch.from_numpy(state).unsqueeze(0).to(args.device)).argmax(1).item())
            next_state,reward,terminated,truncated,_=env.step(action)
            # Time limits bootstrap; true completion is absorbing.
            buffer.add((state.astype(np.uint8),action,reward,next_state.astype(np.uint8),float(terminated)))
            state=next_state
            total_reward+=reward
            global_step+=1
            if len(buffer)>=args.batch_size and global_step%args.train_every==0:
                (s,a,r,ns,done),indices,weights=buffer.sample(args.batch_size,beta)
                s=torch.as_tensor(s,dtype=torch.float32,device=args.device)
                ns=torch.as_tensor(ns,dtype=torch.float32,device=args.device)
                a=torch.as_tensor(a,dtype=torch.long,device=args.device)
                r=torch.as_tensor(r,dtype=torch.float32,device=args.device)
                done=torch.as_tensor(done,dtype=torch.float32,device=args.device)
                weights=torch.as_tensor(weights,dtype=torch.float32,device=args.device)
                predicted=network(s).gather(1,a[:,None]).squeeze(1)
                with torch.no_grad():
                    expected=r+.9*(1-done)*target(ns).max(1).values
                error=expected-predicted
                loss=(weights*error.square()).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(),10.)
                optimizer.step()
                optimizer_updates+=1
                buffer.update(indices,error.detach().cpu().numpy())
                losses.append(float(loss.item()))
        if episode%20==0:
            target.load_state_dict(network.state_dict())
        validation_coverage=None
        checkpoint_every=getattr(args,'checkpoint_every',25)
        if episode%checkpoint_every==0 or episode==args.episodes:
            validation,_=evaluate(region,anchor,network,args.frontier)
            validation_coverage=validation['coverage']
            snapshot=dict(model=network.state_dict(),variant=variant,shape=region.shape,
                          config=vars(args),agent=agent,episode=episode,
                          environment_steps=global_step,optimizer_updates=optimizer_updates,
                          validation=validation)
            latest=out/f'{variant}_uav{agent}_latest.pt'
            temporary=latest.with_suffix('.tmp')
            torch.save(snapshot,temporary)
            temporary.replace(latest)
            if validation_coverage>best_coverage:
                best_coverage=validation_coverage
                best=out/f'{variant}_uav{agent}_best.pt'
                temporary=best.with_suffix('.tmp')
                torch.save(snapshot,temporary)
                temporary.replace(best)
        row=dict(variant=variant,agent=agent,episode=episode,epsilon=epsilon,
                 reward=total_reward,loss=float(np.mean(losses)) if losses else 0.,
                 environment_steps=global_step,optimizer_updates=optimizer_updates,
                 elapsed_seconds=time.perf_counter()-started,
                 validation_coverage=validation_coverage,**env.metrics())
        rows.append(row)
        # Durable incremental record, including interrupted runs.
        with (out/'training.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row)+'\n')
        if episode==1 or episode%25==0 or episode==args.episodes:
            print(f'{variant} UAV={agent} ep={episode}/{args.episodes} coverage={row["coverage"]:.3f} reward={total_reward:.1f} updates={optimizer_updates} validation={validation_coverage} seconds={time.perf_counter()-started:.1f}',flush=True)
    network.eval()
    torch.save(dict(model=network.state_dict(),variant=variant,shape=region.shape,
                    config=vars(args),agent=agent,environment_steps=global_step,
                    optimizer_updates=optimizer_updates),out/f'{variant}_uav{agent}.pt')
    return network


def evaluate(region,anchor,network=None,frontier='new'):
    env=CoverageEnv(region,anchor,frontier_mode=frontier)
    state=env.observe()
    while not env.done:
        if network is None:
            action=nearest_unvisited(env)
        else:
            with torch.no_grad():
                device=next(network.parameters()).device
                action=int(network(torch.from_numpy(state).unsqueeze(0).to(device)).argmax(1).item())
        state,_,_,_,_=env.step(action)
    return env.metrics(),env.path


def aggregate(metrics):
    steps=sum(x['steps'] for x in metrics)
    return dict(coverage=sum(x['visited_cells'] for x in metrics)/sum(x['total_cells'] for x in metrics),
                redundancy=sum(x['redundancy']*x['steps'] for x in metrics)/max(1,steps),
                total_steps=steps,makespan_steps=max(x['steps'] for x in metrics),
                completed_agents=sum(x['complete'] for x in metrics),agents=metrics)


def main():
    parser=argparse.ArgumentParser(description='Synthetic 2D paper-method reproduction')
    parser.add_argument('--size',type=int,default=20)
    parser.add_argument('--agents',type=int,default=3)
    parser.add_argument('--episodes',type=int,default=500)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--variants',nargs='+',choices=['improved','dqn','dueling','no_per','no_encoding'],default=['improved'])
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--train-every',type=int,default=1)
    parser.add_argument('--checkpoint-every',type=int,default=25)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--frontier',choices=['new','every'],default='new')
    parser.add_argument('--output',default='outputs/paper_20x20')
    args=parser.parse_args()
    if args.episodes<1 or args.batch_size<1 or args.train_every<1 or args.checkpoint_every<1:
        parser.error('episodes, batch-size, train-every and checkpoint-every must be positive')
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists() or (out/'training.jsonl').exists():
        parser.error('Output contains an existing run; choose a new --output directory')
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    raw=make_map(args.size,args.seed)
    grid=preprocess(raw)
    starts=select_starts(grid==0,args.agents,args.seed)
    labels,partition_info=partition(grid==0,starts)
    print('Partition:',partition_info,flush=True)
    if not partition_info['balanced']:
        print('WARNING: partition is connected but outside requested balance tolerance',flush=True)
    np.savez_compressed(out/'map.npz',raw_grid=raw,grid=grid,labels=labels,starts=starts)
    draw_map(grid,labels,[],out/'partition.png')
    summary=dict(config={**vars(args),'torch':torch.__version__,'numpy':np.__version__,
                         'python':__import__('sys').executable,
                         'cuda_runtime':torch.version.cuda,
                         'gpu':torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None,
                         'network':'conv16/32 stride2, pool5, feature128, head64',
                         'observation':'full region/visited/position (no FOV)',
                         'paper_method_reconstruction':True,'original_paper_map':False},
                 partition=partition_info,evaluation={})
    save_json(out/'config.json',summary['config'])
    rows=[]
    for variant in [*args.variants,'nearest_unvisited']:
        metrics,paths=[],[]
        for agent,anchor in enumerate(starts):
            region=labels==agent
            network=None if variant=='nearest_unvisited' else train(region,anchor,args,variant,agent,out,rows)
            result,path=evaluate(region,anchor,network,args.frontier)
            metrics.append(result)
            paths.append(path)
        summary['evaluation'][variant]=aggregate(metrics)
        save_json(out/f'paths_{variant}.json',paths)
        draw_map(grid,labels,paths,out/f'paths_{variant}.png')
        save_json(out/'summary.json',summary)
        print('Evaluation:',variant,summary['evaluation'][variant],flush=True)
    with (out/'training.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(out,summary,rows)
    print('Report:',str((out/'report.html').resolve()),flush=True)


if __name__=='__main__':
    main()
