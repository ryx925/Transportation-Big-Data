"""Separate best exploratory rounds from greedy validation and checkpoint mixtures."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .model import QNetwork
from .run import evaluate, aggregate, save_json
from .visuals import draw_map


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    torch.set_num_threads(1)
    p=args.directory
    rows=[json.loads(line) for line in (p/'training.jsonl').read_text().splitlines()]
    by_episode={}
    for row in rows:
        by_episode.setdefault(row['episode'],[]).append(row)
    def score(group,key):
        return sum(r[key]*r['total_cells'] for r in group)/sum(r['total_cells'] for r in group)
    best_training=max(by_episode.values(),key=lambda g:score(g,'coverage'))
    validations=[g for g in by_episode.values() if all(r['validation_coverage'] is not None for r in g)]
    best_validation=max(validations,key=lambda g:score(g,'validation_coverage'))
    data=np.load(p/'map.npz')
    paths,metrics,checkpoints=[],[],[]
    for agent in range(len(data['starts'])):
        checkpoint=torch.load(p/f'improved_uav{agent}_best.pt',map_location='cpu',weights_only=True)
        net=QNetwork(data['labels'].shape,checkpoint['variant']).to(args.device)
        net.load_state_dict(checkpoint['model'])
        net.eval()
        result,path=evaluate(data['labels']==agent,tuple(data['starts'][agent]),net)
        if not np.isclose(result['coverage'],checkpoint['validation']['coverage']):
            raise RuntimeError('Re-evaluation differs from saved validation; inspect device/numerics')
        paths.append(path)
        metrics.append(result)
        checkpoints.append(dict(agent=agent,episode=checkpoint['episode'],**result))
    output=dict(best_training_round=dict(episode=best_training[0]['episode'],
                                         coverage=score(best_training,'coverage'),agents=best_training),
                best_recorded_validation_round=dict(episode=best_validation[0]['episode'],
                                                     coverage=score(best_validation,'validation_coverage'),
                                                     agents=best_validation),
                mixed_best_checkpoints=dict(**aggregate(metrics),checkpoints=checkpoints),
                note='Training uses exploration. Validation every25 episodes. Mixed checkpoints are selected on the same anchors and come from different episodes; not one joint round or held-out test.')
    save_json(p/'best_results.json',output)
    save_json(p/'paths_best_checkpoints.json',paths)
    draw_map(data['grid'],data['labels'],paths,p/'paths_best_checkpoints.png')
    train=output['best_training_round']
    val=output['best_recorded_validation_round']
    mixed=output['mixed_best_checkpoints']
    html='''<!doctype html><meta charset="utf-8"><title>最佳轮次结果</title>
<style>body{font:17px system-ui;max-width:1000px;margin:30px auto;line-height:1.7}td,th{padding:10px;border:1px solid #ccc}table{border-collapse:collapse}img{max-width:650px;width:100%}</style>
<h1>最佳轮次与最佳模型快照</h1>
<p>3架分别独立训练；“同轮”表示按相同训练轮次编号汇总，不表示一次同步多机飞行。覆盖率按责任区格数加权。</p>
'''
    html+=f'<p>探索训练中最好：第{train["episode"]}轮，整体覆盖率{train["coverage"]:.2%}。有随机探索，不能作为关闭探索后的模型效果。</p>'
    html+=f'<p>已记录的每25轮阶段评估中最好：第{val["episode"]}轮，关闭探索后整体覆盖率{val["coverage"]:.2%}。该轮模型未全部保留，只有阶段评估数值。</p>'
    html+='<h2>各架分别挑选最佳快照</h2><table><tr><th>无人机</th><th>轮次</th><th>覆盖率</th><th>重复率</th></tr>'
    for c in checkpoints:
        html+=f'<tr><td>{c["agent"]+1}</td><td>{c["episode"]}</td><td>{c["coverage"]:.2%}</td><td>{c["redundancy"]:.2%}</td></tr>'
    html+=f'</table><p>组合覆盖率{mixed["coverage"]:.2%}；重复率{mixed["redundancy"]:.2%}。这是不同轮次快照的择优组合，不是某一共同轮次，也不是独立测试。</p><img src="paths_best_checkpoints.png">'
    (p/'best_report.html').write_text(html,encoding='utf-8')
    print(json.dumps(dict(best_training_round={k:v for k,v in train.items() if k!='agents'},
                          best_recorded_validation_round={k:v for k,v in val.items() if k!='agents'},
                          best_checkpoints=checkpoints,mixed={k:v for k,v in mixed.items() if k not in ('agents','checkpoints')}),indent=2))


if __name__=='__main__':
    main()
