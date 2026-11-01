"""Combine finished independent runs only after checking comparison conditions."""
import argparse
import csv
import json
from pathlib import Path
from html import escape
import os
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,default=Path('outputs/comparison_report'))
    args=parser.parse_args()
    summaries=[json.loads((p/'summary.json').read_text(encoding='utf-8')) for p in args.runs]
    reference=np.load(args.runs[0]/'map.npz')
    for path,summary in zip(args.runs[1:],summaries[1:]):
        current=np.load(path/'map.npz')
        for key in ('raw_grid','grid','labels','starts'):
            if not np.array_equal(reference[key],current[key]):
                raise ValueError(f'Different map/partition: {path}, {key}')
        for key in ('size','agents','episodes','seed','batch_size','train_every','frontier','observation'):
            if summaries[0]['config'][key]!=summary['config'][key]:
                raise ValueError(f'Different comparison setting: {path}, {key}')
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    sections=[]
    seen=set()
    for path,summary in zip(args.runs,summaries):
        random_path=path/'random_start_evaluation.json'
        random_results=json.loads(random_path.read_text(encoding='utf-8'))['results'] if random_path.exists() else {}
        for name,metrics in summary['evaluation'].items():
            if name in seen:
                continue
            seen.add(name)
            row={k:metrics[k] for k in ('coverage','redundancy','total_steps','makespan_steps','completed_agents')}
            random_mean=random_results.get(name,{}).get('mean_coverage')
            rows.append(dict(method=name,**row,random_start_mean_coverage=random_mean))
            image=os.path.relpath(path/f'paths_{name}.png',args.output).replace('\\','/')
            sections.append(f'<h2>{escape(name)}</h2><p>覆盖率 {metrics["coverage"]:.2%}；重复率 {metrics["redundancy"]:.2%}；总步数 {metrics["total_steps"]}；完成 {metrics["completed_agents"]}/{summary["config"]["agents"]} 架。</p><img src="{escape(image)}">')
            if random_mean is not None:
                sections.append(f'<p>额外随机起点平均覆盖率：{random_mean:.2%}；每架10个起点，仍为同一地图，不代表跨地图泛化。</p>')
    with (args.output/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    html='''<!doctype html><meta charset="utf-8"><title>二维覆盖复现对照</title>
<style>body{font:17px system-ui;max-width:1000px;margin:30px auto;line-height:1.65}img{max-width:650px;width:100%}</style>
<h1>二维覆盖复现：首轮对照结果</h1>
<p>已核对地图、预处理、分区、起点、训练轮数和更新频率一致。所有学习策略为关闭探索后的直接贪心评估，没有启发式补覆盖。</p>
<p>这是合成地图上的论文方法工程重建。额外的 nearest_unvisited 是已知地图贪心搜索诊断基线，不是论文原始 STC。未完成覆盖时，步数是上限截断结果，不能当作完成任务所需的有效路径长度。</p>
'''+''.join(sections)
    (args.output/'report.html').write_text(html,encoding='utf-8')
    (args.output/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
