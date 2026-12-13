"""Package measured urban20m results and plot paired 20m/10m comparisons."""
from pathlib import Path
import json,gzip,hashlib,csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/urban20m_row_coverage_20261213'
SRC=ROOT/'urban_search/results/urban20m_row_dqn_20261213'
OUT.mkdir(exist_ok=True,parents=True)
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Arial'],'font.size':13,'axes.titlesize':16,'axes.labelsize':13,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
sys.path.insert(0,'/mnt/c/Users/24171/.codex/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment
summary=json.loads((SRC/'summary.json').read_text())
provenance=[]
for p in SRC.glob('*.json'):
    data=p.read_bytes();name='evaluation_summary.json' if p.name=='summary.json' else p.name
    q=OUT/(name+('.gz' if len(data)>1000000 else ''))
    q.write_bytes(gzip.compress(data,mtime=0) if q.suffix=='.gz' else data)
    provenance.append({'file':q.name,'source':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(data).hexdigest()})
(OUT/'sources.json').write_text(json.dumps(provenance,indent=2))
fig,axes=plt.subplots(1,2,figsize=(12.4,4.8));fig.subplots_adjust(left=.07,right=.98,bottom=.18,top=.78,wspace=.25)
curves=[]
for ax,cell,cap,folder in zip(axes,[20,10],[375,750],[SRC,ROOT/'urban_search/results/urban10m_frozen_curves_20261211']):
    if cell==20:
        dq=json.loads((SRC/'dqn_episodes.json').read_text());row=json.loads((SRC/'row_coverage_episodes.json').read_text())
    else:
        dq=json.loads((folder/'dqn_episodes.json').read_text());row=json.loads((ROOT/'urban_search/results/urban10m_row_coverage_20261211_complete/row_coverage_episodes.json').read_text())
    assert len(dq)==len(row)==1000
    for a,b in zip(dq,row):
        assert (a['scenario_index'],a['scenario_seed'],a['start_rc'])==(b['scenario_index'],b['scenario_seed'],b['start_rc'])
    for records,name,color in [(dq,'DQN','#003E87'),(row,'逐行覆盖','#9A2727')]:
        arr=np.array([r['curve'] for r in records]);assert arr.shape==(1000,cap+1)
        m=arr.mean(0)*100;err=arr.std(0,ddof=1)*100*1.96/np.sqrt(1000)
        ax.plot(np.arange(cap+1),m,color=color,label=name,lw=2.2)
        ax.fill_between(np.arange(cap+1),np.maximum(0,m-err),np.minimum(100,m+err),color=color,alpha=.12)
        curves.extend({'cell_m':cell,'method':name,'step':i,'mean_found_fraction':float(v/100),'ci95_halfwidth':float(e/100)} for i,(v,e) in enumerate(zip(m,err)))
    ax.set(title=f'城市{cell}米，{11 if cell==20 else 5}×{11 if cell==20 else 5}格视野',xlabel='单回合动作步数',ylabel='平均发现率 / %',xlim=(0,cap),ylim=(0,104),yticks=[0,20,40,60,80,100]);ax.grid(alpha=.12)
h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=2,bbox_to_anchor=(.5,.99))
fig.canvas.draw();require_matplotlib_panel_alignment(fig,json_out=str(OUT/'alignment.json'),tolerance_pt=1.5,strict=True)
fig.savefig(OUT/'urban_comparison.png',dpi=300)
fig.savefig(OUT/'urban_comparison.pdf')
fig.savefig(OUT/'urban_comparison.svg')
with (OUT/'discovery_curves.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(curves[0]),lineterminator="\n");w.writeheader();w.writerows(curves)
diff=np.array([r['found_fraction']-d['found_fraction'] for r,d in zip(json.loads((SRC/'row_coverage_episodes.json').read_text()),json.loads((SRC/'dqn_episodes.json').read_text()))])
summary['paired_row_minus_dqn']={'mean_percentage_points':float(diff.mean()*100),'ci95_halfwidth_percentage_points':float(diff.std(ddof=1)*1.96/np.sqrt(1000)*100)}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
header='# 城市20米逐行覆盖补充实验（2026-12-13）\n\n'
text=header+'固定1000个测试布局，48×48格、20米/格、11×11视野，建筑二维遮挡；电量75，移动耗电0.2，LAND耗电0.2。逐行规划仅使用公共几何与可见性。\n\n| 方法 | 平均发现率 | 平均动作步数 | 平均有效路程/米 |\n|---|---:|---:|---:|\n'
for key,name in [('dqn','DQN'),('row_coverage','逐行覆盖')]:
    s=summary[key];text+=f"| {name} | {s['mean_found_fraction']*100:.2f}% | {s['mean_steps']:.2f} | {s['mean_path_m']:.2f} |\n"
text+='\n![城市20米与10米对照](urban_comparison.png)\n\n横轴为动作步数，提前结束后保持发现率终值；阴影为1000布局均值近似95%区间，不含训练种子变异。两个版本分别配对，不把跨尺度病害布局视为同一实验样本。\n\n重放原冻结DQN，1000场景的发现数、发现率、步数、奖励、有效路程和覆盖率与历史正式测试逐项一致，无训练更新。评估缓存与原始环境1125动作逐项一致；路径无无效动作，均在允许区内作四邻域移动。完整设置见settings.json；逐场景JSON无损压缩，解压后哈希见sources.json。\n\n复现：在Linux/WSL现有依赖环境，从仓库根目录运行`python urban_search/experiment/evaluate_urban20m.py --output 新目录 --workers 8`，DQN重放需要本地历史best_model.zip。\n'
(OUT/'README.md').write_text(text,encoding='utf-8')
(OUT/'.gitattributes').write_text('* -text\n*.svg -whitespace\n')
print(json.dumps(summary,indent=2))
