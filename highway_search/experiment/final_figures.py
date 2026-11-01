"""Quantitative figure contract: learning trajectory, held-out distribution, spatial cases.

All validation checkpoints and all test episodes retained. One training seed;
bands describe between-scenario SD, not uncertainty across training seeds.
Python only; editable PDF/SVG plus 600 dpi PNG, 183 mm width.
"""
from pathlib import Path
import sys
import json
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from adapter import ROOT, geometry, load_split

SKILL = Path('/mnt/c/Users/24171/.codex/skills/nature-figure/scripts')
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment
OUT = ROOT.parent / 'results/final_20261031'
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyh.ttc')
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.6,'legend.frameon':False,'savefig.facecolor':'white'})


def export(fig, name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(OUT/f'{name}.alignment.json'),
        require_panel_labels=False,strict=True)
    fig.savefig(OUT/f'{name}.png',dpi=600)
    fig.savefig(OUT/f'{name}.pdf')
    fig.savefig(OUT/f'{name}.svg')
    plt.close(fig)


def main():
    records = json.loads((OUT/'test_episodes.json').read_text())
    summary = json.loads((OUT/'test_summary.json').read_text())
    assert len(records)==1000
    val = []
    for folder in ['paper_land_seed1234_20261030','paper_land_seed1234_resume001']:
        val.extend(json.loads(s) for s in (ROOT.parent/'runs'/folder/'validation.jsonl').read_text().splitlines() if s.strip())
    best = json.loads((OUT/'selection_validation.json').read_text())
    x = np.array([r['timesteps'] for r in val])/1e6
    fig, ax = plt.subplots(2,1,figsize=(183/25.4,140/25.4),sharex=True)
    fig.subplots_adjust(left=.13,right=.97,bottom=.16,top=.88,hspace=.27)
    for a,key,sd,ylab in [(ax[0],'mean_found_fraction','std_found_fraction','病害栅格发现率 / %'),
                          (ax[1],'mean_reward','std_reward','回合奖励')]:
        scale=100 if key=='mean_found_fraction' else 1
        y=np.array([r[key] for r in val])*scale
        s=np.array([r[sd] for r in val])*scale
        lo,hi=y-s,y+s
        if scale==100: lo=np.clip(lo,0,100); hi=np.clip(hi,0,100)
        a.fill_between(x,lo,hi,color='#c9e0e8',alpha=.6,lw=0)
        a.plot(x,y,color='#226b87',lw=.85)
        a.axvline(.700056,color='#777777',ls='--',lw=.6)
        a.set_ylabel(ylab); a.grid(axis='y',alpha=.15)
    ax[0].set_ylim(0,101)
    ax[1].scatter(best['timesteps']/1e6,best['mean_reward'],color='#c57b2f',s=16,zorder=4)
    ax[1].set_xlabel('累计环境步数 / 百万步')
    fig.suptitle('学习过程与验证表现',y=.97,fontsize=12)
    fig.text(.13,.055,'120 个固定验证场景；实线为均值，浅色为场景间 ±1 SD（发现率截于 0–100%）。',fontsize=7)
    fig.text(.13,.027,'虚线：回放重建后续训位置；橙点：按验证奖励选择的最佳模型。单次训练种子。',fontsize=7)
    export(fig,'01_learning')

    recall=np.array([r['found_fraction'] for r in records])*100
    paths=np.array([r['path_m'] for r in records])/1000
    fig,ax=plt.subplots(1,2,figsize=(183/25.4,90/25.4))
    fig.subplots_adjust(left=.10,right=.97,bottom=.23,top=.76,wspace=.37)
    ax[0].hist(recall,bins=np.arange(0,105,5),color='#5c9bb1',edgecolor='white',lw=.4)
    ax[1].hist(paths,bins=np.arange(0,8.01,.25),color='#5c9bb1',edgecolor='white',lw=.4)
    ax[0].set(xlabel='病害栅格发现率 / %',ylabel='测试场景数',xlim=(0,100),title=f'平均发现率 {recall.mean():.1f}%')
    ax[1].set(xlabel='巡检路程 / 千米',ylabel='测试场景数',xlim=(0,8),title=f'平均路程 {paths.mean():.2f} 千米')
    for a in ax: a.grid(axis='y',alpha=.15)
    fig.suptitle('独立测试集上的搜索表现',y=.96,fontsize=12)
    fig.text(.10,.095,'1,000 个独立模拟测试场景；最佳模型使用贪心动作选择。',fontsize=7)
    fig.text(.10,.045,'同一路网、不同病害分布；图示为场景分布，不代表多次训练的不确定性。',fontsize=7)
    export(fig,'02_test_distribution')

    ranked=sorted(records,key=lambda r:r['found_fraction'])
    chosen=[ranked[0],ranked[len(ranked)//2],ranked[-1]]
    _,road,allowed,_=geometry()
    base=np.zeros((48,48),int); base[allowed]=1; base[road]=2
    targets=load_split('test')['object_maps']
    fig,ax=plt.subplots(1,3,figsize=(183/25.4,91/25.4))
    fig.subplots_adjust(left=.07,right=.98,bottom=.25,top=.72,wspace=.27)
    for a,r,title in zip(ax,chosen,['最低发现率','中位发现率','最高发现率']):
        a.imshow(base,origin='upper',extent=(0,960,0,960),interpolation='nearest',
            cmap=ListedColormap(['#ffffff','#e5eef2','#9abfcf']),vmin=0,vmax=2)
        points=np.argwhere(targets[r['scenario_index']]); path=np.array(r['path_rc'])
        xy=np.column_stack(((path[:,1]+.5)*20,960-(path[:,0]+.5)*20))
        a.scatter((points[:,1]+.5)*20,960-(points[:,0]+.5)*20,s=3,color='#c17b30',label='模拟病害')
        a.plot(xy[:,0],xy[:,1],color='#243e56',lw=.7,label='飞行路线')
        a.scatter(*xy[0],marker='^',s=16,color='#38815b',zorder=5,label='起点')
        a.scatter(*xy[-1],marker='x',s=16,color='#a6484d',lw=.8,zorder=6,label='终点')
        a.set(xlim=(0,960),ylim=(0,960),xticks=[0,480,960],yticks=[0,480,960],xlabel='东西方向 / 米')
        a.set_title(f"{title} · 场景 {r['scenario_index']}\n{r['found_fraction']:.1%} · {r['path_m']:.0f} 米",fontsize=8,pad=8)
    ax[0].set_ylabel('南北方向 / 米')
    handles,labels=ax[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.08),ncol=4,fontsize=7)
    fig.suptitle('独立测试场景中的巡检路线',y=.97,fontsize=12)
    fig.text(.07,.035,'按全部测试场景的发现率选择最低、中位、最高案例；蓝色道路，浅蓝色缓冲活动区。',fontsize=7)
    export(fig,'03_routes')
    with (OUT/'test_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['scenario_index','scenario_seed','found_fraction','reward','path_m','steps','road_coverage','invalid_moves','battery_exhausted']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(records)
    with (OUT/'validation_curve.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['timesteps','mean_found_fraction','std_found_fraction','mean_reward','std_reward','mean_path_m']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(val)
    (OUT/'route_selection.json').write_text(json.dumps(chosen,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
