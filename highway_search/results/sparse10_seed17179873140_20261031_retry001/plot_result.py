"""Exploratory display of one frozen-policy sparse-scene result."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parent
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyh.ttc')
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'font.size':10,'axes.labelsize':10,'axes.titlesize':12,'xtick.labelsize':9,'ytick.labelsize':9,
    'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'legend.frameon':False,'savefig.facecolor':'white'})

s=json.loads((OUT/'summary.json').read_text())
with np.load(OUT/'scenario.npz') as z:
    road=z['road'];allowed=z['allowed'];prior=z['prior_map'];objects=z['object_map']
with np.load(OUT/'outcome.npz') as z:
    true_found=z['true_found'];coverage=z['coverage_map']>0;path=z['path_rc']
xy=lambda rc:np.column_stack(((rc[:,1]+.5)*20,960-(rc[:,0]+.5)*20))
base=np.zeros((48,48),int);base[allowed]=1;base[road]=2
fig,axes=plt.subplots(1,2,figsize=(12,6.6))
fig.subplots_adjust(left=.07,right=.97,bottom=.22,top=.77,wspace=.18)
for ax in axes:
    ax.imshow(base,origin='upper',extent=(0,960,0,960),interpolation='nearest',
        cmap=ListedColormap(['#ffffff','#edf3f6','#aec9d4']),vmin=0,vmax=2)
    ax.set(xlim=(0,960),ylim=(0,960),xticks=[0,240,480,720,960],yticks=[0,240,480,720,960],
        xlabel='东西方向 / 米',aspect='equal')
axes[0].set_ylabel('南北方向 / 米')
masked=np.ma.masked_where(prior==0,prior)
axes[0].imshow(masked,origin='upper',extent=(0,960,0,960),interpolation='nearest',
    cmap='YlOrBr',vmin=0,vmax=max(1,int(prior.max())),alpha=.85)
axes[0].set_title(f'场景先验：模型全局输入的来源\n非零强度范围 {int(prior[prior>0].min())}–{int(prior.max())}（0–255编码）',pad=12)

covered=np.ma.masked_where(~coverage,np.ones_like(coverage))
axes[1].imshow(covered,origin='upper',extent=(0,960,0,960),interpolation='nearest',
    cmap=ListedColormap(['#b5cbb0']),vmin=0,vmax=1,alpha=.22)
flight=xy(path)
axes[1].plot(flight[:,0],flight[:,1],color='#173e59',lw=2,zorder=4)
fp=xy(np.argwhere(true_found))
axes[1].scatter(fp[:,0],fp[:,1],s=49,c='#d08a30',edgecolors='#66491e',linewidths=.7,zorder=6)
missed=np.argwhere(objects&~true_found)
if len(missed):
    mp=xy(missed);axes[1].scatter(mp[:,0],mp[:,1],s=55,facecolors='none',edgecolors='#b54e4b',lw=1.6,zorder=6)
axes[1].scatter(*flight[0],marker='^',s=110,c='#398359',edgecolors='white',linewidths=.7,zorder=8)
axes[1].scatter(*flight[-1],marker='X',s=85,c='#a84a4a',edgecolors='white',linewidths=.7,zorder=8)
axes[1].set_title(f'最终模型路线：发现 {s["found"]}/{s["n_objects"]} 个病害格\n{s["path_m"]:,.0f} 米 · {s["steps"]} 次动作 · 自主结束',pad=12)

handles=[Line2D([0],[0],color='#173e59',lw=2,label='有效飞行路线'),
    Line2D([0],[0],marker='o',color='none',markerfacecolor='#d08a30',markeredgecolor='#66491e',markersize=6,label='已发现病害格'),
    Line2D([0],[0],marker='^',color='none',markerfacecolor='#398359',markeredgecolor='white',markersize=8,label='起点'),
    Line2D([0],[0],marker='X',color='none',markerfacecolor='#a84a4a',markeredgecolor='white',markersize=8,label='自主结束位置')]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,.105),ncol=4,fontsize=10)
fig.suptitle('稀疏病害单场景测试',fontsize=18,y=.96,fontweight='bold',color='#173e59')
fig.text(.5,.889,f'病害场景种子 {s["scenario_seed"]}  |  10 / 369 道路格含病害（2.71%）  |  冻结最终模型，贪心策略',
    ha='center',fontsize=11,color='#486373')
fig.text(.07,.067,'左：含噪声、漏报与误报的输入先验，色深表示更高强度；右：真实病害、实际路线和视野覆盖（淡绿色）。',fontsize=9,color='#486373')
fig.text(.07,.034,'单个稀疏场景；道路、视野、检测噪声、电量与停止规则均沿用正式测试设置。',fontsize=9,color='#486373')
fig.savefig(OUT/'sparse_result.png',dpi=220)
fig.savefig(OUT/'sparse_result.svg')
plt.close(fig)
print(json.dumps({'png':str(OUT/'sparse_result.png'),'prior_max':int(prior.max()),
    'nonzero_prior_cells':int((prior>0).sum()),'covered_road_cells':int((coverage&road).sum())},ensure_ascii=False))
