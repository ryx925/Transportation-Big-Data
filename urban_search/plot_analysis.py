"""Scientific plots of the audited urban obstacle experiment; Python backend.

Single training seed; all test/validation scenes retained. Between-scene SD is
not uncertainty across independently trained models. See FIGURE_CONTRACT.md.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/analysis_20261101'
RUN=ROOT/'runs/urban_land_density10_20_seed1234_20261101'
DATA=ROOT/'datasets/urban_density10_20_20261101'
QA=OUT/'qa';QA.mkdir(exist_ok=True)
SKILL=Path('/mnt/c/Users/24171/.codex/skills/nature-figure/scripts')
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyh.ttc')
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyhbd.ttc')
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
    'legend.fontsize':7,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
    'savefig.facecolor':'white'})
C={'ink':'#203f52','teal':'#287f92','band':'#d1e4e9','gold':'#b37637',
   'muted':'#596f7a','unseen':'#c9d3d9','missed':'#d8a879',
   'building':'#66717e','island':'#dce0e5','road':'#bad1dc','open':'#f6f9fa',
   'found':'#bf8038','end':'#ad5250','start':'#3f8567'}
stats=json.loads((OUT/'analysis_summary.json').read_text())
rows=json.loads((RUN/'test_episodes.json').read_text())
validations=[json.loads(s) for s in (RUN/'validation.jsonl').read_text().splitlines() if s.strip()]
assert len(rows)==1000 and len(validations)==435


def label(ax,letter):
    ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-22,9),
                textcoords='offset points',fontsize=9,fontweight='bold',color=C['ink'])


def export(fig,name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(QA/f'{name}.alignment.json'),
        require_panel_labels=True,strict=True)
    fig.savefig(OUT/f'{name}.png',dpi=600)
    fig.savefig(OUT/f'{name}.svg')
    fig.savefig(QA/f'{name}.pdf')
    plt.close(fig)


def learning():
    fig,ax=plt.subplots(2,1,figsize=(183/25.4,140/25.4),sharex=True)
    fig.subplots_adjust(left=.13,right=.97,bottom=.20,top=.84,hspace=.30)
    x=np.array([v['timesteps'] for v in validations])/1e6
    best=stats['best_validation'];bx=best['timesteps']/1e6
    for a,key,sd,ylabel,scale in [
        (ax[0],'mean_found_fraction','std_found_fraction','病害栅格发现率 / %',100),
        (ax[1],'mean_reward','std_reward','回合奖励',1)]:
        y=np.array([v[key] for v in validations])*scale
        spread=np.array([v[sd] for v in validations])*scale
        lo,hi=y-spread,y+spread
        if scale==100:lo,hi=np.clip(lo,0,100),np.clip(hi,0,100)
        a.fill_between(x,lo,hi,color=C['band'],lw=0)
        a.plot(x,y,color=C['teal'],lw=.9)
        a.axvline(bx,color=C['gold'],lw=.8,ls='--')
        a.scatter([bx],[best[key]*scale],color=C['gold'],s=18,zorder=5)
        a.set_ylabel(ylabel)
        a.set_xlim(0,4.362984)
        a.tick_params(direction='out',width=.6)
    ax[0].set_ylim(0,100)
    ax[1].set_xlabel('累计环境步 / 百万')
    label(ax[0],'a');label(ax[1],'b')
    fig.suptitle('城市障碍环境：DQN学习过程',fontsize=12,color=C['ink'],y=.97)
    fig.text(.13,.909,'4,362,984步训练；全部435次完整验证；每次固定120个场景',fontsize=8,color=C['muted'])
    fig.legend(handles=[Line2D([0],[0],color=C['teal'],lw=1,label='验证均值'),
        Patch(facecolor=C['band'],label='场景间±1标准差'),
        Line2D([0],[0],marker='o',color=C['gold'],ls='--',markersize=4,label='验证奖励最优：347.28万步')],
        loc='lower center',bbox_to_anchor=(.52,.084),ncol=3)
    fig.text(.13,.039,'训练种子1234；验证采用随机Softmax。阴影描述场景差异，不是多次训练的置信区间。',fontsize=7,color=C['muted'])
    export(fig,'01_learning')


def diagnostics():
    fig,ax=plt.subplots(1,2,figsize=(183/25.4,106/25.4))
    fig.subplots_adjust(left=.10,right=.97,bottom=.27,top=.75,wspace=.72)
    fractions=np.array([r['found_fraction'] for r in rows])*100
    ax[0].hist(fractions,bins=np.arange(0,101,10),color=C['teal'],edgecolor='white',linewidth=.7)
    ax[0].axvline(fractions.mean(),color=C['gold'],ls='--',lw=1)
    ax[0].set(xlim=(0,100),xlabel='病害格发现率 / %',ylabel='测试场景数',xticks=[0,25,50,75,100])
    ax[0].set_title('全部测试场景的分布\n均值40.84% · 中位45.84%',pad=10)
    d=stats['decomposition']
    vals=[100*d['found_fraction'],100*d['visible_but_not_found_fraction'],100*d['never_visible_fraction']]
    ax[1].barh([2,1,0],vals,height=.52,color=[C['teal'],C['missed'],C['unseen']])
    ax[1].set(yticks=[2,1,0],yticklabels=['已发现','可见但未发现','始终不可见'],xlim=(0,100),
              xlabel='占全部病害的平均比例 / %',xticks=[0,25,50,75,100],ylim=(-.6,2.6))
    for y,v in zip([2,1,0],vals):
        ax[1].text(v+2,y,f'{v:.2f}%',va='center',fontsize=8,color=C['ink'])
    ax[1].set_title('沿实际路线分解漏检来源\n按1,000个场景等权平均',pad=10)
    label(ax[0],'a');label(ax[1],'b')
    fig.suptitle('最终测试：主要缺口在搜索可见范围',fontsize=12,color=C['ink'],y=.97)
    fig.text(.10,.859,'冻结验证最优模型；1,000个独立病害布局；贪心策略',fontsize=8,color=C['muted'])
    fig.text(.10,.139,'“始终不可见”包括路线未到达和建筑阻挡；不等于全部由建筑遮挡单独造成。',fontsize=7,color=C['muted'])
    fig.text(.10,.079,'左：原始频数，虚线为均值。右：每场景按目标总数归一化后取均值，三项合计100%。',fontsize=7,color=C['muted'])
    fig.text(.10,.033,'“可见但未发现”是整条路线结束后的累计缺口，不能解释为单帧检测器的固有漏检率。',fontsize=7,color=C['muted'])
    export(fig,'02_diagnostics')


def routes():
    free=np.load(DATA/'data/navigable_mask.npy')
    building=np.load(DATA/'data/building_mask.npy')
    road=np.load(DATA/'data/road_fraction.npy')>0
    base=np.zeros((48,48),int);base[~free&~building]=1;base[building]=2;base[road]=3
    cmap=ListedColormap([C['open'],C['island'],C['building'],C['road']])
    chosen=json.loads((OUT/'case_selection.json').read_text())
    names={'immediate_land':'起点结束','median':'中位案例','best_found':'最高发现率','battery_exhaustion':'电量耗尽'}
    fig,axs=plt.subplots(2,2,figsize=(183/25.4,200/25.4))
    fig.subplots_adjust(left=.08,right=.98,bottom=.17,top=.875,wspace=.24,hspace=.40)
    xy=lambda rc:np.column_stack(((rc[:,1]+.5)*20,960-(rc[:,0]+.5)*20))
    for k,(ax,case) in enumerate(zip(axs.flat,chosen)):
        i=case['scenario_index'];r=rows[i]
        with np.load(OUT/f'case_{i}.npz') as z:
            objects=z['object_map'];found=z['found_map'];coverage=z['coverage_map']
        ax.imshow(base,origin='upper',extent=(0,960,0,960),interpolation='nearest',cmap=cmap,vmin=0,vmax=3)
        mask=np.ma.masked_where(~coverage,np.ones_like(coverage))
        ax.imshow(mask,origin='upper',extent=(0,960,0,960),interpolation='nearest',
                  cmap=ListedColormap(['#8fbfa9']),vmin=0,vmax=1,alpha=.24)
        path=xy(np.array(r['path_rc']))
        ax.plot(path[:,0],path[:,1],color=C['ink'],lw=.9,zorder=4)
        for points,face,edge in [(np.argwhere(found),C['found'],'#79592b'),
                                 (np.argwhere(objects&~found),'none',C['end'])]:
            if len(points):
                pos=xy(points)
                ax.scatter(pos[:,0],pos[:,1],s=6.5,facecolors=face,edgecolors=edge,linewidths=.35,zorder=6)
        ax.scatter(*path[0],marker='^',s=24,color=C['start'],edgecolors='white',linewidths=.4,zorder=8)
        ax.scatter(*path[-1],marker='x',s=17,color=C['end'],linewidths=1,zorder=9)
        text=f'{r["found"]}/{r["n_objects"]}（{r["found_fraction"]:.1%}）· {r["path_m"]:,.0f}米'
        if case['role']=='battery_exhaustion':text=f'{r["found"]}/{r["n_objects"]} · 400米 · 无效355次'
        ax.set_title(f'{names[case["role"]]} · 场景{i}\n{text}',fontsize=8,pad=9)
        ax.set(xlim=(0,960),ylim=(0,960),xticks=[0,480,960],yticks=[0,480,960],aspect='equal')
        if k in (2,3):ax.set_xlabel('东西方向 / 米')
        if k in (0,2):ax.set_ylabel('南北方向 / 米')
        label(ax,chr(ord('a')+k))
    fig.suptitle('城市障碍环境中的搜索路线与失败模式',fontsize=12,color=C['ink'],y=.97)
    fig.text(.08,.934,'固定模型与原测试一致；四个案例均精确复现原路径、发现数和奖励。',fontsize=7.5,color=C['muted'])
    fig.legend(handles=[Line2D([0],[0],color=C['ink'],lw=1,label='有效飞行路线'),
        Line2D([0],[0],marker='o',color='none',markerfacecolor=C['found'],markeredgecolor='#79592b',markersize=4,label='已发现病害'),
        Line2D([0],[0],marker='o',color='none',markerfacecolor='none',markeredgecolor=C['end'],markersize=4,label='未发现病害'),
        Line2D([0],[0],marker='^',color='none',markerfacecolor=C['start'],markersize=5,label='起点'),
        Line2D([0],[0],marker='x',color=C['end'],ls='none',markersize=5,label='终点'),
        Patch(facecolor='#cde2d7',label='实际视野覆盖')],loc='lower center',bbox_to_anchor=(.52,.072),ncol=3)
    fig.text(.08,.041,'案例规则：首个原地零发现结束、全样本发现率中位、最高发现率、耗尽组最多无效动作。',fontsize=6.8,color=C['muted'])
    fig.text(.08,.018,'深灰为建筑、浅蓝为道路；病害为模拟格。© OpenStreetMap contributors · ODbL',fontsize=6.8,color=C['muted'])
    export(fig,'03_routes')


if __name__=='__main__':
    learning();diagnostics();routes()
    print('Exported three PNG/SVG figures and internal QA PDFs')
