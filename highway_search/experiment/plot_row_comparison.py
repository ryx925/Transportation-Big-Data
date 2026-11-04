"""All matched scenes retained; Python scientific figures, see figure contract."""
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
from adapter import ROOT, geometry, load_split
from run import write_json

OUT = ROOT.parent/'results/row_coverage_comparison_20261104'
QA = OUT/'qa'
QA.mkdir(exist_ok=True)
SKILL = Path('/mnt/c/Users/24171/.codex/skills/nature-figure/scripts')
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyh.ttc')
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyhbd.ttc')
mpl.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'font.size':8, 'axes.titlesize':9, 'axes.labelsize':8, 'xtick.labelsize':7, 'ytick.labelsize':7,
    'legend.fontsize':7, 'legend.frameon':False, 'pdf.fonttype':42, 'svg.fonttype':'none',
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.6,
    'savefig.facecolor':'white'})
C = {'dqn':'#287f92', 'row':'#a16c3a', 'ink':'#203f52'}


def label(ax, letter):
    ax.annotate(letter, (0,1), xycoords='axes fraction', xytext=(-23,13),
                textcoords='offset points', fontsize=9, fontweight='bold', color=C['ink'])


def export(fig, name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(QA/f'{name}.alignment.json'),
                                      require_panel_labels=True,strict=True)
    fig.savefig(OUT/f'{name}.png',dpi=600)
    fig.savefig(OUT/f'{name}.svg')
    fig.savefig(QA/f'{name}.pdf')
    plt.close(fig)


def comparison(row, dqn):
    fig, ax = plt.subplots(1,2,figsize=(183/25.4,108/25.4))
    fig.subplots_adjust(left=.105,right=.97,bottom=.26,top=.75,wspace=.39)
    x = np.arange(376)
    for records, name, color in ((row,'逐行覆盖',C['row']), (dqn,'DQN',C['dqn'])):
        data = np.array([r['curve'] for r in records])*100
        y = data.mean(axis=0); sd = data.std(axis=0,ddof=1)
        ax[0].fill_between(x,np.clip(y-sd,0,100),np.clip(y+sd,0,100),color=color,alpha=.10,lw=0)
        ax[0].plot(x,y,label=name,color=color,lw=1.3)
    ax[0].set(xlabel='累计行动步数',ylabel='平均病害栅格发现率 / %',
              xlim=(0,375),ylim=(0,102),xticks=[0,100,200,300,375],yticks=[0,20,40,60,80,100],
              title='发现速度与最终完整性')
    ax[0].legend(loc='lower right')
    delta = 100*np.array([d['found_fraction']-r['found_fraction'] for r,d in zip(row,dqn)])
    counts,_,_ = ax[1].hist(delta,bins=np.arange(-100,105,5),color=C['dqn'],edgecolor='white',lw=.45)
    assert int(counts.sum()) == len(delta), 'All paired differences must be included'
    ax[1].axvline(0,color='#64727c',lw=.7,ls='--')
    ax[1].set(xlabel='DQN − 逐行覆盖 / 百分点',ylabel='配对测试场景数',
              xlim=(-101,max(4,float(delta.max())+2)),title=f'最终发现率差：{delta.mean():.2f} 个百分点')
    for a,letter in zip(ax,'ab'):
        label(a,letter); a.grid(axis='y',alpha=.14)
    fig.suptitle('高速场景：DQN 与逐行覆盖的配对比较',y=.96,fontsize=12)
    fig.text(.105,.15,'同一批 1,000 个病害布局与起点；检测误差参数、电量及高速走廊一致。',fontsize=7)
    fig.text(.105,.09,'左图实线为均值、浅色为场景间 ±1 SD；结束后发现率保持不变。步数含无效移动与降落。',fontsize=7)
    fig.text(.105,.035,'逐行覆盖按 11 格视野布置条带，并在走廊内连接；右图保留全部配对场景。',fontsize=7)
    export(fig,'01_comparison')


def routes(row, dqn):
    # Predeclared example selection: upper median of all frozen DQN recalls.
    i = sorted(dqn,key=lambda r:(r['found_fraction'],r['scenario_index']))[len(dqn)//2]['scenario_index']
    _,road,allowed,_ = geometry()
    base = np.zeros((48,48),int); base[allowed] = 1; base[road] = 2
    targets = np.argwhere(load_split('test')['object_maps'][i])
    fig,ax = plt.subplots(1,2,figsize=(183/25.4,125/25.4))
    fig.subplots_adjust(left=.105,right=.97,bottom=.27,top=.79,wspace=.27)
    for a,r,name,color,letter in zip(ax,(row[i],dqn[i]),('逐行覆盖','DQN'),(C['row'],C['dqn']),'ab'):
        a.imshow(base,origin='upper',extent=(0,960,0,960),interpolation='nearest',
                 cmap=ListedColormap(['#ffffff','#e8f0f4','#b1ccd9']),vmin=0,vmax=2)
        p = np.array(r['path_rc'])
        xy = np.column_stack(((p[:,1]+.5)*20,960-(p[:,0]+.5)*20))
        a.scatter((targets[:,1]+.5)*20,960-(targets[:,0]+.5)*20,s=5,color='#444e59',label='真实病害格',zorder=3)
        a.plot(xy[:,0],xy[:,1],lw=.9,color=color,label='飞行路线',zorder=4)
        a.scatter(*xy[0],s=25,marker='^',color='#3f8567',zorder=6,label='共同起点')
        a.scatter(*xy[-1],s=25,marker='x',color='#ad5250',lw=1,zorder=7,label='终点')
        a.set(xlim=(0,960),ylim=(0,960),xticks=[0,480,960],yticks=[0,480,960],xlabel='东西方向 / 米')
        a.set_title(f"{name}：发现率 {r['found_fraction']:.2%}\n{r['steps']} 次行动 · {r['path_m']:.0f} 米",pad=9,fontsize=8.5)
        label(a,letter)
    ax[0].set_ylabel('南北方向 / 米')
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.13),ncol=4,fontsize=7)
    fig.suptitle(f'同一场景的路线对照 · 场景 {i}',y=.96,fontsize=12)
    fig.text(.105,.085,'按全部 DQN 测试发现率选择中位案例；两图病害布局、起点与比例尺完全相同。',fontsize=7)
    fig.text(.105,.035,'蓝色为道路，浅蓝为缓冲走廊；黑点为真实病害位置，不区分已发现与漏检。',fontsize=7)
    write_json(OUT/'route_selection.json',{'scenario_index':i,'rule':'upper median frozen DQN found fraction; tie by scene index'})
    export(fig,'02_routes')


def report(row,dqn,summary):
    r,d = summary['row_coverage'],summary['dqn']
    steps_saved = 1-d['mean_steps']/r['mean_steps']
    path_saved = 1-d['mean_path_m']/r['mean_path_m']
    text = f'''# 高速场景逐行覆盖与 DQN 对比

在相同的 1,000 个高速测试场景上，DQN 的最终平均发现率为 {d['mean_found_fraction']:.2%}，逐行覆盖为 {r['mean_found_fraction']:.2%}；DQN 平均行动减少 {steps_saved:.2%}，有效飞行路程减少 {path_saved:.2%}。这体现了优先搜索与完整覆盖之间的取舍。

## 原文基线与本次复现

论文第 2.4 节（第 5 页）采用 Fields2Cover 规划传统逐行覆盖路径，以视野宽度 F 作为条带宽度；第 8–9 页表 5–7 对比 100、200、300 飞行步的发现率，第 9 页表 8 对比最终发现率与路径长度。

本次保留高速实验原有道路加缓冲走廊：48×48、20 米/格、369 个道路格、640 个可飞格，11×11 视野。按视野宽度放置往返条带（中心 5、16、27、38、42，0 起始索引；末端条带为覆盖边界产生重叠），仅在可飞格内扫描，用四邻域最短路连接。裁切遗留的边角用同序几何补扫。对每个入口枚举横/纵、正/逆扫描的 8 种次序，仅按完整几何路线长度选择最短者，不读取病害真值、先验、探测结果或奖励。

这是论文逐行覆盖思想的**高速走廊适配实现**，并非原 Fields2Cover 二进制生成路径的逐点复制。原作者代码将整个方形田块作为覆盖区域，直接套用会越出高速走廊。此次两种方法均遵守走廊限制，连接与补扫的路程全部计入。

## 配对设置

- 固定测试索引 0–999，布局种子、重置种子 1234+i、初始位置、初始探测结果均一致。
- 共用原环境的运动、检测误差、电量 75、每行动耗电 0.2 和奖励；无新增城市障碍。
- 两方法采用相同的检测误差参数与每场景随机重置种子；路线不同会改变观测位置与随机数消耗，不能解释为同一位置每次都使用相同的误差实现。
- DQN 使用原验证集选出的冻结模型，贪心执行；未重新训练或按本次测试调参。
- 逐行覆盖完成全部道路的几何视野覆盖后 LAND；DQN 自主决定 LAND；都不以真实病害是否全找齐作停止条件。
- 行动步数包含有效飞行、无效移动与 LAND。有效飞行步数×20 米为真实路径长度；因此二者不能互相替换。
- 每步发现率从 reset 后的第 0 步起记录。结束后保持最终发现率，以同一预算比较所有 1,000 场景；无失败场景被剔除。

## 最终结果

下表为均值 ± 场景间样本标准差；仅一个既有 DQN 训练种子。

| 指标 | 逐行覆盖 | DQN |
|---|---:|---:|
| 最终病害格发现率 | {100*r['mean_found_fraction']:.2f}% ± {100*r['std_found_fraction']:.2f} 个百分点 | {100*d['mean_found_fraction']:.2f}% ± {100*d['std_found_fraction']:.2f} 个百分点 |
| 行动步数（含 LAND） | {r['mean_steps']:.2f} ± {r['std_steps']:.2f} | {d['mean_steps']:.2f} ± {d['std_steps']:.2f} |
| 有效飞行步数 | {r['mean_movement_steps']:.2f} ± {r['std_movement_steps']:.2f} | {d['mean_movement_steps']:.2f} ± {d['std_movement_steps']:.2f} |
| 有效飞行路径 / 米 | {r['mean_path_m']:.2f} ± {r['std_path_m']:.2f} | {d['mean_path_m']:.2f} ± {d['std_path_m']:.2f} |
| 无效移动次数 | {r['mean_invalid_moves']:.2f} | {d['mean_invalid_moves']:.2f} |
| 道路几何视野覆盖率 | {r['mean_road_coverage']:.2%} | {d['mean_road_coverage']:.2%} |
| 电量耗尽 | {int(round(1000*r['mean_battery_exhausted']))}/1,000 | {int(round(1000*d['mean_battery_exhausted']))}/1,000 |
| 全部病害找齐的场景 | {r['all_found_episodes']}/1,000 | {d['all_found_episodes']}/1,000 |

## 相同步数预算下的发现率

| 累计行动数 | 逐行覆盖 | DQN |
|---|---:|---:|
'''
    for t in (50,100,200,300):
        text += f"| {t} | {r[f'found_at_{t}']['mean']:.2%} | {d[f'found_at_{t}']['mean']:.2%} |\n"
    text += f'''
总体平均发现率首次达到 80%：逐行覆盖 {r['population_mean_reaches_80_at']} 步，DQN {d['population_mean_reaches_80_at']} 步；首次达到 90%：逐行覆盖 {r['population_mean_reaches_90_at']} 步，DQN {d['population_mean_reaches_90_at']} 步。这是**均值曲线的阈值**，不等于逐场景到达步数的平均，也不保证每个场景均达标。逐场景达到 80% 的数量分别为 {r['reached_80']} 和 {d['reached_80']}；达到 90% 分别为 {r['reached_90']} 和 {d['reached_90']}。

## 配对差值与结论

'''
    for key,name,scale,unit in (('found_fraction','最终发现率',100,'个百分点'),('steps','行动步数',1,'步'),('path_m','飞行路程',1,'米')):
        q = summary['paired_differences_dqn_minus_row'][key]
        lo,hi = np.array(q['paired_scene_bootstrap95'])*scale
        text += f"DQN − 逐行覆盖的平均{name}差为 {scale*q['mean']:.2f} {unit}，配对场景 bootstrap 95% 区间 [{lo:.2f}, {hi:.2f}]。\n\n"
    text += '''区间采用 5,000 次按配对场景重采样，随机种子 20261104，描述这张固定道路地图上的病害布局变化；不表示多次独立训练的不确定性。

DQN 的优势是利用病害分布信息更快找到大部分目标，并提前结束；逐行覆盖的优势是稳定完成道路覆盖并取得更高的最终发现率。较短路径应与漏检的代价一起报告，不能单独解释为在相同完整性下更优。

逐行覆盖不使用病害先验，其接近完整的最终发现来自道路视野覆盖。DQN 使用训练时相同的先验输入；因此本次比较的是完整方法，而非只替换路径优化器后其余决策信息完全一致的消融。

## 文件与核验

- `paired_metrics.csv`：全部配对场景的发现率、行动、有效飞行、路程和固定预算结果。
- `discovery_curves.csv`：第 0–375 步的全体场景均值与样本标准差。
- `row_episodes.json` / `dqn_episodes.json`：逐场景动作、轨迹和完整发现率曲线。
- `coverage_plans.json`：仅由道路几何生成的 4 个入口计划。
- `audit.json`：两方法布局、起点、初始探测配对，轨迹合法性，计步、路程、覆盖率检查；DQN 的全部最终指标与轨迹逐场景复现原冻结结果。
- `settings.json`：方法定义、数据与模型 SHA256，停止和曲线口径。

![发现率与步数比较](01_comparison.png)

![同场景路线](02_routes.png)
'''
    (OUT/'RESULTS.md').write_text(text,encoding='utf-8')


if __name__ == '__main__':
    row = json.loads((OUT/'row_episodes.json').read_text())
    dqn = json.loads((OUT/'dqn_episodes.json').read_text())
    summary = json.loads((OUT/'comparison_summary.json').read_text())
    assert len(row) == len(dqn) == 1000
    comparison(row,dqn)
    routes(row,dqn)
    report(row,dqn,summary)
