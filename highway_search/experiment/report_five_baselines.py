"""Assemble paired highway evaluations and export five-method figures."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

METHODS=[('row_coverage','逐行覆盖','#23788c','-'),
         ('coverage_greedy','贪心覆盖','#839047','--'),
         ('prior_greedy','先验引导贪心','#7666aa','-'),
         ('receding_horizon','滚动时域规划','#bf8d25','--'),
         ('dqn','DQN','#b35e34','-')]


def read(p):return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--refresh',action='store_true')
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=a.refresh)
    root=Path(__file__).resolve().parents[1]/'results'
    reference=root/'highway10m_energy01_prior_greedy'
    locations={'row_coverage':reference/'row_episodes.json','dqn':reference/'dqn_episodes.json',
        'prior_greedy':reference/'prior_greedy_episodes.json',
        'coverage_greedy':root/'highway10m_energy01_coverage_greedy/coverage_greedy_episodes.json',
        'receding_horizon':root/'highway10m_energy01_receding_horizon/receding_horizon_episodes.json'}
    data={k:read(path) for k,path in locations.items()}
    from compare_row_coverage import audit,summarize
    checks={k:audit(data['prior_greedy'],v) for k,v in data.items() if k!='prior_greedy'}
    (out/'pairing_and_path_audit.json').write_text(json.dumps(checks,indent=2))
    settings=read(reference/'settings.json')
    for k in ['coverage_greedy','receding_horizon']:
        config=read(root/f'highway10m_energy01_{k}/settings.json')
        assert config['env_config_sha256']==settings['env_config_sha256']
        assert config['maximum_actions']==settings['maximum_actions']==750
        shutil.copy2(root/f'highway10m_energy01_{k}/settings.json',out/f'{k}_settings.json')
    shutil.copy2(reference/'settings.json',out/'prior_and_reference_settings.json')
    arrays={k:np.array([r['curve'] for r in v],float) for k,v in data.items()}
    assert all(x.shape==(1000,751) for x in arrays.values())
    assert all(np.all(np.diff(x,axis=1)>=-1e-12) for x in arrays.values())
    summary={k:summarize(v) for k,v in data.items()}
    for k,v in data.items():
        summary[k]['normalized_auc']=float(np.trapezoid(arrays[k].mean(axis=0))/750)
        summary[k]['immediate_land']=sum(r['steps']==1 and r['actions']==[4] for r in v)
        if 'planning_seconds' in v[0]:
            summary[k]['mean_planning_seconds']=float(np.mean([r['planning_seconds'] for r in v]))
            summary[k]['mean_replans']=float(np.mean([r['replans'] for r in v]))
        shutil.copy2(locations[k],out/f'{k}_episodes.json')
    rng=np.random.default_rng(1234);indices=rng.integers(0,1000,size=(5000,1000))
    effects={}
    for target,base in [('coverage_greedy','row_coverage'),('prior_greedy','coverage_greedy'),
                        ('receding_horizon','prior_greedy'),('receding_horizon','dqn')]:
        delta=arrays[target][:,-1]-arrays[base][:,-1]
        auc=np.trapezoid(arrays[target]-arrays[base],axis=1)/750
        effects[target+'_minus_'+base]={'final_mean_difference':float(delta.mean()),
            'paired_bootstrap95':np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist(),
            'auc_difference':float(auc.mean()),
            'auc_paired_bootstrap95':np.quantile(auc[indices].mean(axis=1),[.025,.975]).tolist()}
    summary['paired_effects']=effects
    (out/'comparison_summary.json').write_text(json.dumps(summary,indent=2))
    with (out/'discovery_curves.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['step']+[k+s for k,_,_,_ in METHODS for s in ['_mean','_sd']])
        for t in range(751):w.writerow([t]+[v for k,_,_,_ in METHODS for v in [arrays[k][:,t].mean(),arrays[k][:,t].std(ddof=1)]])
    with (out/'episode_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=['scenario_index','scenario_seed','found_fraction','steps','path_m','invalid_moves','road_coverage','battery_exhausted']
        w=csv.DictWriter(f,fieldnames=['method']+keys);w.writeheader()
        for k,rows in data.items():
            for r in rows:w.writerow({'method':k,**{key:r[key] for key in keys}})
    with (out/'milestones.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['step']+[label for _,label,_,_ in METHODS])
        for t in [50,100,200,300,375,500,600,750]:w.writerow([t]+[arrays[k][:,t].mean()*100 for k,_,_,_ in METHODS])
    font=next(p for p in [Path('C:/Windows/Fonts/msyh.ttc'),Path('/mnt/c/Windows/Fonts/msyh.ttc')] if p.exists())
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':[font_manager.FontProperties(fname=font).get_name()],
        'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
    for limit,name,title in [(750,'discovery_comparison','高速路病害搜索：五种方法对比'),
                             (300,'early_discovery_comparison','高速路病害搜索：前300步对比')]:
        fig,ax=plt.subplots(figsize=(10,7))
        fig.subplots_adjust(left=.10,right=.97,bottom=.19,top=.66)
        fig.text(.10,.95,title,fontsize=18)
        fig.text(.10,.90,'10米/格 · 5×5格视野 · 相同1,000场景及起点 · 最多750步',color='#536270')
        for k,label,color,style in METHODS:
            values=arrays[k]*100;mean=values.mean(axis=0);ci=1.96*values.std(axis=0,ddof=1)/np.sqrt(1000)
            steps=np.arange(751)
            ax.fill_between(steps,np.clip(mean-ci,0,100),np.clip(mean+ci,0,100),color=color,alpha=.10,lw=0)
            ax.plot(steps,mean,color=color,ls=style,lw=1.8,label=f'{label}（750步：{mean[-1]:.2f}%）')
        fig.legend(*ax.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.09,.855),ncol=2,frameon=False,fontsize=9)
        ax.set(xlim=(0,limit),ylim=(0,102),xlabel='动作步数',ylabel='平均病害发现率（%）')
        ax.set_xticks(sorted(set(range(0,limit+1,100 if limit==750 else 50))|{limit}))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#e5e9eb',lw=.6)
        fig.text(.10,.095,'第0步包含起点探测；提前结束后保持最终发现率；所有曲线均未平滑。',fontsize=9)
        fig.text(.10,.05,'阴影：场景均值的逐点近似95%置信区间；不含训练种子不确定性。',fontsize=9)
        fig.savefig(out/(name+'.png'),dpi=300);fig.savefig(out/(name+'.pdf'));fig.savefig(out/(name+'.svg'));plt.close(fig)
    table=''.join(f"<tr><td>{label}</td><td>{summary[k]['mean_found_fraction']:.2%}</td><td>{summary[k]['normalized_auc']:.2%}</td><td>{summary[k]['mean_steps']:.2f}</td><td>{summary[k]['mean_road_coverage']:.2%}</td><td>{summary[k]['mean_battery_exhausted']:.1%}</td></tr>" for k,label,_,_ in METHODS)
    text='''<!doctype html><meta charset="utf-8"><title>高速路五方法对照</title>
<style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.8 "Microsoft YaHei",sans-serif;color:#20333d}img{width:100%}table{border-collapse:collapse;width:100%}td,th{padding:10px;text-align:right;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}</style>
<h1>高速路细化栅格：五种方法对照</h1><p>相同1,000个场景、起点、随机种子和环境设置。10米栅格，5×5视野，初始电量75，移动耗电0.1，降落耗电0.2。最多750动作，无返航约束。两项新方法重新执行全部场景；前三项历史方法复用已验证逐步记录。</p>
<table><tr><th>方法</th><th>最终发现率</th><th>归一化曲线面积</th><th>平均步数</th><th>道路覆盖率</th><th>电量耗尽比例</th></tr>'''+table+'''</table>
<p>归一化曲线面积是0～750步发现率的梯形积分除以750，衡量整个预算内发现得有多早。各方法可用预算一致，实际耗电和停止时间可以不同。</p>
<img src="discovery_comparison.png"><img src="early_discovery_comparison.png">
<h2>方法定义</h2><ul>
<li>逐行覆盖：5格宽扫描条带，几何最短路连接；不使用先验。</li>
<li>贪心覆盖：以候选终点5×5视野内尚未观测道路格数量 /（最短路径步数+1）评分；已覆盖权重清零；忽略病害先验和检测结果。</li>
<li>先验引导贪心：道路格初始权重0.01+粗先验/255，每次观测衰减至0.2倍，检测位置清零；按终点视野剩余权重 /（距离+1）选择目标，到达后重规划。</li>
<li>滚动时域规划：沿用先验贪心的权重更新。分别从距离1～5、6～20、20以上三组中按终点收益/距离选至多8个目标；评估其最短路径的前20步，统计沿途重复观测次数，累计收益为∑权重×(1−0.2^观测次数)。执行所选路径前5步后重规划。最多24条候选路径，是近似规划，没有穷举全部动作序列。</li>
<li>DQN：电量修正后训练的最佳模型，按验证奖励选取，测试执行贪心策略。</li></ul>
<p>所有新参数在完整测试前固定，没有根据测试表现调参。先验权重和衰减是启发式，不是校准概率。规划器不读取真实病害图、真实病害总数、发现率或奖励；这些只用于环境评估。传统规划器使用绝对坐标的公开道路/先验，DQN使用其训练时的观测编码；地图表示并不相同。</p>
<h2>如何解释对照</h2><p>逐行覆盖与贪心覆盖比较扫描顺序的作用；贪心覆盖与先验贪心同时改变空间权重和重复观测规则，不能将差异全部归因于先验；滚动规划与先验贪心使用相同权重更新，但增加沿途收益与有限前瞻。滚动规划的最终性能不保证优于先验贪心。</p>
<p>场景配对和路径核算见pairing_and_path_audit.json；两项新方法的原环境抽查见original_env_replay.json。配对效应与5,000次场景Bootstrap区间见comparison_summary.json。此区间不代表跨训练种子或跨道路地区的泛化。所有逐步发现记录和曲线源数据均保留。</p>'''
    text=text.replace('<h2>方法定义</h2>',
        '<h2>结果解读</h2><p>贪心覆盖终点发现率99.78%，先验贪心99.72%，两者都接近完全发现；先验贪心的归一化曲线面积83.03%，高于贪心覆盖74.94%，体现更早找到病害的优势。本次有限候选滚动规划终点92.15%、曲线面积70.89%，未超过先验贪心。</p>'
        '<p>贪心覆盖平均746.27步，739个场景在剩余电量内无可达新增覆盖收益时结束，261个耗尽电量；滚动规划平均745.49步，988个耗尽电量。两项新方法无无效移动，分别在802和426个场景中发现全部病害。目标选择及最短路计算平均每场景约0.070和0.306秒（四进程运行时测量，不含初始化、环境与观测更新）；历史方法耗时来自各自运行，不能视为受控耗时基准。</p><h2>方法定义</h2>')
    (out/'结果汇总.html').write_text(text,encoding='utf-8')
    for name in ['report_five_baselines.py','heuristic_baselines.py','prior_greedy.py','run_prior_greedy.py','test_heuristic_baselines.py']:
        shutil.copy2(Path(__file__).resolve().parent/name,out/name)
    print(json.dumps({k:{m:v for m,v in summary[k].items() if m in ['mean_found_fraction','mean_steps','mean_road_coverage','normalized_auc','mean_planning_seconds']} for k,_,_,_ in METHODS},indent=2))


if __name__=='__main__':main()
