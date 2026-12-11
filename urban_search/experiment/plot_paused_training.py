"""Plot observed training logs through the user-requested pause, without training."""
import argparse
import csv
import json
from pathlib import Path
import sys
from datetime import datetime,timedelta,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from audit_panel_alignment import require_matplotlib_panel_alignment


def read(path):return json.loads(path.read_text())
def logs(path):return [json.loads(line) for line in path.read_text().splitlines()]
def trailing(values,window):
    return np.array([np.mean(values[max(0,i-window+1):i+1]) for i in range(len(values))])


def save(fig,out,name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=out/(name+'.alignment.json'),
                                       tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(out/(name+'.png'),dpi=300)
    fig.savefig(out/(name+'.pdf'))
    fig.savefig(out/(name+'.svg'))
    plt.close(fig)


def main():
    p=argparse.ArgumentParser();group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',type=Path);group.add_argument('--runs',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    paths=args.runs or [args.run]
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    train=[];val=[];snapshots=[];boundaries=[]
    for segment,path in enumerate(paths):
        destination=out/'source_logs'/path.name;destination.mkdir(parents=True)
        counts={}
        for name,collection in [('progress.jsonl',train),('validation.jsonl',val)]:
            content=(path/name).read_bytes();end=content.rfind(b'\n')+1
            complete=content[:end];(destination/name).write_bytes(complete)
            rows=[json.loads(line) for line in complete.decode().splitlines()]
            for r in rows:r['segment']=segment
            collection.extend(rows);counts[name]=len(rows)
        snapshot=read(path/'status.json');(destination/'status.json').write_text(json.dumps(snapshot,indent=2))
        if (path/'resume.json').exists():
            resume=read(path/'resume.json');boundaries.append(resume['restored_steps'])
            (destination/'resume.json').write_text(json.dumps(resume,indent=2))
        snapshots.append({'run':str(path),'status':snapshot,'records':counts})
    state=snapshots[-1]['status'];best=max(val,key=lambda r:r['mean_reward'])
    cutoff=train[-1]['timesteps'];target=state['target_timesteps']
    if not boundaries and state['status']=='paused':boundaries=[state['timesteps']]
    xmax=np.ceil(cutoff/100000)*10+2
    for rows in [train,val]:
        assert all(a['timesteps']<b['timesteps'] for a,b in zip(rows,rows[1:]))
        assert rows[-1]['timesteps']<=max(cutoff,state['timesteps'])
    font=next(p for p in [Path('C:/Windows/Fonts/msyh.ttc'),Path('/mnt/c/Windows/Fonts/msyh.ttc')] if p.exists())
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':[font_manager.FontProperties(fname=font).get_name()],
        'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axs=plt.subplots(2,2,figsize=(11.5,8.5))
    fig.subplots_adjust(left=.105,right=.965,bottom=.16,top=.79,wspace=.30,hspace=.49)
    fig.text(.105,.95,'城市DQN：累计训练曲线',fontsize=18)
    fig.text(.105,.90,f"10米/格 · 5×5格视野 · 日志截至 {cutoff:,} 步（{cutoff/target:.2%}） · 含暂停前及续训记录",color='#536270')
    exported=[]
    specs=[(train,'mean_recent_reward',1,15,'a  训练奖励','近期回合平均奖励','#217d91'),
           (train,'mean_recent_found_fraction',100,15,'b  训练发现率','近期回合平均发现率（%）','#217d91'),
           (val,'mean_reward',1,5,'c  验证奖励','120场景平均奖励','#7666aa'),
           (val,'mean_found_fraction',100,5,'d  验证发现率','120场景平均发现率（%）','#7666aa')]
    for ax,(rows,key,scale,window,title,ylabel,color) in zip(axs.flat,specs):
        rows=[r for r in rows if r[key] is not None]
        for segment in sorted({r['segment'] for r in rows}):
            part=[r for r in rows if r['segment']==segment]
            x=np.array([r['timesteps'] for r in part])/10000
            y=np.array([r[key] for r in part])*scale;avg=trailing(y,window)
            ax.plot(x,y,color=color,alpha=.23,lw=.7)
            ax.plot(x,avg,color=color,lw=1.7)
            exported.extend({'metric':key,'segment':segment,'timesteps':r['timesteps'],'raw_value':float(v),
                'trailing_mean':float(s),'window_records':window} for r,v,s in zip(part,y,avg))
        for boundary in boundaries:ax.axvline(boundary/10000,color='#888888',ls='--',lw=.9)
        ax.set(title=title,xlabel='累计环境步数（万步）',ylabel=ylabel,xlim=(0,xmax))
        ax.title.set_ha('left');ax.title.set_position((0,1));ax.grid(axis='y',color='#e3e9ec',lw=.6)
    axs[1,0].plot(best['timesteps']/10000,best['mean_reward'],marker='*',color='#b57b26',ms=11,ls='none')
    fig.text(.105,.845,'浅线：原始日志   深线：向后移动平均   灰色竖虚线：暂停/续训分界   星号：最佳验证奖励',fontsize=9)
    fig.text(.105,.075,'训练平滑15个记录点，验证平滑5个记录点；分阶段平滑，不跨续训边界连接。原始记录均保留。',fontsize=9)
    fig.text(.105,.035,'单个训练种子；验证每次120个固定场景、使用随机策略。尚未进行最终测试，不绘制种子置信区间。',fontsize=9)
    save(fig,out,'training_curves')
    with (out/'curve_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(exported[0]));w.writeheader();w.writerows(exported)
    valid=[r for r in train if r['loss'] is not None]
    fig,ax=plt.subplots(figsize=(11.5,5))
    fig.subplots_adjust(left=.105,right=.965,bottom=.22,top=.76)
    fig.text(.105,.94,'城市DQN：训练损失记录',fontsize=18)
    fig.text(.105,.85,'实际日志值与15个记录点的向后平均；预热期间缺失值不填补。',fontsize=10,color='#536270')
    for segment in sorted({r['segment'] for r in valid}):
        part=[r for r in valid if r['segment']==segment]
        x=np.array([r['timesteps'] for r in part])/10000;y=np.array([r['loss'] for r in part])
        ax.scatter(x,y,color='#217d91',s=5,alpha=.3)
        ax.plot(x,trailing(y,15),color='#217d91',lw=1.5)
    for boundary in boundaries:ax.axvline(boundary/10000,color='#888888',ls='--',lw=.9)
    ax.set(xlim=(0,xmax),xlabel='累计环境步数（万步）',ylabel='最近一次实际计算的loss')
    ax.grid(axis='y',color='#e3e9ec',lw=.6)
    fig.text(.105,.065,'loss为最近一次优化记录，可能在多个采集日志点重复；没有补算或插值。下降不等于搜索策略已收敛。',fontsize=9)
    save(fig,out,'loss_curve')
    with (out/'loss_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['timesteps','loss']);w.writerows((r['timesteps'],r['loss']) for r in valid)
    summary={'snapshot_steps':cutoff,'target_steps':target,'boundaries':boundaries,'sources':snapshots,
        'snapshot_time_beijing':datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'last_train':train[-1],'last_validation':val[-1],'selected_best_validation':best,
        'progress_records':len(train),'validation_records':len(val),'loss_records':len(valid),
        'scope':'read-only snapshot of cumulative ongoing training; no final test available at snapshot',
        'smoothing':'backward window 15 training records, 5 validation records; separately within segments',
        'figure_contract':{'claim':'Validation discovery remains low and training/validation reward diverge during continuation.',
                           'archetype':'quantitative grid','uncertainty':'one seed; raw record variability retained'}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({'progress_records':len(train),'validation_records':len(val),
          'latest_training_discovery':train[-1]['mean_recent_found_fraction'],
          'latest_validation_discovery':val[-1]['mean_found_fraction'],
          'selected_validation_discovery':best['mean_found_fraction']},indent=2))


if __name__=='__main__':main()
