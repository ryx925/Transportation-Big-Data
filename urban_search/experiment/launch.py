"""Start one supervised urban DQN job without depending on this chat session."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import json
import os
import subprocess
import sys
import csv
import time
import psutil

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parents[1]
NAME='urban10m_fov5_density10_20_seed1234_20261211'
OUTPUT=ROOT.parent/'runs'/NAME
JOBS=ROOT.parent/'jobs'
JOB=JOBS/f'{NAME}.json'


def update(**values):
    state=json.loads(JOB.read_text()) if JOB.exists() else {}
    state.update(values)
    temp=JOB.with_suffix('.tmp')
    temp.write_text(json.dumps(state,indent=2),encoding='utf-8');temp.replace(JOB)


def monitor(proc):
    known={}
    with (JOBS/f'{NAME}.resources.csv').open('w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['unix_time','process_tree_cpu_percent','process_tree_sum_rss_mib',
                         'gpu_util_percent','gpu_memory_mib','gpu_temperature_c','gpu_power_w'])
        while proc.poll() is None:
            try:
                parent=psutil.Process(proc.pid);processes=[parent]+parent.children(recursive=True)
                cpu=rss=0.
                for process in processes:
                    try:
                        tracked=known.setdefault(process.pid,process)
                        cpu+=tracked.cpu_percent();rss+=tracked.memory_info().rss/1024**2
                    except psutil.NoSuchProcess:pass
                gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                fields=[s.strip() for s in gpu.stdout.splitlines()[0].split(',')] if gpu.returncode==0 and gpu.stdout.strip() else ['']*4
                writer.writerow([time.time(),cpu,rss,*fields]);handle.flush()
            except Exception as error:print('Resource sample error:',repr(error),flush=True)
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:pass
    return proc.returncode


def main():
    global NAME,OUTPUT,JOB
    p=argparse.ArgumentParser()
    p.add_argument('--supervise',action='store_true')
    p.add_argument('--name',help='New run name; never overwrite previous runs')
    p.add_argument('--resume-from',type=Path)
    p.add_argument('--steps',type=int,help='Additional transitions when resuming')
    args=p.parse_args()
    NAME=args.name or NAME
    if Path(NAME).name!=NAME:p.error('Use a plain run name')
    OUTPUT=ROOT.parent/'runs'/NAME;JOB=JOBS/f'{NAME}.json'
    source=args.resume_from.resolve() if args.resume_from else None
    restored=0
    if source:
        verification=json.loads((source/'pause_verification.json').read_text())
        import hashlib
        for name in ['last_model.zip','last_replay.pkl']:
            if hashlib.sha256((source/name).read_bytes()).hexdigest()!=verification['sha256'][name]:
                p.error('Paused checkpoint hash mismatch: '+name)
        restored=verification['timesteps']
        steps=args.steps if args.steps is not None else verification['remaining_timesteps']
    else:steps=args.steps if args.steps is not None else 2918604
    if steps<=32 or steps%12:p.error('Steps must exceed 32 and be divisible by 12')
    JOBS.mkdir(exist_ok=True)
    if args.supervise:
        update(status='running',supervisor_pid=os.getpid(),
            started_local=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
        command=[sys.executable,'-u',str(ROOT/'run.py'),'--device','cuda',
                 '--steps',str(steps),'--output',str(OUTPUT)]
        if source:command+=['--resume-from',str(source)]
        proc=subprocess.Popen(command,cwd=WORKSPACE,stdin=subprocess.DEVNULL)
        update(training_pid=proc.pid,command=command)
        code=monitor(proc)
        update(status='complete' if code==0 else 'failed',exit_code=code,
            ended_local=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    else:
        if JOB.exists() or OUTPUT.exists():
            raise SystemExit('Job/output already exists; refusing duplicate training')
        manifest=json.loads((ROOT.parent/'datasets/urban_10m_fov5_density10_20/data/manifest.json').read_text())
        update(status='starting',output=str(OUTPUT),target_timesteps=restored+steps,
               restored_timesteps=restored,additional_timesteps=steps,resume_from=str(source) if source else None,
               density_fraction_bounds=[.1,.2],object_count_bounds=manifest['object_count_bounds_inclusive'],n_envs=12)
        environment=os.environ.copy()
        environment.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg')
        with (JOBS/f'{NAME}.log').open('ab',buffering=0) as log, \
             (JOBS/f'{NAME}.stderr.log').open('ab',buffering=0) as err:
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--supervise','--name',NAME,'--steps',str(steps)]
            if source:command+=['--resume-from',str(source)]
            proc=subprocess.Popen(command,
                cwd=WORKSPACE,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=err,
                start_new_session=True,close_fds=True)
        print(json.dumps({'supervisor_pid':proc.pid,'job':str(JOB),'output':str(OUTPUT)}))


if __name__=='__main__':main()
