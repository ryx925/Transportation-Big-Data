"""Start one supervised urban DQN job without depending on this chat session."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parents[1]
NAME='urban_land_density10_20_seed1234_20261101'
OUTPUT=ROOT.parent/'runs'/NAME
JOBS=ROOT.parent/'jobs'
JOB=JOBS/f'{NAME}.json'


def update(**values):
    state=json.loads(JOB.read_text()) if JOB.exists() else {}
    state.update(values)
    temp=JOB.with_suffix('.tmp')
    temp.write_text(json.dumps(state,indent=2),encoding='utf-8');temp.replace(JOB)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--supervise',action='store_true')
    args=p.parse_args()
    JOBS.mkdir(exist_ok=True)
    if args.supervise:
        update(status='running',supervisor_pid=os.getpid(),
            started_local=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
        command=[sys.executable,'-u',str(ROOT/'run.py'),'--device','cuda',
                 '--steps','4362984','--output',str(OUTPUT)]
        proc=subprocess.Popen(command,cwd=WORKSPACE,stdin=subprocess.DEVNULL)
        update(training_pid=proc.pid,command=command)
        code=proc.wait()
        update(status='complete' if code==0 else 'failed',exit_code=code,
            ended_local=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    else:
        if JOB.exists() or OUTPUT.exists():
            raise SystemExit('Job/output already exists; refusing duplicate training')
        update(status='starting',output=str(OUTPUT),target_timesteps=4362984,
               density_fraction_bounds=[.1,.2],object_count_bounds=[69,136],n_envs=12)
        with (JOBS/f'{NAME}.log').open('ab',buffering=0) as log, \
             (JOBS/f'{NAME}.stderr.log').open('ab',buffering=0) as err:
            proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
                cwd=WORKSPACE,stdin=subprocess.DEVNULL,stdout=log,stderr=err,
                start_new_session=True,close_fds=True)
        print(json.dumps({'supervisor_pid':proc.pid,'job':str(JOB),'output':str(OUTPUT)}))


if __name__=='__main__':main()
