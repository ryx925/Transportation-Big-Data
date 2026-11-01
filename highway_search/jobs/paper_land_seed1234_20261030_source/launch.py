"""Detach a supervised WSL training process and keep its exit status on disk."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import hashlib

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
NAME = 'paper_land_seed1234_20261030'
OUTPUT = ROOT.parent / 'runs' / NAME
JOBS = ROOT.parent / 'jobs'
JOB = JOBS / f'{NAME}.json'


def update(**kwargs):
    state = json.loads(JOB.read_text()) if JOB.exists() else {}
    state.update(kwargs)
    tmp = JOB.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(JOB)


if __name__ == '__main__':
    JOBS.mkdir(exist_ok=True)
    if '--supervise' in sys.argv:
        update(status='running', supervisor_pid=os.getpid(), started_unix=time.time())
        cmd = [sys.executable, '-u', str(ROOT / 'run.py'), '--stop-mode', 'land',
               '--device', 'cuda', '--output', str(OUTPUT)]
        proc = subprocess.Popen(cmd, cwd=WORKSPACE)
        update(training_pid=proc.pid, command=cmd)
        code = proc.wait()
        update(status='complete' if code == 0 else 'failed', exit_code=code, ended_unix=time.time())
    else:
        if OUTPUT.exists() or JOB.exists():
            raise SystemExit('Output or job already exists; refusing duplicate training')
        snapshot = JOBS / f'{NAME}_source'
        snapshot.mkdir()
        hashes = {}
        for name in ['adapter.py', 'run.py', 'checks.py', 'launch.py']:
            content = (ROOT / name).read_bytes()
            (snapshot / name).write_bytes(content)
            hashes[name] = hashlib.sha256(content).hexdigest()
        update(status='starting', output=str(OUTPUT), source_sha256=hashes)
        with (JOBS / f'{NAME}.log').open('ab', buffering=0) as log:
            proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--supervise'],
                cwd=WORKSPACE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
        print(json.dumps({'supervisor_pid': proc.pid, 'job': str(JOB), 'output': str(OUTPUT)}))
