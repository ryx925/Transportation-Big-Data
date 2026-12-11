"""Supervise a detached local training/test run and record resource usage."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temp.replace(path)


def sample(process, writer, handle):
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    fields = [x.strip() for x in gpu.stdout.strip().splitlines()[0].split(',')] if gpu.returncode == 0 and gpu.stdout.strip() else ['']*4
    try:
        cpu = process.cpu_percent()
        rss = process.memory_info().rss / 1024**2
    except psutil.NoSuchProcess:
        cpu, rss = 0, 0
    writer.writerow([time.time(), cpu, rss, *fields])
    handle.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--train-hours', type=float, default=6.8)
    parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.train_hours <= 0:
        parser.error('Use a plain run name and a positive duration')
    output = ROOT.parent / 'runs' / args.name
    job_dir = ROOT.parent / 'runs' / (args.name + '-job')
    state_path = job_dir / 'job.json'
    if not args.supervise:
        if output.exists() or job_dir.exists():
            raise SystemExit('Run already exists; refusing to overwrite or duplicate it')
        job_dir.mkdir(parents=True)
        snapshot = job_dir / 'source'
        snapshot.mkdir()
        sources = [ROOT / name for name in ('adapter.py', 'run.py', 'launch_local.py')]
        sources += list((ROOT / 'highway_10m/configs').glob('*.yaml'))
        hashes = {}
        for source in sources:
            shutil.copy2(source, snapshot / source.name)
            hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
        write_json(state_path, {'status': 'starting', 'output': str(output), 'source_sha256': hashes,
                                'train_hours': args.train_hours, 'fresh_training': True})
        env = os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
        with (job_dir / 'training.log').open('ab', buffering=0) as log:
            proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                     '--name', args.name, '--train-hours', str(args.train_hours), '--supervise'],
                                    cwd=WORKSPACE, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        print(json.dumps({'supervisor_pid': proc.pid, 'job': str(state_path), 'output': str(output)}))
        return
    state = json.loads(state_path.read_text())
    command = [sys.executable, '-u', str(ROOT / 'run.py'), '--stop-mode', 'land', '--device', 'cuda',
               '--single-process', '--train-hours', str(args.train_hours), '--output', str(output)]
    proc = subprocess.Popen(command, cwd=WORKSPACE)
    state.update(status='running', supervisor_pid=os.getpid(), training_pid=proc.pid,
                 command=command, started_unix=time.time())
    write_json(state_path, state)
    process = psutil.Process(proc.pid)
    process.cpu_percent()
    with (job_dir / 'resources.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['unix_time', 'training_cpu_percent', 'training_rss_mib', 'gpu_util_percent',
                         'gpu_memory_mib', 'gpu_temperature_c', 'gpu_power_w'])
        while proc.poll() is None:
            try:
                sample(process, writer, handle)
            except Exception as error:
                print('Resource sampling error:', repr(error), flush=True)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    state.update(status='complete' if proc.returncode == 0 else 'failed', exit_code=proc.returncode,
                 ended_unix=time.time())
    write_json(state_path, state)
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
