"""Launch and supervise a detached, logged WSL training run."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def write_state(out, status, **extra):
    path=out/'job.json'
    data=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    data.update(status=status,updated_at=now(),**extra)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--launch',action='store_true')
    mode.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=500)
    args=parser.parse_args()
    out=args.output.resolve()
    if args.launch:
        if out.exists() and any(out.iterdir()):
            parser.error('Use a new output directory')
        out.mkdir(parents=True,exist_ok=True)
        snapshot=out/'source'
        package=snapshot/'coverage_repro'
        package.mkdir(parents=True)
        hashes={}
        for source in Path(__file__).parent.glob('*.py'):
            shutil.copy2(source,package/source.name)
            hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
        (out/'source_manifest.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
        write_state(out,'LAUNCHING',started_at=now(),python=sys.executable,
                    episodes_per_agent=args.episodes,agents=3,train_every=1,
                    note='Fixed map/network; update-frequency control experiment; no PDOK.')
        with (out/'supervisor.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen([sys.executable,'-u','-m','coverage_repro.job','--worker',
                                      '--output',str(out),'--episodes',str(args.episodes)],
                                     cwd=snapshot,stdin=subprocess.DEVNULL,
                                     stdout=log,stderr=subprocess.STDOUT,
                                     start_new_session=True)
        print(json.dumps(dict(pid=process.pid,output=str(out),status='LAUNCHED'),indent=2))
        return
    try:
        command=[sys.executable,'-u','-m','coverage_repro.run','--episodes',str(args.episodes),
                 '--size','20','--agents','3','--seed','42','--batch-size','128',
                 '--train-every','1','--checkpoint-every','25','--threads','1',
                 '--device','cuda','--variants','improved','--output',str(out)]
        write_state(out,'TRAINING',supervisor_pid=os.getpid(),command=command)
        with (out/'run.log').open('a',encoding='utf-8') as log:
            result=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            write_state(out,'FAILED',exit_code=result.returncode,stage='training')
            return
        write_state(out,'EVALUATING')
        command=[sys.executable,'-u','-m','coverage_repro.evaluate',str(out),'--random-starts','10']
        with (out/'run.log').open('a',encoding='utf-8') as log:
            result=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write_state(out,'COMPLETE' if result.returncode==0 else 'FAILED',
                    exit_code=result.returncode,stage='evaluation',finished_at=now())
    except Exception:
        write_state(out,'FAILED',error=traceback.format_exc(),finished_at=now())
        raise


if __name__=='__main__':
    main()
