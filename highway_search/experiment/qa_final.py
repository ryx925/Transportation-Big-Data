from pathlib import Path
import subprocess
import sys
import json
import numpy as np
from adapter import ROOT, geometry

out=ROOT.parent/'results/final_20261031'
scripts=Path('/mnt/c/Users/24171/.codex/skills/nature-figure/scripts')
failed=[]
for name in ['01_learning','02_test_distribution','03_routes']:
    for tool,args in [('audit_pdf_text.py',['--min-pt','5']),
        ('audit_figure_collisions.py',['--json-out',str(out/f'{name}.collision.json')])]:
        r=subprocess.run([sys.executable,str(scripts/tool),str(out/f'{name}.pdf'),*args],capture_output=True,text=True)
        (out/f'{name}.{tool}.log').write_text(r.stdout+r.stderr)
        print(name,tool,r.returncode,r.stdout[-300:],flush=True)
        if r.returncode: failed.append((name,tool,r.returncode))
_,road,allowed,_=geometry()
rows=json.loads((out/'test_episodes.json').read_text())
for r in rows:
    path=np.array(r['path_rc'])
    assert allowed[path[:,0],path[:,1]].all()
    assert (np.abs(np.diff(path.astype(int),axis=0)).sum(axis=1)==1).all()
(out/'trajectory_audit.json').write_text(json.dumps({'episodes_checked':len(rows),'all_paths_within_corridor':True,'all_moves_cardinal':True},indent=2))
if failed: raise SystemExit(str(failed))
