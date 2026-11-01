"""Run source, rendered-glyph and collision checks on final analysis figures."""
from pathlib import Path
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/analysis_20261101'
QA=OUT/'qa'
TOOLS=Path('/mnt/c/Users/24171/.codex/skills/nature-figure/scripts')
commands=[('source',[str(TOOLS/'validate_figure.py'),str(ROOT/'plot_analysis.py')])]
for name in ('01_learning','02_diagnostics','03_routes'):
    commands.extend([
        (name+'_glyphs',[str(TOOLS/'audit_pdf_text.py'),str(QA/f'{name}.pdf'),'--min-pt','5']),
        (name+'_collisions',[str(TOOLS/'audit_figure_collisions.py'),str(QA/f'{name}.pdf'),
                             '--json-out',str(QA/f'{name}.collisions.json')])])
results=[]
for name,args in commands:
    r=subprocess.run([sys.executable,*args],capture_output=True,text=True)
    (QA/f'{name}.log').write_text(r.stdout+r.stderr,encoding='utf-8')
    results.append({'check':name,'exit_code':r.returncode,'log':f'{name}.log'})
    print(name,r.returncode,(r.stdout+r.stderr)[-180:],flush=True)
(QA/'checks.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
raise SystemExit(1 if any(r['exit_code'] for r in results) else 0)
