"""Run all final-source and rendered figure checks; preserve machine-readable logs."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent/'results/row_coverage_comparison_20261104'
QA = OUT/'qa'
TOOLS = Path('/mnt/c/Users/24171/.codex/skills/nature-figure/scripts')
commands = [('source',[str(TOOLS/'validate_figure.py'),str(ROOT/'plot_row_comparison.py')])]
for name in ('01_comparison','02_routes'):
    commands.extend([
        (name+'_glyphs',[str(TOOLS/'audit_pdf_text.py'),str(QA/f'{name}.pdf'),'--min-pt','5']),
        (name+'_collisions',[str(TOOLS/'audit_figure_collisions.py'),str(QA/f'{name}.pdf'),
                            '--json-out',str(QA/f'{name}.collisions.json')])])
checks = []
for name,args in commands:
    r = subprocess.run([sys.executable,*args],capture_output=True,text=True)
    (QA/f'{name}.log').write_text(r.stdout+r.stderr,encoding='utf-8')
    checks.append({'check':name,'exit_code':r.returncode,'log':f'{name}.log'})
    print(name,r.returncode,(r.stdout+r.stderr)[-250:],flush=True)
(QA/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
raise SystemExit(1 if any(c['exit_code'] for c in checks) else 0)
