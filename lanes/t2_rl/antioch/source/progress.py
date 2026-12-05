from pathlib import Path
import csv,json,subprocess,time
ROOT=Path(__file__).resolve().parent
out=dict(time=time.time(),complete=(ROOT/'job_complete.json').exists(),logs={},runs=[])
for p in sorted((ROOT/'logs').glob('*.log')):out['logs'][p.stem]=p.read_text()[-1800:]
for p in sorted((ROOT/'lanes/t2_rl/runs').glob('*/config.json')):
 c=json.loads(p.read_text())['config'];r=dict(run=p.parent.name,seed=c['seed'],stage=c['stage'])
 for curve in sorted((p.parent/'csv').glob('curve_*.csv')):
  with curve.open() as f:rows=list(csv.DictReader(f))
  if rows:r[curve.stem]=rows[-1]
 out['runs'].append(r)
try:out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip()
except Exception as exc:out['gpu_error']=str(exc)
(ROOT/'progress_latest.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
