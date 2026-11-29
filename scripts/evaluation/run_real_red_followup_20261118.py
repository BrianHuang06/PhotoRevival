"""Sequential GPU stages; resumable output checks live in each stage, fail visibly."""
import sys,time,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/real_red_fusion_20261118'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
start=time.monotonic()
while not (OUT/'training_complete.json').exists():
    if time.monotonic()-start>1800:raise RuntimeError('Training did not finish within followup wait budget; inspect training log.')
    time.sleep(20)
assert read(OUT/'training_complete.json')['passed']
f=read(OUT/'evaluation_implementation.json');assert digest(f['script'])==f['sha256']
for path,h in read(OUT/'repair_implementation.json')['files'].items():assert digest(path)==h,path
stages=[('detection','scripts/evaluation/evaluate_real_red_fusion_20261118.py',[]),('detector_preview','scripts/evaluation/preview_real_red_fusion_20261118.py',['detection']),('repair','scripts/evaluation/repair_real_red_fusion_20261118.py',[]),('analysis','scripts/evaluation/analyze_real_red_fusion_20261118.py',[]),('repair_preview','scripts/evaluation/preview_real_red_fusion_20261118.py',['final']),('report','scripts/evaluation/report_real_red_fusion_20261118.py',[])]
for name,path,args in stages:
    (OUT/'pipeline_status.json').write_text(json.dumps(dict(stage=name,status='running',elapsed=time.monotonic()-start),indent=2),encoding='utf8')
    with (OUT/(name+'_console.log')).open('a',encoding='utf8') as log:
        result=subprocess.run([sys.executable,'-X','utf8',str(ROOT/path),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        (OUT/'pipeline_status.json').write_text(json.dumps(dict(stage=name,status='failed',returncode=result.returncode),indent=2),encoding='utf8');raise SystemExit(result.returncode)
    print('STAGE_COMPLETE',name,flush=True)
(OUT/'pipeline_status.json').write_text(json.dumps(dict(stage='complete_pending_visual_review',status='computed',elapsed=time.monotonic()-start),indent=2),encoding='utf8')
