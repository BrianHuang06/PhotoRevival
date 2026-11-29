"""Resume only the repair/evaluation stages after the documented runtime fix."""
import sys,time,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/real_red_fusion_20261118'
amendment=json.loads((OUT/'repair_runtime_amendment_v2.json').read_text(encoding='utf8'))
for path,h in amendment['v2_hashes'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
assert json.loads((OUT/'detection_complete.json').read_text(encoding='utf8'))['passed']
stages=[('repair_v2','scripts/evaluation/repair_real_red_fusion_20261118_v2.py',[]),('analysis_v2','scripts/evaluation/analyze_real_red_fusion_20261118_v2.py',[]),('repair_preview_v2','scripts/evaluation/preview_real_red_fusion_20261118_v2.py',['final']),('report','scripts/evaluation/report_real_red_fusion_20261118.py',[])]
start=time.monotonic()
for name,path,args in stages:
    (OUT/'pipeline_status_v2.json').write_text(json.dumps(dict(stage=name,status='running',elapsed=time.monotonic()-start),indent=2),encoding='utf8')
    with (OUT/(name+'_console.log')).open('a',encoding='utf8') as log:
        result=subprocess.run([sys.executable,'-X','utf8',str(ROOT/path),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        (OUT/'pipeline_status_v2.json').write_text(json.dumps(dict(stage=name,status='failed',returncode=result.returncode),indent=2),encoding='utf8');raise SystemExit(result.returncode)
    print('STAGE_COMPLETE',name,flush=True)
(OUT/'pipeline_status_v2.json').write_text(json.dumps(dict(stage='complete_pending_visual_review',status='computed',elapsed=time.monotonic()-start),indent=2),encoding='utf8')
