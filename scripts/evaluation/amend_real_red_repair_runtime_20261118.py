"""Preserve failed v1; isolate SDXL from the EoMT Transformers overlay in explicit v2."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/real_red_fusion_20261118'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
assert json.loads((OUT/'pipeline_status.json').read_text(encoding='utf8'))['stage']=='repair'
assert not (OUT/'repair_reproduction.json').exists()
assert not list((OUT/'repair').glob('*/*.json'))
original=ROOT/'scripts/evaluation/repair_real_red_fusion_20261118.py'
s=original.read_text(encoding='utf8').replace('from scripts.training import train_real_red_fusion_20261118 as t\n','')
s=s.replace("OUT=t.OUT;PRIOR=core.BASE/'fusion_repair_cfg1_20261116';EXPAND=t.EXPAND", "OUT=core.BASE/'real_red_fusion_20261118';PRIOR=core.BASE/'fusion_repair_cfg1_20261116';EXPAND=core.BASE/'thin_expansion_20261116/v2'")
s=s.replace("dp=t.verify();old=", "dp=read(OUT/'protocol_v2.json');assert sha(ROOT/'scripts/training/train_real_red_fusion_20261118.py')==dp['train_script_sha256'];old=")
s=s.replace('repair_protocol.json','repair_protocol_v2.json').replace('analyze_real_red_fusion_20261118.py','analyze_real_red_fusion_20261118_v2.py')
dest=ROOT/'scripts/evaluation/repair_real_red_fusion_20261118_v2.py';assert not dest.exists();dest.write_text(s,encoding='utf8')
analysis=ROOT/'scripts/evaluation/analyze_real_red_fusion_20261118.py'
s=analysis.read_text(encoding='utf8').replace('repair_protocol.json','repair_protocol_v2.json').replace('repair_real_red_fusion_20261118.py','repair_real_red_fusion_20261118_v2.py')
adest=ROOT/'scripts/evaluation/analyze_real_red_fusion_20261118_v2.py';assert not adest.exists();adest.write_text(s,encoding='utf8')
preview=ROOT/'scripts/evaluation/preview_real_red_fusion_20261118.py';s=preview.read_text(encoding='utf8').replace('repair_protocol.json','repair_protocol_v2.json')
pdest=ROOT/'scripts/evaluation/preview_real_red_fusion_20261118_v2.py';assert not pdest.exists();pdest.write_text(s,encoding='utf8')
runner=ROOT/'scripts/evaluation/run_real_red_followup_20261118_v2.py'
runner.write_text('''"""Resume only the repair/evaluation stages after the documented runtime fix."""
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
''',encoding='utf8')
write(OUT/'repair_runtime_amendment_v2.json',dict(reason='v1 imported the EoMT training module into the SDXL process, prepending Transformers5.6.2 overlay; diffusers requires FLAX_WEIGHTS_NAME from project Transformers. ImportError before any repair inference.',scope='Remove training-module import from SDXL-only runner; use same constants and protocol read/hash check. No changed data, weights, detection masks, thresholds, repair settings, endpoints or scoring. Separate v2 repair protocol and readers; v1 scripts/protocol/log preserved.',v1_hashes={str(x):sha(x) for x in [original,analysis,preview,OUT/'repair_protocol.json',OUT/'repair_console.log']},v2_hashes={str(x):sha(x) for x in [dest,adest,pdest,runner]},training_repeated=False,detection_repeated=False,repairs_before_failure=0))
print('AMENDMENT_WRITTEN')
