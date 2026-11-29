"""Follow this authorized training through all evaluation phases; stop on any failure."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_r8_full_20261109'


def main():
    while not (OUT/'training_execution.json').exists():
        time.sleep(2)
    training=json.loads((OUT/'training_execution.json').read_text())
    assert training['returncode']==0 and training['summary']['optimizer_steps']==429
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1')
    evaluator='scripts/evaluation/evaluate_sdxl_r8_full_20261109.py'
    phases=[('freeze',[evaluator,'freeze']),('base',[evaluator,'base']),('lora',[evaluator,'lora']),
            ('measure',[evaluator,'measure']),('verify',[evaluator,'verify']),
            ('report',['scripts/evaluation/report_sdxl_r8_full_20261109.py'])]
    for name,arguments in phases:
        result_path=OUT/f'phase_{name}.json'
        if result_path.exists() and json.loads(result_path.read_text())['returncode']==0:
            print('Already complete: '+name,flush=True);continue
        started=time.monotonic();attempt=len(list(OUT.glob(f'evaluation_{name}_*.log')))+1
        logpath=OUT/f'evaluation_{name}_{attempt}.log'
        with logpath.open('w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-X','utf8',*arguments],cwd=ROOT,env=env,
                                  stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            (OUT/'active_evaluation.json').write_text(json.dumps(dict(phase=name,pid=proc.pid,log=str(logpath))),encoding='utf-8')
            print(f'Phase {name} PID {proc.pid}: {logpath}',flush=True)
            code=proc.wait()
        result_path.write_text(json.dumps(dict(returncode=code,seconds=time.monotonic()-started,log=str(logpath)),indent=2),encoding='utf-8')
        if code!=0:
            raise RuntimeError(f'Evaluation phase {name} failed; inspect {logpath}')
        print('Completed: '+name,flush=True)
    (OUT/'active_evaluation.json').write_text(json.dumps(dict(phase='complete_pending_visual_review')),encoding='utf-8')
    print('All outputs, metrics and full-photo gallery completed; visual review still required',flush=True)


if __name__=='__main__':
    main()
