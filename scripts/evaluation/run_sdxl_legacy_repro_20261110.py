"""Wait for this run's full training, then execute each frozen inference arm."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_legacy_repro_20261110'

def main():
    start=time.monotonic()
    while not (OUT/'training_execution.json').exists():
        if time.monotonic()-start>7200:
            raise TimeoutError('Full training did not complete within two hours')
        time.sleep(2)
    execution=json.loads((OUT/'training_execution.json').read_text(encoding='utf-8'))
    assert execution['returncode']==0 and execution['summary']['optimizer_steps']==429
    env=os.environ.copy()
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1')
    for action in ('freeze','base','r8_old_inference','r4_reproduced','report'):
        if action=='report':
            command=[sys.executable,'-X','utf8','scripts/evaluation/report_sdxl_legacy_repro_20261110.py']
        else:
            command=[sys.executable,'-X','utf8','scripts/evaluation/evaluate_sdxl_legacy_repro_20261110.py',action]
        print('Starting',action,flush=True)
        with (OUT/f'{action}_console.log').open('w',encoding='utf-8') as stream:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            print((OUT/f'{action}_console.log').read_text(encoding='utf-8')[-5000:],flush=True)
            raise RuntimeError(f'{action} failed with {result.returncode}; stopped without fallback')
        print('Completed',action,flush=True)
    print('All468 outputs and local report completed; visual review still required',flush=True)

if __name__=='__main__':
    main()
