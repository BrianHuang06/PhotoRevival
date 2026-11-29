"""Continue the authorized comparison after the pinned download verifies."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/realvis_pretrained_20261110'
SOURCE=Path('D:/PhotoRevivalData/models/RealVisXL_V4.0_inpainting/download_source.json')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    while True:
        try:
            if json.loads(SOURCE.read_text(encoding='utf-8'))['status']=='complete_sha256_verified':break
        except (FileNotFoundError,json.JSONDecodeError):pass
        if time.monotonic()-start>14400:raise TimeoutError('Download not verified within four hours')
        time.sleep(2)
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1')
    for action in ('freeze','infer','report'):
        script='scripts/evaluation/'+('report_realvis_20261110.py' if action=='report' else 'evaluate_realvis_20261110.py')
        command=[sys.executable,'-X','utf8',script]+([] if action=='report' else [action])
        print('Starting '+action,flush=True)
        with (OUT/f'{action}_console.log').open('w',encoding='utf-8') as stream:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            print((OUT/f'{action}_console.log').read_text(encoding='utf-8')[-4000:],flush=True)
            raise RuntimeError(f'{action} failed: {result.returncode}')
        print('Completed '+action,flush=True)
    print('84 candidate outputs and gallery ready; visual review required',flush=True)

if __name__=='__main__':main()
