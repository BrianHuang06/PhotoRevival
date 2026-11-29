"""Sequential new training and fixed evaluation; fails visibly without promotion."""
from pathlib import Path
import os
import subprocess
import sys
import time
from photo_revival.training.supervision_lora_trainer import read,write,verify_protocol,sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_supervision_recipe_20261111'


def main():
    p=verify_protocol(OUT/'protocol.json')
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',
        HF_HOME='D:/PhotoRevivalData/cache/huggingface',TORCH_HOME='D:/PhotoRevivalData/cache/torch',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    stages=[]
    for arm in p['arms']:
        stages.append(('train_'+arm,[sys.executable,'-X','utf8','scripts/training/train_diffusion_lora.py',
            '--config',p['configs'][arm],'--train','--supervision-protocol',str(OUT/'protocol.json'),'--arm',arm]))
    for arm in ('base','automatic','mixed','summarize'):
        stages.append(('eval_'+arm,[sys.executable,'-X','utf8','-m','scripts.evaluation.evaluate_supervision_recipe_20261111',arm]))
    for stage,command in stages:
        marker=OUT/(stage+'_execution.json')
        if marker.exists():
            old=read(marker)
            if old['returncode']!=0: raise RuntimeError('Previous stage failed; investigate before explicit new attempt')
            assert old['protocol_sha256']==sha(OUT/'protocol.json');continue
        start=time.monotonic()
        with (OUT/(stage+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            print(stage,'PID',proc.pid,flush=True)
            while proc.poll() is None:
                write(OUT/'status.json',dict(stage=stage,pid=proc.pid,elapsed_seconds=time.monotonic()-start,status='running'))
                time.sleep(5)
        record=dict(stage=stage,returncode=proc.returncode,seconds=time.monotonic()-start,protocol_sha256=sha(OUT/'protocol.json'))
        write(marker,record);print(record,flush=True)
        if proc.returncode:
            write(OUT/'status.json',dict(**record,status='failed'));raise RuntimeError(stage+' failed; see log')
    write(OUT/'status.json',dict(status='numerical_evaluation_complete_visual_review_pending',protocol_sha256=sha(OUT/'protocol.json')))


if __name__=='__main__':main()
