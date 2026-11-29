from pathlib import Path
import subprocess,sys,time
from photo_revival.training.supervision_lora_trainer import read,write
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3'
def main():
    state=read(OUT/'execution.json') if (OUT/'execution.json').exists() else dict(completed=[])
    for arm in ('new1024','old512','base','summarize'):
        if arm in state['completed']:continue
        state.update(status='running',phase=arm,started=time.time());write(OUT/'execution.json',state)
        with (OUT/(arm+'.log')).open('a',encoding='utf-8') as log:
            print('START corrected',arm,flush=True)
            child=subprocess.Popen([sys.executable,'-X','utf8','-m','scripts.evaluation.evaluate_sdxl_1024_20261111_v3',arm],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state['pid']=child.pid;write(OUT/'execution.json',state);rc=child.wait()
        if rc:
            state.update(status='failed',exit_code=rc);write(OUT/'execution.json',state);sys.exit(rc)
        state['completed'].append(arm);write(OUT/'execution.json',state);print('DONE corrected',arm,flush=True)
    state.update(status='computed_visual_review_pending');write(OUT/'execution.json',state)
if __name__=='__main__':main()
