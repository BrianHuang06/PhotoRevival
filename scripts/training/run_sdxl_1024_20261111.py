"""Sequential bounded run with durable logs; stop visibly at the first failure."""
from pathlib import Path
import subprocess,sys,time,json
from photo_revival.training.supervision_lora_trainer import read,write,sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_train1024_20261111'

def main():
    assert read(Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111/verification.json'))['passed']
    phases=[('freeze','scripts.training.train_sdxl_1024_20261111','freeze'),
        ('cache_probe','scripts.training.train_sdxl_1024_20261111','cache_probe'),
        ('check','scripts.training.train_sdxl_1024_20261111','check'),
        ('cache','scripts.training.train_sdxl_1024_20261111','cache'),
        ('train','scripts.training.train_sdxl_1024_20261111','train'),
        ('real_detection','scripts.evaluation.evaluate_sdxl_1024_20261111','prepare_real'),
        ('new1024','scripts.evaluation.evaluate_sdxl_1024_20261111','new1024'),
        ('old512','scripts.evaluation.evaluate_sdxl_1024_20261111','old512'),
        ('base','scripts.evaluation.evaluate_sdxl_1024_20261111','base'),
        ('summarize','scripts.evaluation.evaluate_sdxl_1024_20261111','summarize')]
    state=read(OUT/'execution.json') if (OUT/'execution.json').exists() else dict(completed=[],status='ready')
    for name,module,action in phases:
        if name in state['completed']:continue
        if (OUT/'protocol_v2.json').exists():module+='_v2'
        state.update(status='running',phase=name,phase_started=time.time());write(OUT/'execution.json',state)
        logpath=OUT/(name+'.log')
        with logpath.open('a',encoding='utf-8') as log:
            print('START',name,flush=True)
            process=subprocess.Popen([sys.executable,'-X','utf8','-m',module,action],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state['pid']=process.pid;write(OUT/'execution.json',state)
            rc=process.wait()
        if rc:
            state.update(status='failed',exit_code=rc,log=str(logpath));write(OUT/'execution.json',state)
            print('FAILED',name,rc,flush=True);sys.exit(rc)
        state['completed'].append(name);state.update(status='phase_complete',exit_code=0);write(OUT/'execution.json',state)
        print('DONE',name,flush=True)
    state.update(status='computed_visual_review_pending');write(OUT/'execution.json',state)

if __name__=='__main__':main()
