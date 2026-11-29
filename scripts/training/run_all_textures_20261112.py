"""Sequential bounded run; stop on failure, never extend training automatically."""
from pathlib import Path
import subprocess,sys,time,json
from photo_revival.training.supervision_lora_trainer import write,read,sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/all_textures1024_20261112'

def main():
    assert read(Path('D:/PhotoRevivalData/datasets/all_textures1024_detail_20261112/verification.json'))['passed']
    stages=[('prepare_evaluation','scripts.evaluation.evaluate_all_textures_20261112',['prepare']),
        ('freeze','scripts.training.freeze_all_textures_20261112',[]),
        ('baseline_reproduction','scripts.evaluation.evaluate_all_textures_20261112',['reproduce']),
        ('cache_probe','scripts.training.train_all_textures_20261112',['cache_probe']),
        ('implementation_check','scripts.training.train_all_textures_20261112',['check']),
        ('cache','scripts.training.train_all_textures_20261112',['cache']),
        ('train','scripts.training.train_all_textures_20261112',['train']),
        ('evaluate_new','scripts.evaluation.evaluate_all_textures_20261112',['new']),
        ('evaluate_current','scripts.evaluation.evaluate_all_textures_20261112',['current']),
        ('summarize','scripts.evaluation.evaluate_all_textures_20261112',['summarize'])]
    state=read(OUT/'pipeline.json') if (OUT/'pipeline.json').exists() else dict(completed_stages=[],status='running')
    for stage,module,args in stages:
        if stage in state['completed_stages']:continue
        state.update(status='running',stage=stage,stage_started_epoch=time.time());write(OUT/'pipeline.json',state)
        print('STAGE '+stage,flush=True)
        with (OUT/(stage+'.log')).open('a',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-X','utf8','-m',module,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            state.update(status='failed',exit_code=result.returncode);write(OUT/'pipeline.json',state)
            print('FAILED '+stage+'; see '+str(OUT/(stage+'.log')),flush=True);raise SystemExit(result.returncode)
        state['completed_stages'].append(stage);state['last_stage_seconds']=time.time()-state['stage_started_epoch'];write(OUT/'pipeline.json',state)
        print('DONE '+stage+' '+str(round(state['last_stage_seconds']))+'s',flush=True)
    state.update(status='visual_review_pending',stage='visual_review');write(OUT/'pipeline.json',state)
    print('ALL COMPUTATION COMPLETE; visual review and delivery remain',flush=True)

if __name__=='__main__':main()
