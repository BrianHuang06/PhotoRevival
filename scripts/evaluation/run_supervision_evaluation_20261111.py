"""Execute syntax-corrected frozen evaluation after both original training stages."""
from pathlib import Path
import os,subprocess,sys,time
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_supervision_recipe_20261111'


def main():
    p=verify_protocol(OUT/'protocol.json');amendment=read(OUT/'evaluation_amendment.json')
    assert sha(amendment['corrected_evaluator'])==amendment['corrected_evaluator_sha256']
    for arm in p['arms']:
        assert read(OUT/('train_'+arm+'_execution.json'))['returncode']==0
        summary=read(Path(read(p['configs'][arm])['output_dir'])/'training_summary.json')
        assert summary['optimizer_steps']==142 and summary['protocol_sha256']==sha(OUT/'protocol.json')
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',
        HF_HOME='D:/PhotoRevivalData/cache/huggingface',TORCH_HOME='D:/PhotoRevivalData/cache/torch',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    for arm in ('base','automatic','mixed','summarize'):
        stage='eval_'+arm+'_v2';marker=OUT/(stage+'_execution.json')
        if marker.exists():
            assert read(marker)['returncode']==0;continue
        start=time.monotonic()
        command=[sys.executable,'-X','utf8','-m','scripts.evaluation.evaluate_supervision_recipe_20261111_v2',arm]
        with (OUT/(stage+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            print(stage,'PID',proc.pid,flush=True)
            while proc.poll() is None:
                write(OUT/'status.json',dict(stage=stage,pid=proc.pid,elapsed_seconds=time.monotonic()-start,status='running'))
                time.sleep(5)
        record=dict(stage=stage,returncode=proc.returncode,seconds=time.monotonic()-start,protocol_sha256=sha(OUT/'protocol.json'),
                    evaluation_amendment_sha256=sha(OUT/'evaluation_amendment.json'))
        write(marker,record);print(record,flush=True)
        if proc.returncode:
            write(OUT/'status.json',dict(**record,status='failed'));raise RuntimeError(stage+' failed')
    write(OUT/'status.json',dict(status='numerical_evaluation_complete_visual_review_pending',protocol_sha256=sha(OUT/'protocol.json')))


if __name__=='__main__':main()
