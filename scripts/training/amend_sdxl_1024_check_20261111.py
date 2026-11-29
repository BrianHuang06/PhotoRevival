"""Preserve v1; extend implementation-only check through first nonzero warmup LR."""
from pathlib import Path
from photo_revival.training.supervision_lora_trainer import read,write,sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_train1024_20261111'

def main():
    assert not (OUT/'protocol_v2.json').exists()
    p=read(OUT/'protocol.json')
    train=ROOT/'scripts/training/train_sdxl_1024_20261111.py'
    evaluator=ROOT/'scripts/evaluation/evaluate_sdxl_1024_20261111.py'
    train2=train.with_name(train.stem+'_v2.py');eval2=evaluator.with_name(evaluator.stem+'_v2.py')
    text=train.read_text(encoding='utf-8')
    assert text.count('schedule=schedule[:4]')==2
    text=text.replace('schedule=schedule[:4]','schedule=schedule[:8]')
    text=text.replace("CACHE=WEIGHTS/'latent_cache'","CACHE=WEIGHTS/'latent_cache_v2'")
    text=text.replace("'implementation_check' if check","'implementation_check_v2' if check")
    # Only run protocol references change; keep DATA/protocol.json references intact.
    text=text.replace("OUT/'protocol.json'","OUT/'protocol_v2.json'")
    train2.write_text(text,encoding='utf-8')
    eval2.write_text(evaluator.read_text(encoding='utf-8').replace("OUT/'protocol.json'","OUT/'protocol_v2.json'"),encoding='utf-8')
    p['implementation_hashes'].update({str(x):sha(x) for x in (train2,eval2,Path(__file__))})
    p['implementation_check']=dict(samples=8,updates=2,reason='First warmup optimizer step uses LR0; second step must change FP32 LoRA parameters',
        original_failed_check=str(OUT/'check.log'),formal_training_started=False)
    p['amends_protocol_sha256']=sha(OUT/'protocol.json')
    write(OUT/'protocol_v2.json',p)
    write(OUT/'implementation_amendment.json',dict(original_protocol_sha256=sha(OUT/'protocol.json'),
        amended_protocol_sha256=sha(OUT/'protocol_v2.json'),reason=p['implementation_check']['reason'],
        original_implementations_preserved=True,data_and_formal_budget_unchanged=True,new_files={str(x):sha(x) for x in (train2,eval2)}))
    state=read(OUT/'execution.json');write(OUT/'execution_attempt1.json',state)
    for name in ('cache_manifest.json','cache_complete.json','cache_probe.log','check.log'):
        path=OUT/name
        if path.exists():path.rename(OUT/(path.stem+'_attempt1'+path.suffix))
    write(OUT/'execution.json',dict(completed=['freeze'],status='amended_ready',protocol=str(OUT/'protocol_v2.json')))
    print('Frozen protocol_v2:8-sample implementation check, unchanged formal run',flush=True)

if __name__=='__main__':main()
