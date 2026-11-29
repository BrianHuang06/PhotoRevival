"""Freeze corrected evaluation; preserve training and invalid evaluation evidence."""
from pathlib import Path
import shutil,json
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'artifacts/evaluations/sdxl_train1024_20261111'
OUT=OLD/'evaluation_v3'
DATA=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_validation_v2_20261111')

def main():
    assert not OUT.exists(),'Never overwrite evaluation'
    assert read(DATA/'verification.json')['passed']
    p=verify_protocol(OLD/'protocol_v2.json');training_digest=sha(OLD/'protocol_v2.json')
    config=read(p['config']);summary_path=Path(config['output_dir'])/'training_summary.json'
    summary=read(summary_path)
    assert summary['protocol_sha256']==training_digest and summary['optimizer_steps']==568
    OUT.mkdir();shutil.copyfile(OLD/'real_cases.json',OUT/'real_cases.json')
    original=ROOT/'scripts/evaluation/evaluate_sdxl_1024_20261111_v2.py'
    new=ROOT/'scripts/evaluation/evaluate_sdxl_1024_20261111_v3.py'
    code=original.read_text(encoding='utf-8')
    code=code.replace("OUT=ROOT/'artifacts/evaluations/sdxl_train1024_20261111'","OUT=ROOT/'artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3'")
    code=code.replace("OUT/'protocol_v2.json'","OUT/'protocol.json'")
    guard="summary['protocol_sha256']==sha(OUT/'protocol.json')"
    assert code.count(guard)==1
    code=code.replace(guard,"summary['protocol_sha256']==p['training_protocol_sha256']")
    new.write_text(code,encoding='utf-8')
    oldrows={r['id']:r for r in read(Path(p['release'])/'validation.json')}
    newrows=read(DATA/'validation.json');reuse=[]
    for r in newrows:
        old=oldrows[r['id']]
        equal=all(r['hashes'][key]==digest for key,digest in old['hashes'].items())
        if not equal:continue
        for arm in ('new1024','old512'):
            recpath=OLD/'validation'/r['id']/(arm+'.json')
            if not recpath.exists():continue
            rec=read(recpath);assert rec['protocol_sha256']==training_digest and sha(rec['output'])==rec['output_sha256']
            reuse.append(dict(group='validation',id=r['id'],arm=arm,record=str(recpath),record_sha256=sha(recpath),
                reason='All input/target/automatic/role assets byte-identical after correction'))
    for r in read(OUT/'real_cases.json'):
        source=OLD/'real'/r['id'];dest=OUT/'real'/r['id'];dest.mkdir(parents=True)
        for name in ('input.png','mask.png','score.npz','overlay.png','detection.json'):
            shutil.copyfile(source/name,dest/name)
        for arm in ('new1024','old512'):
            path=source/(arm+'.json')
            if not path.exists():continue
            rec=read(path);assert rec['protocol_sha256']==training_digest and sha(rec['output'])==rec['output_sha256']
            reuse.append(dict(group='real',id=r['id'],arm=arm,record=str(path),record_sha256=sha(path),
                reason='Real photos, masks and inference settings unchanged; no synthetic blend involved'))
    p.update(purpose='Corrected development evaluation only; no retraining',training_protocol=str(OLD/'protocol_v2.json'),
        training_protocol_sha256=training_digest,training_release=p['release'],release=str(DATA),
        supersedes_invalid_evaluation=str(OLD),reason='uint8 tone*alpha overflow made intended bright/white probes dark; old synthetic metrics invalid',
        reuse=reuse,real_detection='Reuse hash-verified fresh fixed-detector outputs produced in this same task; no manual masks')
    p['implementation_hashes'].update({str(path):sha(path) for path in [new,Path(__file__),
        ROOT/'scripts/data/prepare_sdxl_1024_validation_v2_20261111.py',ROOT/'tests/test_sdxl1024_validation_blend.py']})
    p['data_hashes'].update({str(path):sha(path) for path in [DATA/'validation.json',DATA/'protocol.json',DATA/'verification.json',
        OUT/'real_cases.json',summary_path,Path(config['output_dir'])/'final/adapter_model.safetensors']})
    for item in reuse:p['data_hashes'][item['record']]=item['record_sha256']
    write(OUT/'protocol.json',p);digest=sha(OUT/'protocol.json')
    for item in reuse:
        old=read(item['record']);dest=OUT/item['group']/item['id'];dest.mkdir(parents=True,exist_ok=True)
        output=dest/(item['arm']+'.png');shutil.copyfile(old['output'],output)
        rec=dict(old,output=str(output),protocol_sha256=digest,reused=True,
            original_inference_protocol_sha256=old['protocol_sha256'],original_record=item['record'],original_record_sha256=item['record_sha256'],reuse_reason=item['reason'])
        write(dest/(item['arm']+'.json'),rec)
        raw=Path(item['record']).with_name(item['arm']+'_raw.png')
        if raw.exists():shutil.copyfile(raw,dest/raw.name)
    invalid=dict(status='superseded_invalid_synthetic_validation',reason=p['reason'],
        invalid_claim='Original1024 synthetic validation all-damage MSE reduction59.7% is withdrawn',
        training_unchanged=True,training_adapter_sha256=summary['adapter_sha256'],real_outputs_valid=True,
        corrected_protocol=str(OUT/'protocol.json'),corrected_protocol_sha256=digest,reused_outputs=len(reuse),
        original_paired_outputs_retained=True,old_inference_interrupted_to_avoid_invalid_tests=True)
    write(OLD/'evaluation_invalidation.json',invalid)
    state=read(OLD/'execution.json');write(OLD/'execution_before_evaluation_correction.json',state)
    state.update(status='superseded_evaluation',new_execution=str(OUT/'execution.json'));write(OLD/'execution.json',state)
    print('Corrected evaluation frozen; reuse',len(reuse),'unchanged outputs; no training repeated',flush=True)

if __name__=='__main__':main()
