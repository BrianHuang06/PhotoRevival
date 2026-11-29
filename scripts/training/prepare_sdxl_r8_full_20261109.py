"""Freeze one full training epoch and old-photo evaluation before optimization."""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/sdxl_r8_full_20261109'
DATA = ROOT / 'data/work/markedimages_v1/releases/texture_v3_512'
HIST = ROOT / 'artifacts/evaluations/face_loss_20261104'
BASE = Path('D:/PhotoRevivalData/models/sdxl-inpainting-0.1')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    if (OUT / 'protocol.json').exists():
        raise FileExistsError('Frozen experiment already exists')
    rows = list(csv.DictReader((DATA / 'manifest.csv').open(encoding='utf-8-sig')))
    assert Counter(r['split'] for r in rows) == Counter(train=1713, validation=198)
    train_sources = {r['source_id'] for r in rows if r['split']=='train'}
    validation_sources = {r['source_id'] for r in rows if r['split']=='validation'}
    assert len(train_sources)==571 and len(validation_sources)==66 and not train_sources & validation_sources
    files = {DATA / 'manifest.csv'}
    metadata = {}
    for row in rows:
        files.update(DATA / row[key] for key in ('degraded_path','clean_path','mask_path','metadata_path'))
        metadata[row['sample_id']] = read(DATA / row['metadata_path'])
    train_original_hashes = {metadata[r['sample_id']]['source_file_sha256'] for r in rows if r['split']=='train'}
    print(f'Freezing {len(files)} dataset files', flush=True)
    hashes = {str(path):sha(path) for path in sorted(files)}
    write(OUT / 'training_input_hashes.json', hashes)
    detector = ROOT / 'artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json'
    detector_checkpoint = Path(read(detector)['checkpoint'])
    assert sha(detector) == '1107f76e588c7b4422ddf27df8eeda78769b32213f14148eaa6e68f4a99db71a'
    assert sha(detector_checkpoint) == 'df7d8c152969399ebdfd5b23843ddbedd0ad02412f50d603a1fe9ef03cf8ec84'
    index = list(csv.DictReader((ROOT/'MarkedImages/indexes/dataset_index.csv').open(encoding='utf-8-sig')))
    source_lookup = {r['export_path'].replace('\\','/'):r['source_id'] for r in index}
    real=[]
    for row in read(HIST/'historical_records.json'):
        source=Path(row['source']); mask=HIST/'historical'/row['id']/'mask.png'; prior=row['outputs']['A']
        assert sha(source)==row['source_sha256'] and sha(mask)==row['mask_sha256'] and sha(prior['path'])==prior['sha256']
        try:
            sid=source_lookup.get(source.relative_to(ROOT/'MarkedImages').as_posix())
        except ValueError:
            sid=None
        real.append(dict(id=row['id'],input=str(source),input_sha256=row['source_sha256'],
            mask=str(mask),mask_sha256=row['mask_sha256'],A=prior,source_id=sid,
            overlaps_training_source=bool(sid in train_sources or row['source_sha256'] in train_original_hashes)))
    held=[]
    for row in read(ROOT/'artifacts/evaluations/fullflow_A_20261107/held_sources.json'):
        row=dict(row, file_hashes={key:sha(row[key]) for key in ('input','target','mask')})
        row['overlaps_training_original_hash']=row['file_hashes']['target'] in train_original_hashes
        held.append(row)
    assert not any(row['overlaps_training_original_hash'] for row in held)
    validation=[]
    for row in rows:
        if row['split']=='validation':
            validation.append(dict(id=row['sample_id'],source=row['source_id'],
                input=str(DATA/row['degraded_path']),target=str(DATA/row['clean_path']),mask=str(DATA/row['mask_path']),
                kind=row['sample_id'].rsplit('_',1)[-1],
                file_hashes={key:hashes[str(DATA/row[field])] for key,field in
                             [('input','degraded_path'),('target','clean_path'),('mask','mask_path')]}))
    write(OUT/'real_cases.json',real);write(OUT/'held_cases.json',held);write(OUT/'validation_cases.json',validation)
    config=read(ROOT/'artifacts/evaluations/sdxl_bf16_memory_20261109/r8_512.json')
    config.setdefault('prompt', 'restored old photo, clear, sharp, natural colors, high quality')
    config.update(output_dir='D:/PhotoRevivalData/experiments/sdxl_r8_full_20261109/rank8',
                  epochs=1,max_train_steps=429,smoke=False,allow_assistant_visual=True,
                  warmup_steps=15,eval_every=100,save_every=100,checkpoint_steps=[150,300],memory_profile=True)
    write(OUT/'training_config.json',config)
    base_source=read(BASE/'restoration_source.json')
    assert base_source['status']=='complete_sha256_verified'
    original=read(ROOT/'artifacts/evaluations/unified_training_control_20260921/protocol.json')
    for entry in base_source['verified_files']:
        if entry['path'].endswith('.safetensors'):
            assert (BASE/entry['path']).stat().st_size==entry['bytes']
    code={str(ROOT/path):sha(ROOT/path) for path in [
        'scripts/training/train_diffusion_lora.py','src/photo_revival/training/diffusion_lora_trainer.py',
        'src/photo_revival/training/diffusion_mainline.py','src/photo_revival/restoration_inputs.py',
        'src/photo_revival/training/manifest.py','src/photo_revival/training/precision.py']}
    protocol=dict(created_at=datetime.now().astimezone().isoformat(),method='SDXL Inpainting + LoRA',
        training_config=config,training_config_sha256=sha(OUT/'training_config.json'),
        training_manifest_sha256=sha(DATA/'manifest.csv'),input_inventory_sha256=sha(OUT/'training_input_hashes.json'),
        training_sources=571,training_pairs=1713,validation_sources=66,validation_pairs=198,
        initialization='Fresh rank8 from restored base, not the 6-step smoke adapter',
        fixed_endpoint='Final429 updates; no validation-based checkpoint selection',
        labels='Existing assistant_visual paired data; no new degradation, no human-gold claim',
        training_loss='Existing mask-normalized diffusion MSE plus0.05 latent context ring; no new face or A losses',
        detector=dict(config=str(detector),config_sha256=sha(detector),checkpoint=str(detector_checkpoint),
                      checkpoint_sha256=sha(detector_checkpoint),threshold=.1,training=False),
        evaluation=dict(arms=['input','A','base','lora'],real_photos=60,held_photos=24,validation_pairs=198,
                        native_tile=512,halo=64,core=384,padding='reflect; same native geometry as A',
                        prompt=config['prompt'],strength=.4,planned_steps=10,actual_steps=4,guidance=7.5,
                        seed=42,precision='bf16 UNet; FP32 VAE encode/decode',mask_expansion=0,
                        writeback='Original binary auto support only; never classify outside-mask invariance as learned protection',
                        mild_enhancement=False,final_original_resolution=True,
                        baseline='Same pretrained model without LoRA under identical masks, seed and inference settings',
                        seed_policy='Same42 for each paired512 tile and arm',
                        focus_ids=['D070','D071','D021','D038','N134','N081','P039'],
                        metrics=['normal_in_auto_mask_MAE','hit_damage_MSE','all_damage_MSE','pure_normal_MAE'],
                        damage_definition='max RGB difference from provided reference >2/255; operational injected change, not universal true damage',
                        averaging='Within-source means, then equal weight per source'),
        evaluation_manifests={name:sha(OUT/name) for name in ['real_cases.json','held_cases.json','validation_cases.json']},
        real_training_overlap=[r['id'] for r in real if r['overlaps_training_source']],
        base_source=base_source,training_code_hashes=code,
        acceptance='Normal-structure protection slightly prioritized; allow moderate tradeoff but report scratch loss by type and visible failures. No automatic deployment.',
        limits=['Historical photos and held examples repeatedly viewed, not new blind tests.',
                'No matched full-epoch rank4 arm: this tests training benefit of rank8, not a causal rank8-over-rank4 claim.',
                'A is a different-method historical comparator only; no architecture substitution.',
                'Full original-resolution photos assembled from512 tiles; no display-only crop substituted for full outputs.'])
    write(OUT/'protocol.json',protocol)
    print(json.dumps(dict(training_pairs=1713,updates=429,real_photos=len(real),held=len(held),
                          real_training_overlap=protocol['real_training_overlap']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
