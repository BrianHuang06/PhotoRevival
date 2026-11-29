"""Freeze a BF16 reproduction of the retained September rank4 recipe."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/training')]
OUT = ROOT / 'artifacts/evaluations/sdxl_legacy_repro_20261110'
PREVIOUS = ROOT / 'artifacts/evaluations/sdxl_r8_full_20261109'
HIST = ROOT / 'artifacts/evaluations/reconstruction_lora_pilot_20261017'
OLD = ROOT / 'models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909'

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(p, value):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def main():
    from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig
    from train_lora import prepare_manifest_splits
    assert not (OUT / 'protocol.json').exists(), 'Never overwrite a frozen experiment'
    old = read(OLD / 'config.json')
    config = dict(old, base_model='D:/PhotoRevivalData/models/sdxl-inpainting-0.1',
                  output_dir='D:/PhotoRevivalData/experiments/sdxl_legacy_repro_20261110/rank4',
                  preprocessing_version='legacy_square_maxpool_v0', precision='bf16',
                  weight_variant='fp16', memory_profile=True)
    cfg = DiffusionLoRAConfig(**config)
    cfg.validate()
    train, val, splits = prepare_manifest_splits(cfg)
    old_split = read(OLD / 'split_sample_ids.json')
    assert len(train) == 1713
    assert {r.sample_id for r in splits['train']} == set(old_split['train'])
    inventory = read(PREVIOUS / 'training_input_hashes.json')
    for i, (path, digest) in enumerate(inventory.items()):
        assert sha(path) == digest, path
        if i % 1500 == 0:
            print('Verified training inputs', i, '/', len(inventory), flush=True)
    historical = read(HIST / 'protocol.json')['samples']
    dev = historical['dev'] if isinstance(historical, dict) else [r for r in historical if r['group'] == 'dev']
    assert len(dev) == 36 and len({r['source_id'] for r in dev}) == 12
    for row in dev:
        for role in ('clean', 'degraded', 'mask'):
            assert sha(ROOT / row[role + '_path']) == row[role + '_sha256']
    for name in ('real_cases.json', 'held_cases.json'):
        write(OUT / name, read(PREVIOUS / name))
    write(OUT / 'dev_cases.json', dev)
    write(OUT / 'training_config.json', config)
    p = read(PREVIOUS / 'protocol.json')
    d = p['detector']
    assert sha(d['config']) == d['config_sha256'] and sha(d['checkpoint']) == d['checkpoint_sha256']
    for name in ('real', 'held'):
        for row in read(OUT / f'{name}_cases.json'):
            for key in ('input', 'mask'):
                digest = row[key + '_sha256'] if name == 'real' else row['file_hashes'][key]
                assert sha(row[key]) == digest
    oldbase = read(HIST / 'inference_config.json')['config']['base_sha256']
    base_hashes = {}
    prefix = 'models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1/'
    for path, expected in oldbase.items():
        dest = Path(config['base_model']) / path.removeprefix(prefix)
        actual = sha(dest)
        # The restored official model may differ in metadata, never silently in weights.
        if path.endswith('.safetensors'):
            assert actual == expected, path
        base_hashes[str(dest)] = dict(actual=actual, historical=expected, matches=actual == expected)
    write(OUT / 'protocol.json', dict(
        training_config=config, training_config_sha256=sha(OUT / 'training_config.json'),
        historical_training_config=str(OLD / 'config.json'), historical_training_sha256=sha(OLD / 'config.json'),
        initialization='Fresh rank4; deleted historical adapter not recovered. Final429 only.',
        deviations=['BF16 autocast, FP32 masters/latents/loss instead of historical FP16; numerical reproduction is not exact.',
                    'Unmodified recovered BF16 trainer; original recipe and legacy square/maxpool restored.',
                    'Current fixed automatic detector masks for real/held; historical known masks for dev.'],
        training_pairs=len(train), detector=d, base_file_audit=base_hashes,
        input_inventory=str(PREVIOUS / 'training_input_hashes.json'), input_inventory_sha256=sha(PREVIOUS / 'training_input_hashes.json'),
        training_code_hashes=p['training_code_hashes'],
        manifests={name:sha(OUT / name) for name in ('real_cases.json','held_cases.json','dev_cases.json')},
        evaluation=dict(reference=str(HIST / 'inference_config.json'), target_size=256,
            geometry='Original TwoStageRestorationPipeline.run; whole-image aspect fit/pad, working composite, original writeback',
            strength=.4, planned_steps=10, actual_steps=4, guidance=7.5,
            prompt='restored old photo, repaired, clean, no scratches',
            precision='Historical FP16 inference with original Diffusers VAE upcast behavior',
            real_count=60, held_count=24, dev_count=36, real_held_seeds=[42], dev_seeds=[42,817],
            arms=['base','r8_old_inference','r4_reproduced'], mask_expansion=0,
            additional_reference='Existing r8 native512 output, A, damaged input; not matched training ablations'),
        limits=['Historical regression data, not blind test.', 'Training pairs assistant_visual, not human gold.',
                'Restoring several historical settings together cannot attribute the result solely to rank or precision.',
                'Unmasked invariance is enforced by compositing, not proof of learned protection.']
    ))
    print('Frozen legacy256/rank4/429-update BF16 reproduction', flush=True)

if __name__ == '__main__':
    main()
