"""Freeze the native Telea-residual four-group experiment and prepare its base images."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'artifacts/evaluations/pixel_fusion_pilot_20261018'
OUT = ROOT / 'artifacts/evaluations/telea_residual_pilot_20261018'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def local(path):
    value = (ROOT / path).resolve()
    value.relative_to(ROOT.resolve())
    return value


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def freeze():
    old = read(PRIOR / 'protocol.json')
    if sha(PRIOR / 'protocol.json') != (PRIOR / 'protocol.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Parent data protocol changed')
    if read(PRIOR / 'validation/cache.json')['status'] != 'passed':
        raise ValueError('Parent SD cache must have passed independent verification')
    audit = read(PRIOR / 'cache_audit.json')
    if audit['status'] != 'passed' or audit['records'] != 528:
        raise ValueError('All 528 frozen SD features required')
    source_files = set()
    for row in old['samples']:
        for role in ('clean', 'degraded', 'mask'):
            path = local(row[role + '_path'])
            if path not in source_files:
                if sha(path) != row[role + '_sha256']:
                    raise ValueError('Changed data source')
                source_files.add(path)
    p = dict(schema_version=1, name=OUT.name, status='frozen_before_new_training',
             parent_protocol=rel(PRIOR / 'protocol.json'), parent_protocol_sha256=sha(PRIOR / 'protocol.json'),
             samples=copy.deepcopy(old['samples']), preflight_sample_ids=old['fit_sample_ids'],
             preselected_visual_review=copy.deepcopy(old['preselected_visual_review']))
    p['reuse'] = dict(sd_cache_root=rel(PRIOR / 'cache'), sd_cache_records=528,
                     frozen_files={rel(PRIOR / name): sha(PRIOR / name) for name in
                                   ('protocol.json', 'cache_config.json', 'cache_audit.json',
                                    'normalization.json', 'validation/cache.json')},
                     normalization='exact previous formal normalization using only192train pairs x base/LoRA; no dev statistics',
                     new_diffusion_calls=0)
    p['telea'] = dict(radius=3, native_size=[512, 512], masks='original unchanged binary support',
                     algorithm='OpenCV INPAINT_TELEA on RGB uint8; original image resolution',
                     entries=228, clean_target_used_for_inpainting=False,
                     cache_root=rel(OUT / 'telea'), record_layout='{id}/record.json',
                     audit_file=rel(OUT / 'telea_audit.json'),
                     zero_residual_reference='exact native Telea, outside pixels equal degraded input')
    p['head'] = dict(architecture='tiny_unet', widths=[24, 48, 96], input_channels=14,
                     input_order=['degradedRGB3_minus1_plus1', 'TeleaRGB3_minus1_plus1', 'support1', 'SDfeatures7'],
                     activation='SiLU', normalization='none', dropout=0.0, output_channels=3,
                     max_residual_uint8=64, output_activation='tanh', last_layer_initialization='all weights and biases zero',
                     prediction='clamp(Telea_RGB_0_1 + (64/255)*tanh(raw_output),0,1)',
                     training_image_size=[512, 512], evaluation_image_size=[512, 512], random_crops=False,
                     arms={'A': 'Telea residual head with seven normalized SD slots zero',
                           'B': 'same residual head with frozen base SD rawRGB+latent7',
                           'C': 'same residual head with frozen existing SDXL+LoRA rawRGB+latent7'},
                     all_arms_same_initial_tensors=True, all_arms_same_architecture=True,
                     writeback='prediction inside original mask; exact degraded RGB outside',
                     trainable_weights='only new residual head; existing SDXL and LoRA remain frozen',
                     no_learned_multiplicative_gate=True)
    p['training'] = copy.deepcopy(old['training'])
    p['training']['initialization'] = 'same saved seed42 initialization including zero last layer; no previous head/preflight weights reused'
    p['training']['loss_formula'] = 'mean over4 images of sum((clamp(Telea+delta,0,1)-clean)^2*mask)/(3*sum(mask))'
    p['training']['target_interpretation'] = 'learn correction to native Telea; only original-mask RGB MSE, no extra penalties'
    p['preflight'] = dict(device='cpu', zero_initial_output='must reproduce Telea uint8 exactly on8 preselected train pairs',
                          composition='must preserve every outside-mask pixel',
                          gradient='nonzero output-layer gradient initially; SD-input gradient allowed zero initially due zero last layer, must become nonzero after isolated actual optimizer updates',
                          isolated_learning_rate=2e-4, test_weights_discarded=True,
                          training_examples_only=True, does_not_establish_quality=True)
    p['evaluation'] = copy.deepcopy(old['evaluation'])
    p['evaluation'].update(references=['telea'], expected_reference_outputs=36,
                           expected_total_records=324, expected_output_images=612,
                           primary_output='native512 original-support residual writeback',
                           C_zero_sd='same C weights with final seven normalized SD inputs zero; diagnostic only')
    p['decision_gates'] = dict(
        purpose='predeclared developmental screening only; no guarantee or blind-test claim',
        candidate='C',
        comparisons={
            'telea': dict(minimum_masked_mse_reduction=0.05, minimum_source_wins=8, total_sources=12),
            'A': dict(minimum_masked_mse_reduction=0.05, minimum_source_wins=8, total_sources=12),
            'B': dict(minimum_masked_mse_reduction=0.0, strictly_lower=True, minimum_source_wins=8, total_sources=12)},
        full_mse_comparators=['telea', 'A', 'B'], full_mse_rule='no_worse',
        outside_change_mae=0.0, required_integrity=['zero_initialization_preflight', 'complete_matched_training', 'complete_evaluation'],
        bootstrap=dict(unit='photo source', replicates=10000, seed=20261018, confidence=0.95, use='reported, not used to tune'),
        C_zero_sd='diagnostic only; no improvement threshold',
        if_failed='no automatic budget extension, hyperparameter tuning, or production baseline replacement')
    p['limitations'] = [
        'Same observed development subset as previous pilot:12sources/36pairs, not a new blind test.',
        'One training seed per head; two SD inference seeds are not independent training replicates.',
        'This is a Telea plus SDXL/LoRA hybrid; gains must beat the same residual head without SD.',
        'Existing SDXL and LoRA are frozen; this experiment does not train new LoRA weights.',
        'Bounded residual and zero initialization guarantee the starting reference only, not post-training quality.',
        'Known synthetic damage support is supplied to every method; no automatic-mask or real-photo generalization claim.',
        'Healthy-region identity is enforced by final composition; it is not learned preservation.',
        'All existing data, models, prior scripts and reports remain unchanged.'
    ]
    destination = OUT / 'protocol.json'
    if destination.exists() and read(destination) != p:
        raise ValueError('Refusing to replace a different frozen protocol')
    if not destination.exists():
        write(destination, p)
    (OUT / 'protocol.sha256').write_text(sha(destination) + '\n', encoding='ascii')
    print(json.dumps(dict(protocol_sha256=sha(destination), train_pairs=192, dev_pairs=36,
                          existing_source_files_checked=len(source_files))), flush=True)


def protocol():
    p = read(OUT / 'protocol.json')
    if sha(OUT / 'protocol.json') != (OUT / 'protocol.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Frozen protocol changed')
    for path, digest in p['reuse']['frozen_files'].items():
        if sha(local(path)) != digest:
            raise ValueError('Reused frozen feature metadata changed')
    return p


def telea():
    import cv2
    import numpy as np
    from PIL import Image
    p = protocol()
    config = dict(protocol_sha256=sha(OUT / 'protocol.json'), radius=3, algorithm='INPAINT_TELEA',
                  script_sha256=sha(Path(__file__)), cv2_version=cv2.__version__,
                  pillow_version=importlib.metadata.version('Pillow'), numpy_version=np.__version__)
    frozen = dict(config=config, signature=signature(config))
    config_path = OUT / 'telea_config.json'
    if config_path.exists() and read(config_path) != frozen:
        raise ValueError('Telea generation configuration changed')
    write(config_path, frozen)
    prior_records = {(r['id'], r['method'], r['seed']): r for r in read(PRIOR / 'evaluation_records.json')}
    manifest, matched = {}, 0
    for row in p['samples']:
        for role in ('degraded', 'mask', 'clean'):
            if sha(local(row[role + '_path'])) != row[role + '_sha256']:
                raise ValueError('Data changed before Telea cache')
        with Image.open(local(row['degraded_path'])) as im:
            degraded = np.array(im.convert('RGB'))
        with Image.open(local(row['mask_path'])) as im:
            support = np.array(im.convert('L'))
        if degraded.shape != (512, 512, 3) or support.shape != (512, 512) or not np.isin(support, [0, 255]).all() or not support.any():
            raise ValueError('Invalid native input geometry or support')
        result = cv2.inpaint(degraded, support, 3, cv2.INPAINT_TELEA)
        if not np.array_equal(result[support == 0], degraded[support == 0]):
            raise ValueError('Telea changed unmasked input')
        directory = OUT / 'telea' / row['id']
        directory.mkdir(parents=True, exist_ok=True)
        path, record_path = directory / 'writeback.png', directory / 'record.json'
        if record_path.exists():
            saved = read(record_path)
            if saved['config_signature'] != frozen['signature'] or sha(path) != saved['outputs']['writeback']['sha256']:
                raise ValueError('Existing Telea record changed')
            with Image.open(path) as im:
                if not np.array_equal(np.array(im.convert('RGB')), result):
                    raise ValueError('Cached Telea does not reproduce')
        else:
            Image.fromarray(result).save(path)
            record = dict(id=row['id'], source_id=row['source_id'], group=row['group'], level=row['level'],
                          config_signature=frozen['signature'], radius=3, native_size=[512, 512],
                          data_hashes={role: row[role + '_sha256'] for role in ('clean', 'degraded', 'mask')},
                          outputs={'writeback': dict(path=rel(path), sha256=sha(path), size=[512, 512])},
                          outside_change_pixels=0, clean_target_used_for_inpainting=False)
            write(record_path, record)
        if row['group'] == 'dev':
            reference = prior_records[(row['id'], 'telea', None)]['outputs']['writeback']
            old_path = local(reference['path'])
            if sha(old_path) != reference['sha256']:
                raise ValueError('Old reference changed')
            with Image.open(old_path) as im:
                if not np.array_equal(np.array(im.convert('RGB')), result):
                    raise ValueError('Telea differs from previously verified reference')
            matched += 1
        manifest[rel(record_path)] = sha(record_path)
    audit = dict(status='passed', protocol_sha256=sha(OUT / 'protocol.json'),
                 telea_config_sha256=sha(config_path), records=len(manifest),
                 train_records=192, dev_records=36, prior_dev_pixel_matches=matched,
                 clean_targets_never_used_for_inpainting=True, outside_original_support_unchanged=True,
                 record_sha256=manifest)
    write(OUT / 'telea_audit.json', audit)
    print(json.dumps({k: v for k, v in audit.items() if k != 'record_sha256'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze', action='store_true')
    group.add_argument('--telea', action='store_true')
    args = parser.parse_args()
    freeze() if args.freeze else telea()
