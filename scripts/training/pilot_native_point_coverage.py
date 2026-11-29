"""Matched native point/mixed source-coverage pilot; preserve the frozen line expert."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.data import build_native_point_mixed_v2 as data

read, write, sha, rel, digest, image = data.read, data.write, data.sha, data.rel, data.digest, data.image
OUT = ROOT / 'artifacts/evaluations/native_point_coverage_pilot_20261027'
CONFIG = ROOT / 'artifacts/evaluations/segformer_original_pixel_crops_20261024/original512_research_detector.json'
NATIVE = ROOT / 'artifacts/evaluations/segformer_original_pixel_crops_20261024/protocol.json'
SEED = 2026102704
STEPS = 1280
THRESHOLD = .39


def configure():
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()


def load_model(path, training=False):
    import torch
    from photo_revival import detector_zoo_models as models
    model = models.build('segformer_b0', pretrained=False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'], strict=True)
    model = model.cuda().float()
    return models.training_mode(model) if training else model.eval().requires_grad_(False)


def frozen():
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text().strip()
    for path, expected in p['references'].items():
        assert sha(ROOT / path) == expected, path
    assert shutil.disk_usage(ROOT).free > p['resources']['minimum_free_bytes']
    assert sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()) < p['resources']['max_new_bytes']
    return p


def freeze():
    import numpy as np
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists()
    dp = data.frozen()
    completed = read(data.OUT / 'completion.json')
    assert completed['status'] == 'completed_verified_dataset_only'
    for path, h in completed['artifact_hashes'].items():
        assert sha(ROOT / path) == h, path
    config = read(CONFIG)
    assert sha(config['checkpoint']) == config['checkpoint_sha256']
    old = read(ROOT / 'artifacts/datasets/mixed_damage_diagnostic_20261027/protocol.json')
    small_ids = [r['source_id'] for r in old['sources'] if r['role'] == 'train']
    training = {c['source_id']: c for c in dp['crops'] if c['role'] == 'train'}
    assert len(training) == 570 and len(small_ids) == 8 and set(small_ids) <= set(training)
    pools = {'control': small_ids, 'expanded': sorted(training)}
    rng = np.random.default_rng(SEED)
    # Exact same type/order/shape/strength/placement seeds in both arms.
    templates = []
    for cycle in range(STEPS // 4):
        family = data.TRAIN_FAMILIES[cycle % 2]
        density = ('sparse', 'dense')[(cycle // 2) % 2]
        layout = ('separated', 'crossing')[(cycle // 4) % 2]
        mixed = ('line_then_spot', 'spot_then_line')[(cycle // 8) % 2]
        for condition in rng.permutation(['control', 'line_only', 'spot_only', mixed]):
            n = len(templates)
            templates.append({'step': n + 1, 'condition': str(condition), 'family': family, 'density': density,
                'layout': layout, 'line_seed': data.seed(f'coverage-pilot:{n}:line'),
                'shape_seed': data.seed(f'coverage-pilot:{n}:shape'), 'placement_seed': data.seed(f'coverage-pilot:{n}:place')})
    jobs = {}
    for arm, ids in pools.items():
        # Balance source exposure separately in point-bearing and nonpoint slots.
        sequences = {}
        for has_point in (True, False):
            rr = np.random.default_rng(SEED + (11 if has_point else 37))
            seq = []
            while len(seq) < STEPS // 2:
                seq.extend(str(s) for s in rr.permutation(ids))
            sequences[has_point] = iter(seq)
        jobs[arm] = []
        for item in templates:
            has_point = item['condition'] not in ('control', 'line_only')
            sid = next(sequences[has_point])
            c = training[sid]
            jobs[arm].append({**item, 'id': f'{arm}_{item["step"]:04d}', 'crop_id': c['id'], 'source_id': sid, 'role': 'train'})
        assert {g['source_id'] for g in jobs[arm] if g['condition'] not in ('control', 'line_only')} == set(ids)
    groups = [g for g in read(data.OUT / 'groups.json') if g['role'] == 'development']
    regression = read(NATIVE)['evaluation']['development']
    refs = dict(dp['references'])
    for path in [Path(__file__), data.OUT / 'completion.json', data.OUT / 'verification.json', data.OUT / 'groups.json',
                 data.OUT / 'train_manifest.json', ROOT / 'artifacts/datasets/mixed_damage_diagnostic_20261027/protocol.json',
                 CONFIG, Path(config['checkpoint']), NATIVE,
                 ROOT / 'src/photo_revival/detector_zoo_models.py', ROOT / 'src/photo_revival/line_method_models.py',
                 ROOT / 'scripts/evaluation/evaluate_mixed_damage.py',
                 ROOT / 'scripts/training/compare_segformer_scratch_lines.py',
                 ROOT / 'models/weights/segformer_mit_b0_imagenet/config.json']:
        refs[rel(path)] = sha(path)
    for row in regression:
        refs[rel(row['clean_path'])] = row['clean_sha256']
        for value in row['files'].values():
            refs[rel(value['path'])] = value['sha256']
    resources = {'estimated_new_bytes': 65000000, 'max_new_bytes': 120000000, 'minimum_free_bytes': 5000000000,
        'cache_retention': 'Two endpoint checkpoints only; binary masks/scalars/<=8previews. Teacher responses in RAM only; no optimizer, float-score disk cache, full RGB copies or downloads.'}
    roles = read(data.OUT / 'plan.json')['sources']
    roles['train'] = sorted(training)
    runs = [{'id': arm, 'arm': arm, 'seed': SEED, 'updates': STEPS} for arm in pools]
    plan = {'schema': 'scratch-experiment-plan-v1', 'stage': 'pilot',
        'question': 'At identical1280updates, common synthetic seeds and identical supervision, does570source training improve over8source training without unacceptable detection/repair cost?',
        'decision_if_supported': 'Retain supported research weights and the measured source-coverage benefit; no automatic default replacement or more seeds.',
        'decision_if_rejected': 'Close this bounded source-coverage pilot and distinguish fitting/appearance/false-edit failure; do not extend steps or tune thresholds after seeing results.',
        'hypothesis_evidence': [rel(data.OUT / 'decision.json'), 'artifacts/evaluations/mixed_damage_fixed_experts_20261027/interpretation.json'],
        'necessity': 'Smallfit4source and mixed8source backgrounds underrepresent available scenes. Native v2 data are verified; a matched source ablation is needed before adding training duration or architectures.',
        'pipeline': 'detect_then_repair', 'new_real_annotations': False, 'historical54_role': 'regression_only',
        'teacher_is_ground_truth': False, 'source_lineage_check': 'Frozen v2 native center crops;8old diagnostic training sources subset of570. Common damage seeds across arms; twelve historical development sources only for evaluation.',
        'label_semantics': 'Known any-visible synthetic positives use BCE; all unknown unmodified backgrounds use soft initial-model response anchoring, not hard zero labels. Existing uncertainty, invisible supports excluded.',
        'sources': roles, 'sources_verified_against_manifest': True, 'resources': resources,
        'overwrite_historical_outputs': False, 'runs': runs, 'run_count': 2, 'total_updates': 2 * STEPS,
        'comparison': 'same_budget_control', 'threshold_selection_split': 'selection',
        'threshold_selection_rule': 'Inherit.39, no threshold search. Same threshold for all candidate and frozen masks.',
        'fixed_endpoint': 'Exactly1280updates per arm, one seed; endpoint only, no checkpoint choice.',
        'prior_diagnostic': rel(data.OUT / 'verification.json'),
        'primary': {'metric': 'expanded_union_minus_control_union_source_macro_spot_recall_on_matched_mixed',
            'unit': 'fraction', 'direction': 'increase', 'control_value': 0., 'minimum_effect': .05,
            'effect_rationale': 'Zero is the no-benefit difference reference, not an estimated recall. Require>=5pp gain and>=8/12improving sources; a larger set must justify its use.'},
        'guardrails': {'injection_precision': {'max_regression': .005, 'rationale': 'Combined precision>=.90 and no>0.5pp decline versus same-budget control.'},
            'uninjected_change_mse': {'max_regression': .01, 'rationale': '<=1% plus1e-4absolute slack versus both control and frozen line model.'},
            'whole_repair_mse': {'max_regression': .01, 'rationale': '<=1% increase versus control and frozen line, plus>=5%point-region repair gain versus control.'}},
        'stop_conditions': ['Stop on changed hashes, nonfinite loss, skipped updates or source-role violations.',
            'Exactly1280steps per arm; no architecture downloads, threshold sweeps, extra seeds or automatic54run.',
            'Stop at120MBnew outputs or5GBfree; no on-disk probabilities or full RGB cache.'],
        'output_directory': rel(OUT), 'new_mechanistic_evidence': 'Verified broad native source pool for the point/mixed task; stopped weak-longline direction stays stopped.'}
    errors = check(plan)
    assert not errors, errors
    protocol = {'schema': 'native-point-coverage-pilot-v1', 'init': config, 'jobs': jobs, 'runs': runs,
        'source_pools': pools, 'evaluation_groups': groups, 'line_regression': regression,
        'training': {'steps_each': STEPS, 'seed': SEED, 'batch': 1, 'augmentation': 'No resize/flip/rotation; common newly frozen generation seeds in both arms using unchangedv2renderer.',
            'loss': 'mean softplus(-logit) on known any_visible positives + mean BCE(logit, frozen_initial_model(clean_reference)) on normal_proxy. Each present term weight1; no Dice or hard-normal target.',
            'confidence': 'Initial probabilities are a regularizer to retain reference responses, not semantic ground truth; may retain original model mistakes. Native uncertainty and invisible/ambiguous support have no negative supervision.',
            'optimizer': 'AdamW reset,encoder3e-5/head3e-4,weight_decay1e-4,cosine1.0to0.1',
            'precision': 'AMPfloat16 forward,FP32loss,GradScaler256,clip1,frozenBN,no skipped steps'},
        'scope': 'Source-coverage ablation within a common new recipe. Control is8sources withv2generation/soft supervision, NOT a rerun of old4source texture-smallfit or evidence about the loss independently.',
        'architecture': 'Unchanged binary SegFormer-B0,3,449,569parameters; frozen original line expert plus either candidate can be OR-combined. No semantic head or oracle routing.',
        'threshold': THRESHOLD, 'repair': {'method': 'Telea', 'radius': 3},
        'evaluation': 'All720nativev2development conditions plus156old native line/control cases. Source-macro summaries, matched vs heldout family, sparse/dense and crossed/separated. Three model masks, five arms: line/control/expanded/control_union/expanded_union.',
        'gates': {'primary_point_gain': .05, 'improving_sources': 8, 'heldout_point_recall_max_drop': .01,
            'precision_min': .90, 'precision_max_drop': .005, 'control_fpr_max': .002,
            'point_mse_reduction': .05, 'full_mse_max_increase': .01, 'outside_mse_max_increase': .01,
            'outside_absolute_slack': .0001, 'old_line_precision_max_drop': .005, 'old_line_recall_max_drop': .01},
        'resources': resources, 'references': refs, 'source_roles': roles,
        'limitations': ['One paired seed and fixed update budget; failure may reflect insufficient training, not impossibility.',
            '12historical development sources are not new blind tests;54pixels not read.',
            'Synthetic labels are exact under the visibility rule; backgrounds and real transfer remain uncertain.',
            'Expanded sources have fewer repeats per source at fixed budget; this is intentional. No category reweighting in either arm.']}
    write(OUT / 'plan.json', plan)
    write(OUT / 'protocol.json', protocol)
    (OUT / 'protocol.sha256').write_text(sha(OUT / 'protocol.json') + '\n')
    write(OUT / 'iteration_before.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    write(OUT / 'policy_before.json', read(ROOT / 'docs/experiment_retrospective_20261025.json'))
    write(OUT / 'preflight.json', {'status': 'passed', 'errors': errors, 'total_updates': 2 * STEPS,
        'point_exposed_sources': {arm: len(ids) for arm, ids in pools.items()}, 'pair_seed_identity': True})
    print('Frozen8vs570sources,1280updates each, common damage seeds, no hard-normal labels.', flush=True)


def arrays(job):
    import numpy as np
    clean, native = data.background(job['crop_id'])
    if job['condition'] == 'control':
        return clean, clean, np.zeros((512, 512), bool), ~native
    rgb, packed, _, _, _ = data.render_group(job)
    x = rgb[job['condition']]
    masks = data.old.unpack(packed[job['condition']])
    y, anchor = masks['any_visible'], masks['normal_proxy']
    assert not np.any(y & anchor)
    assert np.array_equal(x[anchor], clean[anchor])
    assert np.all(np.max(np.abs(x.astype('int16') - clean.astype('int16')), axis=2)[y] >= 3)
    return x, clean, y, anchor


def loss_value(logits, positive, anchor, reference):
    import torch.nn.functional as F
    z = logits.float()
    pos = (F.softplus(-z) * positive).sum() / positive.sum().clamp_min(1)
    retain = (F.binary_cross_entropy_with_logits(z, reference, reduction='none') * anchor).sum() / anchor.sum().clamp_min(1)
    return pos + retain, pos, retain


def train(arm):
    import numpy as np
    import torch
    from photo_revival import detector_zoo_models as models
    from scripts.training.compare_segformer_scratch_lines import frozen_digest
    p = frozen()
    configure()
    folder = OUT / arm
    assert not folder.exists()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = load_model(p['init']['checkpoint'], True)
    teacher = load_model(p['init']['checkpoint'])
    bn = frozen_digest(model)
    encoder = next(v for n, v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad)
    encoder_before = encoder.detach().cpu().clone()
    optimizer = models.optimizer(model)
    scaler = torch.amp.GradScaler('cuda', init_scale=256.)
    references, reference_records = {}, []
    folder.mkdir()
    write(folder / 'started.json', {'protocol_sha256': sha(OUT / 'protocol.json'), 'updates': STEPS, 'arm': arm})
    logs = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for job in p['jobs'][arm]:
        x, clean, target, anchor = arrays(job)
        key = job['crop_id']
        if key not in references:
            with torch.inference_mode():
                response = teacher(models.tensor(clean, 'cuda')).sigmoid()[0, 0].cpu().numpy().astype('float32')
            assert np.isfinite(response).all()
            references[key] = response
            reference_records.append({'crop_id': key, 'response_sha256': digest(response), 'input_sha256': digest(clean)})
        tx = models.tensor(x, 'cuda')
        ty = torch.from_numpy(target.astype('float32'))[None, None].cuda()
        ta = torch.from_numpy(anchor.astype('float32'))[None, None].cuda()
        tr = torch.from_numpy(references[key])[None, None].cuda()
        factor = .1 + .9 * (1 + math.cos(math.pi * (job['step'] - 1) / (STEPS - 1))) / 2
        for group, lr in zip(optimizer.param_groups, (3e-5, 3e-4)):
            group['lr'] = factor * lr
        models.training_mode(model)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(tx)
        loss, pos, retain = loss_value(logits, ty, ta, tr)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        prev = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        assert scaler.get_scale() >= prev, 'Skipped optimizer update'
        logs.append({'step': job['step'], 'source_id': job['source_id'], 'condition': job['condition'],
            'input_sha256': digest(x), 'target_sha256': digest(target), 'anchor_sha256': digest(anchor),
            'positive_pixels': int(target.sum()), 'anchor_pixels': int(anchor.sum()),
            'loss': float(loss), 'positive_loss': float(pos), 'reference_loss': float(retain),
            'gradient_norm': float(norm), 'optimizer_update': True})
        if job['step'] % 160 == 0:
            print(json.dumps({'arm': arm, 'step': job['step'], 'loss': float(loss), 'seconds': round(time.perf_counter() - start, 1)}), flush=True)
    assert frozen_digest(model) == bn
    assert not torch.equal(encoder_before, encoder.detach().cpu())
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'arm': 'segformer_b0',
        'experiment_arm': arm, 'updates': STEPS, 'protocol_sha256': sha(OUT / 'protocol.json')}, folder / 'endpoint.pt')
    write(folder / 'training_log.json', logs)
    write(folder / 'reference_responses.json', reference_records)
    write(folder / 'complete.json', {'status': 'trained', 'updates': STEPS, 'skipped_updates': 0,
        'parameters': sum(v.numel() for v in model.parameters()), 'encoder_updated': True, 'frozen_BN_unchanged': True,
        'checkpoint_sha256': sha(folder / 'endpoint.pt'), 'teacher_forwards': len(references),
        'seconds': time.perf_counter() - start, 'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30,
        'disk_probability_maps_saved': False})
    frozen()
    print(arm, 'complete', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['freeze', 'control', 'expanded'])
    arg = ap.parse_args()
    freeze() if arg.phase == 'freeze' else train(arg.phase)
