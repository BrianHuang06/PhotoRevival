"""Fixed experts on traceable native512 mixed damage: no training or tuning."""
from pathlib import Path
from collections import defaultdict
import argparse
import json
import os
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.data import build_mixed_damage_diagnostic as data
from scripts.evaluation.damage_type_routing import combine

read, write, sha, rel, image, digest = data.read, data.write, data.sha, data.rel, data.image, data.digest
OUT = ROOT / 'artifacts/evaluations/mixed_damage_fixed_experts_20261027'
ARMS = ('line', 'spot', 'union', 'routed')
MIXED = ('line_then_spot', 'spot_then_line')
REGIONS = ('full', 'any', 'line', 'spot', 'overlap', 'line_exclusive', 'spot_exclusive', 'normal_proxy', 'outside_support')


def frozen():
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text().strip()
    for path, h in p['references'].items():
        assert sha(ROOT / path) == h, path
    assert shutil.disk_usage(ROOT).free > p['resources']['minimum_free_bytes']
    assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) < p['resources']['max_new_bytes']
    return p


def freeze():
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists()
    dp = data.frozen()
    dc = read(data.OUT / 'completion.json')
    assert dc['status'] == 'completed_verified_dataset_only'
    for path, h in dc['artifact_hashes'].items():
        assert sha(ROOT / path) == h, path
    records = read(data.OUT / 'manifest.json')
    configs = {
        'line': ROOT / 'artifacts/evaluations/segformer_original_pixel_crops_20261024/original512_research_detector.json',
        'spot': ROOT / 'artifacts/evaluations/spot_detection_smallfit_20261027/spot_research_detector.json',
    }
    experts = {arm: read(path) for arm, path in configs.items()}
    selection_path = ROOT / 'artifacts/evaluations/damage_type_routing_20261027/selection.json'
    rule = read(selection_path)['rule']
    refs = {**dp['references'], rel(selection_path): sha(selection_path)}
    for path in [Path(__file__), ROOT / 'scripts/evaluation/damage_type_routing.py',
                 ROOT / 'src/photo_revival/detector_zoo_models.py', ROOT / 'src/photo_revival/line_method_models.py',
                 ROOT / 'models/weights/segformer_mit_b0_imagenet/config.json',
                 data.OUT / 'completion.json', data.OUT / 'manifest.json', data.OUT / 'verification.json',
                 data.OUT / 'previews.json']:
        refs[rel(path)] = sha(path)
    for arm, cfg in experts.items():
        assert cfg['threshold'] == .39 and sha(cfg['checkpoint']) == cfg['checkpoint_sha256']
        refs[rel(configs[arm])] = sha(configs[arm])
        refs[rel(cfg['checkpoint'])] = cfg['checkpoint_sha256']
    for r in records:
        refs[r['pack']] = r['pack_sha256']
    resources = {'estimated_new_bytes': 25000000, 'max_new_bytes': 50000000, 'minimum_free_bytes': 5000000000,
        'cache_retention': '480 unique binary model masks, scalar metrics, <=8 native preview boards. No float scores, RGB input copies, new checkpoints or downloads.'}
    plan = {'schema': 'scratch-experiment-plan-v1', 'stage': 'diagnostic',
        'question': 'Do fixed line/point experts retain useful performance when both synthetic damage types coexist on identical native512 backgrounds?',
        'decision_if_supported': 'Retain bounded mixed-damage evidence for a separately planned followup; no automatic default replacement or training.',
        'decision_if_rejected': 'Identify point transfer, context interference or false-edit failure; do not sweep geometry or thresholds on repeated development data.',
        'hypothesis_evidence': [rel(data.OUT / 'decision.json'), 'artifacts/evaluations/damage_type_routing_20261027/interpretation.json'],
        'necessity': 'Prior point texture inputs differ in crop/renderer and lack simultaneous semantic line/point truth. New inference is needed on the verified paired dataset; old binary scores cannot be transplanted.',
        'pipeline': 'detect_then_repair', 'new_real_annotations': False, 'historical54_role': 'regression_only',
        'teacher_is_ground_truth': False, 'source_lineage_check': 'Use immutable verified native512 manifest; 8training-pool versus12historical-development sources. No54 or sealed test inputs.',
        'label_semantics': 'Visible injected damage only; nonexclusive class contributions; hidden/cancelled and native unknown ignored. Background is not human-certified clean.',
        'sources': read(data.OUT / 'plan.json')['sources'], 'sources_verified_against_manifest': True,
        'resources': resources, 'overwrite_historical_outputs': False, 'runs': [], 'run_count': 0, 'total_updates': 0,
        'cache_inputs': [rel(data.OUT / 'manifest.json'), *[rel(c['checkpoint']) for c in experts.values()]],
        'stop_conditions': ['Exactly400conditions /240unique inputs, two frozen experts and four arms; no tuning or training.',
            '480 primary plus20 verification forwards maximum; no54/real-photo evaluation or additional data generation.',
            'Stop on hashes, nonfinite scores, invalid masks, altered unselected pixels,50MB output or5GB reserve.'],
        'output_directory': rel(OUT)}
    errors = check(plan)
    assert not errors, errors
    ids = []
    for role in ('train', 'development'):
        first = next(r for r in records if r['role'] == role)['group_id']
        ids += [first + '__' + k for k in data.KINDS]
    previews = [r['group_id'] + '__' + MIXED[i % 2] for i, r in enumerate(read(data.OUT / 'previews.json'))]
    protocol = {'schema': 'mixed-damage-fixed-experts-v1', 'experts': experts, 'arms': list(ARMS),
        'rule': rule, 'rule_selection': 'Inherited a256_r3 from prior training-only selection; no new search.',
        'threshold': .39, 'repair': {'method': 'cv2.INPAINT_TELEA', 'radius': 3, 'writeback': 'predicted-mask only'},
        'source_roles': plan['sources'], 'manifest': rel(data.OUT / 'manifest.json'),
        'inference': 'eval float32 CUDA; no augmentation; model receives RGB only; cache keyed by exact input-pixel hash. Labels loaded only after all predictions saved.',
        'metrics': {'binary': 'tp/fp/fn/tn on ~ignore_any using any_visible; other legitimate class is not a false positive.',
            'class': 'Recall of final binary mask on line_visible/spot_visible and overlap/exclusive subsets; NOT semantic classification precision.',
            'normal_proxy': 'Selection rate outside all injected support and existing native uncertainty, not true real-photo FPR.',
            'repair': 'Integer RGB SSE/(3*pixels) versus pre-injection background per region; full image includes all pixels.',
            'aggregation': 'Within each source, pool counts and SSE/pixels for each slice, then equal-weight average source rates. Undefined ratios null. No overall train+development average.',
            'paired': 'For each group/order/class compare single-class and mixed recall on common-visible pixels AND on common-visible pixels outside other-class support (exact RGB unchanged); report per-source pooled rates then macro delta.',
            'duplicates': '400logical conditions/240unique inputs/20background photos. Controls and line-only repeat by design; source is the unit, no significance claims.'},
        'slices': [*data.KINDS, 'mixed', 'mixed_sparse_separated', 'mixed_sparse_crossing', 'mixed_dense_separated', 'mixed_dense_crossing'],
        'gates': {'scope': 'development mixed; diagnostic only, not promotion', 'point_recall_gain_vs_line_min': .10,
            'line_recall_loss_vs_line_max': .01, 'binary_precision_min': .90, 'normal_proxy_fpr_max': .002,
            'visible_mse_reduction_vs_line_min': .05, 'full_mse_increase_vs_line_max': .01,
            'outside_support_mse_increase_vs_line_max': .01, 'outside_support_absolute_slack': .0001},
        'verification_input_ids': ids, 'preview_input_ids': previews,
        'limitations': [*dp['limitations'], 'Point specialist learned a different geometric texture subset; new procedural points and native crops change the task distribution.',
            'Training-role rows are historical training-pool backgrounds; these new synthetic variants have not been trained. They are not a new fitting test.',
            'Both experts output binary damage, not class probabilities. No oracle routing or per-image weight selection.',
            'Fixed.39 threshold is inherited, not asserted optimal for new points. Failure cannot prove model capacity limits.'],
        'resources': resources, 'references': refs}
    write(OUT / 'plan.json', plan)
    write(OUT / 'protocol.json', protocol)
    (OUT / 'protocol.sha256').write_text(sha(OUT / 'protocol.json') + '\n')
    write(OUT / 'preflight.json', {'status': 'passed', 'errors': errors, 'unique_inputs': len({r['input_pixel_sha256'] for r in records})})
    write(OUT / 'iteration_before.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    write(OUT / 'policy_before.json', read(ROOT / 'docs/experiment_retrospective_20261025.json'))
    print('Frozen:400conditions,240inputs,4arms,threshold.39,zero training.', flush=True)


def configure():
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()


def load_model(cfg):
    import torch
    from photo_revival import detector_zoo_models as models
    assert sha(cfg['checkpoint']) == cfg['checkpoint_sha256']
    model = models.build('segformer_b0', pretrained=False)
    model.load_state_dict(torch.load(cfg['checkpoint'], map_location='cpu', weights_only=True)['state_dict'], strict=True)
    return model.cuda().float().eval().requires_grad_(False)


def infer():
    import numpy as np
    import torch
    from PIL import Image
    from photo_revival import detector_zoo_models as models
    p = frozen()
    configure()
    assert not (OUT / 'inference_started.json').exists()
    rows = read(ROOT / p['manifest'])
    unique = {r['input_pixel_sha256']: r for r in rows}
    assert len(unique) == 240
    write(OUT / 'inference_started.json', {'protocol_sha256': sha(OUT / 'protocol.json'), 'unique_inputs': 240})
    assets = []
    start = time.perf_counter()
    for arm, cfg in p['experts'].items():
        model = load_model(cfg)
        assert sum(v.numel() for v in model.parameters()) == 3449569
        for i, (key, r) in enumerate(unique.items(), 1):
            x = data.load_case(r, with_labels=False)
            with torch.inference_mode():
                score = model(models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy()
            assert score.shape == (512, 512) and np.isfinite(score).all()
            mask = (score >= p['threshold']).astype('uint8') * 255
            path = OUT / 'masks' / arm / (key + '.png')
            path.parent.mkdir(parents=True, exist_ok=True)
            assert not path.exists()
            Image.fromarray(mask).save(path)
            assets.append({'arm': arm, 'input_pixel_sha256': key, 'mask_path': rel(path), 'mask_sha256': sha(path),
                'mask_pixel_sha256': digest(mask), 'selected_pixels': int((mask > 0).sum())})
            if i % 60 == 0:
                print(arm, i, '/240', flush=True)
        del model
        torch.cuda.empty_cache()
    write(OUT / 'predictions.json', assets)
    frozen()
    write(OUT / 'inference_complete.json', {'status': 'complete', 'forward_calls': 480, 'training_updates': 0,
        'seconds': time.perf_counter() - start, 'predictions_sha256': sha(OUT / 'predictions.json'),
        'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'score_maps_saved': False})


def mask_index():
    return {(a['arm'], a['input_pixel_sha256']): a for a in read(OUT / 'predictions.json')}


def masks_for(r, assets, rule):
    base = {}
    for arm in ('line', 'spot'):
        a = assets[arm, r['input_pixel_sha256']]
        assert sha(ROOT / a['mask_path']) == a['mask_sha256']
        base[arm] = image(ROOT / a['mask_path'], True)
    return {**base, 'union': combine(base['line'], base['spot']), 'routed': combine(base['line'], base['spot'], rule)}


def regions(m):
    import numpy as np
    return {'full': np.ones(m['any_visible'].shape, bool), 'any': m['any_visible'],
        'line': m['line_visible'], 'spot': m['spot_visible'], 'overlap': m['visible_overlap'],
        'line_exclusive': m['line_visible'] & ~m['spot_visible'], 'spot_exclusive': m['spot_visible'] & ~m['line_visible'],
        'normal_proxy': m['normal_proxy'], 'outside_support': ~(m['line_support'] | m['spot_support'])}


def measure(x, clean, labels, mask):
    import cv2
    import numpy as np
    pred = mask > 0
    restored = cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA)
    assert np.array_equal(restored[~pred], x[~pred])
    y, valid = labels['any_visible'], ~labels['ignore_any']
    counts = {k: int(v.sum()) for k, v in zip(('tp', 'fp', 'fn', 'tn'), (pred & y & valid, pred & ~y & valid, ~pred & y & valid, ~pred & ~y & valid))}
    error = np.square(restored.astype(np.int64) - clean)
    before = np.square(x.astype(np.int64) - clean)
    return {'counts': counts, 'regions': {name: {'pixels': int(region.sum()), 'selected': int((pred & region).sum()),
        'sse': int(error[region].sum()), 'input_sse': int(before[region].sum())} for name, region in regions(labels).items()},
        'mask_pixel_sha256': digest(mask), 'repair_pixel_sha256': digest(restored), 'outside_prediction_changed': 0}


def score():
    import numpy as np
    p = frozen()
    assert read(OUT / 'inference_complete.json')['predictions_sha256'] == sha(OUT / 'predictions.json')
    assert not (OUT / 'evaluation_records.json').exists()
    records = read(ROOT / p['manifest'])
    indexed = {r['id']: r for r in records}
    assets = mask_index()
    rows, pairs = [], []
    for i, r in enumerate(records, 1):
        x, clean, labels = data.load_case(r)
        masks = masks_for(r, assets, p['rule'])
        meta = {k: r[k] for k in ('id', 'group_id', 'source_id', 'role', 'density', 'layout', 'condition', 'input_pixel_sha256')}
        for arm, mask in masks.items():
            rows.append(dict(meta, arm=arm, **measure(x, clean, labels, mask)))
        if r['condition'] in MIXED:
            for cls, other in [('line', 'spot'), ('spot', 'line')]:
                single = indexed[r['group_id'] + '__' + cls + '_only']
                sx, _, sm = data.load_case(single)
                single_masks = masks_for(single, assets, p['rule'])
                common = labels[cls + '_visible'] & sm[cls + '_visible']
                unchanged = common & ~labels[other + '_support']
                assert np.array_equal(x[unchanged], sx[unchanged])
                for arm in ARMS:
                    for name, region in [('common_visible', common), ('unchanged_visible', unchanged)]:
                        before, after = single_masks[arm] > 0, masks[arm] > 0
                        pairs.append(dict(meta, arm=arm, damage_class=cls, region=name, pixels=int(region.sum()),
                            single_hits=int((before & region).sum()), mixed_hits=int((after & region).sum()),
                            lost_hits=int((before & ~after & region).sum()), gained_hits=int((~before & after & region).sum())))
        if i % 80 == 0:
            print('Scored', i, '/400', flush=True)
    assert len(rows) == 1600 and len(pairs) == 2560
    write(OUT / 'evaluation_records.json', rows)
    write(OUT / 'paired_records.json', pairs)
    analyze()
    frozen()


def ratio(a, b):
    return a / b if b else None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(rows):
    sources = {}
    for sid in sorted({r['source_id'] for r in rows}):
        rr = [r for r in rows if r['source_id'] == sid]
        c = {k: sum(r['counts'][k] for r in rr) for k in ('tp', 'fp', 'fn', 'tn')}
        values = {'precision': ratio(c['tp'], c['tp'] + c['fp']), 'recall': ratio(c['tp'], c['tp'] + c['fn'])}
        for region in REGIONS:
            sums = {k: sum(r['regions'][region][k] for r in rr) for k in ('pixels', 'selected', 'sse', 'input_sse')}
            values[region + '_selection'] = ratio(sums['selected'], sums['pixels'])
            values[region + '_mse'] = ratio(sums['sse'], 3 * sums['pixels'])
            values[region + '_input_mse'] = ratio(sums['input_sse'], 3 * sums['pixels'])
        sources[sid] = values
    return {'logical_rows': len(rows), 'sources': len(sources), 'per_source': sources,
        'macro': {key: mean(v[key] for v in sources.values()) for key in next(iter(sources.values()))}}


def belongs(row, subset):
    if subset in data.KINDS:
        return row['condition'] == subset
    if row['condition'] not in MIXED:
        return False
    if subset == 'mixed':
        return True
    return subset == 'mixed_' + row['density'] + '_' + row['layout']


def analyze():
    p = frozen()
    rows, pairs = read(OUT / 'evaluation_records.json'), read(OUT / 'paired_records.json')
    summary = {}
    paired_summary = {}
    for role in ('train', 'development'):
        summary[role] = {}
        paired_summary[role] = {}
        for arm in ARMS:
            summary[role][arm] = {subset: summarize([r for r in rows if r['role'] == role and r['arm'] == arm and belongs(r, subset)]) for subset in p['slices']}
            paired_summary[role][arm] = {}
            for cls in ('line', 'spot'):
                for region in ('common_visible', 'unchanged_visible'):
                    for layout in ('all', 'separated', 'crossing'):
                        rr = [r for r in pairs if r['role'] == role and r['arm'] == arm and r['damage_class'] == cls and r['region'] == region and (layout == 'all' or r['layout'] == layout)]
                        src = {}
                        for sid in sorted({r['source_id'] for r in rr}):
                            sr = [r for r in rr if r['source_id'] == sid]
                            den = sum(r['pixels'] for r in sr)
                            src[sid] = {k: ratio(sum(r[k] for r in sr), den) for k in ('single_hits', 'mixed_hits', 'lost_hits', 'gained_hits')}
                            src[sid]['delta'] = src[sid]['mixed_hits'] - src[sid]['single_hits']
                        paired_summary[role][arm][cls + '_' + region + '_' + layout] = {'per_source': src,
                            'macro': {k: mean(v[k] for v in src.values()) for k in next(iter(src.values()))}}
    write(OUT / 'analysis.json', summary)
    write(OUT / 'paired_analysis.json', paired_summary)
    base = summary['development']['line']['mixed']['macro']
    g = p['gates']
    decisions = {}
    for arm in ('union', 'routed'):
        candidate = summary['development'][arm]['mixed']['macro']
        checks = {
            'point_recall_gain': candidate['spot_selection'] - base['spot_selection'] >= g['point_recall_gain_vs_line_min'],
            'line_recall_preserved': base['line_selection'] - candidate['line_selection'] <= g['line_recall_loss_vs_line_max'],
            'binary_precision': candidate['precision'] >= g['binary_precision_min'],
            'normal_proxy_fpr': candidate['normal_proxy_selection'] <= g['normal_proxy_fpr_max'],
            'visible_repair_gain': candidate['any_mse'] <= base['any_mse'] * (1 - g['visible_mse_reduction_vs_line_min']),
            'whole_repair_guard': candidate['full_mse'] <= base['full_mse'] * (1 + g['full_mse_increase_vs_line_max']),
            'outside_repair_guard': candidate['outside_support_mse'] <= base['outside_support_mse'] * (1 + g['outside_support_mse_increase_vs_line_max']) + g['outside_support_absolute_slack']}
        decisions[arm] = {'checks': checks, 'all_gates_passed': all(checks.values())}
    write(OUT / 'decision.json', {'status': 'completed_pending_independent_verification', 'arms': decisions,
        'training_updates': 0, 'threshold_tuning': False, 'routing_rule_tuning': False,
        'product_default_changed': False, 'automatic_followup': False,
        'scope': 'Source-macro synthetic development diagnostic; not new blind or real-photo evidence.'})
    print(json.dumps({arm: summary['development'][arm]['mixed']['macro'] for arm in ARMS}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'infer', 'score'])
    {'freeze': freeze, 'infer': infer, 'score': score}[parser.parse_args().stage]()
