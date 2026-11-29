"""Frozen 2x2 counterfactual mask removal; diagnostic ground truth, never deployment."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.evaluation import evaluate_native_point_coverage as prior

data = prior.data
read, write, sha, rel, image, digest = prior.read, prior.write, prior.sha, prior.rel, prior.image, prior.digest
OUT = ROOT / 'artifacts/evaluations/native_point_false_edit_attribution_20261027'
ARMS = ('original', 'remove_near', 'remove_far', 'remove_both')
MIXED = ('line_then_spot', 'spot_then_line')
REGIONS = ('full', 'any', 'spot', 'line', 'normal_proxy', 'outside_support',
           'near_proxy', 'far_proxy', 'correctly_selected_damage', 'missed_damage', 'other')
SLICES = [family + '_' + subset for family in ('matched', 'heldout') for subset in
          ('mixed', 'sparse', 'dense', 'separated', 'crossing')]


def freeze():
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists()
    pp = prior.exp.frozen()
    completed = read(prior.OUT / 'completion.json')
    assert completed['status'] == 'completed_verified_research_only_not_promoted'
    for path, h in completed['artifact_hashes'].items():
        assert sha(ROOT / path) == h, path
    groups = pp['evaluation_groups']
    assert len(groups) == 144 and len({g['source_id'] for g in groups}) == 12
    refs = dict(pp['references'])
    dependencies = [Path(__file__), Path(prior.__file__), prior.OUT / 'protocol.json', prior.OUT / 'completion.json',
        prior.OUT / 'verification.json', prior.OUT / 'predictions.json', prior.OUT / 'evaluation_records.json',
        prior.OUT / 'analysis.json', prior.OUT / 'error_localization.json', data.OUT / 'groups.json',
        prior.OUT / 'expanded/endpoint.pt', prior.OUT / 'control/endpoint.pt']
    refs.update({rel(path): sha(path) for path in dependencies})
    predictions = read(prior.OUT / 'predictions.json')
    keys = {g['input_hashes'][kind] for g in groups for kind in MIXED}
    for a in predictions:
        if a['arm'] in ('line', 'expanded') and a['input_pixel_sha256'] in keys:
            refs[a['mask_path']] = a['mask_sha256']
    resources = {'estimated_new_bytes': 12000000, 'max_new_bytes': 30000000, 'minimum_free_bytes': 5000000000,
        'cache_retention': 'Reference existing masks/weights. Scalar records, <=4native previews. No new scores, checkpoints, full input/repair cache or downloads.'}
    plan = {'schema': 'scratch-experiment-plan-v1', 'stage': 'diagnostic',
        'question': 'With all original true-positive selections and misses fixed, does removing nearby outside-support selection reduce mixed Telea error more than removing far selection?',
        'decision_if_supported': 'Preserve570source detection gains and prioritize a separately frozen training-only local background constraint; no GT mask filtering in inference.',
        'decision_if_rejected': 'Do not assume proximity implies repair causality; report far-region costs, interactions or residual repair limits before any new training.',
        'hypothesis_evidence': [rel(prior.OUT / 'decision.json'), rel(prior.OUT / 'error_localization.json')],
        'necessity': 'Previously76.6%of false selections were within8px, but their count share does not establish repair-cost contribution. A fixed-mask2x2intervention isolates this cheaply before training.',
        'pipeline': 'detect_then_repair', 'new_real_annotations': False, 'historical54_role': 'regression_only',
        'teacher_is_ground_truth': False, 'source_lineage_check': 'Existing verified native512v2development groups, cached.39line+expanded binary mask union, unchanged RGB and labels.',
        'label_semantics': 'Only remove selected normal_proxy pixels outside both synthetic supports and known native uncertainty; preserve selected visible positives, invisible support and uncertain native pixels. Ground-truth-conditioned intervention is diagnostic-only.',
        'sources': pp['source_roles'], 'sources_verified_against_manifest': True, 'resources': resources,
        'overwrite_historical_outputs': False, 'runs': [], 'run_count': 0, 'total_updates': 0,
        'cache_inputs': [rel(prior.OUT / 'predictions.json'), rel(prior.OUT / 'evaluation_records.json'), rel(data.OUT / 'groups.json')],
        'stop_conditions': ['Exactly144groups/288mixed conditions with4predefined masks; no model forwards, updates, new datasets, threshold/radius search or54pixels.',
            'All variants must be subsets of the original mask, preserve every visible true-positive selection, and leave missed damage unchanged.',
            'Stop on frozen-hash, baseline replay, label/geometry or writeback failures; maximum30MB output and5GBfree.'],
        'output_directory': rel(OUT)}
    errors = check(plan)
    assert not errors, errors
    protocol = {'schema': 'native-point-false-edit-attribution-v1', 'groups': groups,
        'conditions': list(MIXED), 'arms': list(ARMS), 'source_roles': pp['source_roles'],
        'prediction': 'Frozen OR of original line and570source candidate at.39; no new inference.',
        'near_distance': 8, 'distance_rule': 'Euclidean distance to union of injected line and spot supports; near<=8,far>8. Inherited from previous diagnostic, not searched here.',
        'removal_rule': 'P & normal_proxy & distance_band; both interventions leave all other pixels and detections unchanged.',
        'repair': {'method': 'cv2.INPAINT_TELEA', 'radius': 3},
        'metrics': {'aggregation': 'Pool integer SSE/pixels within source and slice, then equal-weight source means. Fixed regions across arms.',
            'factorial': 'near_marginal=E00-E10;far_marginal=E00-E01;joint=E00-E11;interaction=E00-E10-E01+E11.',
            'order_averaged_attribution': 'near=.5*((E00-E10)+(E01-E11));far=.5*((E00-E01)+(E10-E11));these sum to joint, not separate additive causal mechanisms.',
            'fixed_partition': 'correctly_selected_damage + missed_damage + normal_proxy + other partitions all pixels. Missed damage is unchanged by removal-only interventions.'},
        'decision_rules': {'scope': 'matched mixed diagnostic, not model promotion', 'near_full_mse_reduction_min': .10,
            'near_full_improving_sources_min': 8, 'near_spot_mse_increase_max': .01,
            'near_attribution_share_of_positive_joint_min': .50, 'heldout_near_full_mse_max_increase': .01},
        'preview_group_ids': [next(g['id'] for g in groups if g['source_id'] == sid and g['family'] == family
            and g['density'] == density and g['layout'] == layout) for sid, family, density, layout in
            [('image-007', 'ragged_chip', 'sparse', 'separated'), ('image-272', 'granular_flake', 'dense', 'crossing'),
             ('image-373', 'granular_flake', 'dense', 'separated'), ('photo-0175', 'soft_pit', 'dense', 'crossing')]],
        'resources': resources, 'references': refs,
        'limitations': ['All interventions use known synthetic support; not deployable corrections or measured detector improvement.',
            'Ground truth is limited to synthetic visible damage; backgrounds can contain original damage, so normal_proxy is not certified normal.',
            'Telea responds nonlinearly to mask geometry and context; local and far effects may interact.',
            'Does not recover missed pixels or establish whether a learned local constraint can reproduce this behavior.',
            'One fixed detector pair,12historically reused development sources; no real-label or new-blind-test claim.']}
    write(OUT / 'plan.json', plan)
    write(OUT / 'protocol.json', protocol)
    (OUT / 'protocol.sha256').write_text(sha(OUT / 'protocol.json') + '\n')
    write(OUT / 'preflight.json', {'status': 'passed', 'errors': errors, 'conditions': 288, 'arms': 4, 'training_updates': 0, 'model_inference_calls': 0})
    write(OUT / 'iteration_before.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    write(OUT / 'policy_before.json', read(ROOT / 'docs/experiment_retrospective_20261025.json'))
    print('Frozen144groups,288conditions,4mask interventions;zero training/inference.', flush=True)


def frozen():
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text().strip()
    assert all(sha(ROOT / path) == h for path, h in p['references'].items())
    assert shutil.disk_usage(ROOT).free > p['resources']['minimum_free_bytes']
    assert sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()) < p['resources']['max_new_bytes']
    return p


@lru_cache(maxsize=1)
def assets():
    return {(a['arm'], a['input_pixel_sha256']): a for a in read(prior.OUT / 'predictions.json')}


def initial_mask(g, kind):
    import numpy as np
    masks = []
    for arm in ('line', 'expanded'):
        a = assets()[arm, g['input_hashes'][kind]]
        masks.append(prior.mask_array(a['mask_path'], a['mask_sha256']) > 0)
    return np.logical_or(*masks)


def masks_and_regions(g, kind, labels):
    import cv2
    import numpy as np
    pred = initial_mask(g, kind)
    support = labels['line_support'] | labels['spot_support']
    distance = cv2.distanceTransform((~support).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    normal = labels['normal_proxy']
    near, far = normal & (distance <= 8), normal & (distance > 8)
    variants = {'original': pred, 'remove_near': pred & ~near, 'remove_far': pred & ~far, 'remove_both': pred & ~normal}
    target = labels['any_visible']
    regions = {'full': np.ones((512, 512), bool), 'any': target, 'spot': labels['spot_visible'],
        'line': labels['line_visible'], 'normal_proxy': normal, 'outside_support': ~support,
        'near_proxy': near, 'far_proxy': far, 'correctly_selected_damage': pred & target,
        'missed_damage': ~pred & target, 'other': ~(target | normal)}
    for mask in variants.values():
        assert not np.any(mask & ~pred)
        assert np.array_equal(mask & target, pred & target)
        assert np.array_equal(mask[support | labels['native_uncertainty']], pred[support | labels['native_uncertainty']])
    assert np.array_equal(near | far, normal) and not np.any(near & far)
    assert np.all(sum(regions[k].astype('uint8') for k in ('correctly_selected_damage', 'missed_damage', 'normal_proxy', 'other')) == 1)
    return variants, regions


def belongs(row, subset):
    family, name = subset.split('_', 1)
    if (row['family'] == data.HELDOUT_FAMILY) != (family == 'heldout'):
        return False
    return name == 'mixed' or name == row['density'] or name == row['layout']


def summarize(rows):
    sources = {}
    for sid in sorted({r['source_id'] for r in rows}):
        rr = [r for r in rows if r['source_id'] == sid]
        values = {}
        for name in REGIONS:
            denominator = sum(r['regions'][name]['pixels'] for r in rr)
            values[name + '_mse'] = sum(r['regions'][name]['sse'] for r in rr) / (3 * denominator) if denominator else None
        values['selected_pixels_per_condition'] = sum(r['selected_pixels'] for r in rr) / len(rr)
        sources[sid] = values
    return {'logical_rows': len(rows), 'sources': len(sources), 'per_source': sources,
        'macro': {k: sum(v[k] for v in sources.values() if v[k] is not None) / sum(v[k] is not None for v in sources.values())
            if any(v[k] is not None for v in sources.values()) else None for k in next(iter(sources.values()))}}


def attribution(summary):
    result = {}
    for subset in SLICES:
        per_source = {}
        for sid in summary['original'][subset]['per_source']:
            per_source[sid] = {}
            for region in REGIONS:
                a, b, c, d = [summary[arm][subset]['per_source'][sid][region + '_mse'] for arm in ARMS]
                if any(x is None for x in (a, b, c, d)):
                    continue
                per_source[sid][region] = {'near_marginal_reduction': a - b, 'far_marginal_reduction': a - c,
                    'joint_reduction': a - d, 'interaction': a - b - c + d,
                    'near_order_averaged': .5 * (a - b + c - d), 'far_order_averaged': .5 * (a - c + b - d)}
        macro = {region: {metric: sum(v[region][metric] for v in per_source.values() if region in v) / sum(region in v for v in per_source.values())
            for metric in next(v[region] for v in per_source.values() if region in v)}
            for region in REGIONS if any(region in v for v in per_source.values())}
        result[subset] = {'per_source': per_source, 'macro': macro}
    return result


def run():
    import cv2
    import numpy as np
    p = frozen()
    assert not (OUT / 'started.json').exists()
    write(OUT / 'started.json', {'protocol_sha256': sha(OUT / 'protocol.json'), 'training_updates': 0, 'model_inference_calls': 0})
    baseline = {(r['id'], r['arm']): r for r in read(prior.OUT / 'evaluation_records.json')}
    start = time.perf_counter()

    def process(g):
        rgb, packed, _, _, _ = data.render_group(g)
        rows, cache = [], {}
        for kind in MIXED:
            x, clean = rgb[kind], rgb['control']
            assert digest(x) == g['input_hashes'][kind]
            assert digest(packed[kind]) == g['label_hashes'][kind]
            labels = data.old.unpack(packed[kind])
            masks, regions = masks_and_regions(g, kind, labels)
            original = baseline[g['id'] + '__' + kind, 'expanded_union']
            assert digest(masks['original'].astype('uint8') * 255) == original['mask_pixel_sha256']
            for arm, mask in masks.items():
                mask8 = mask.astype('uint8') * 255
                key = (g['input_hashes'][kind], digest(mask8))
                if key not in cache:
                    cache[key] = cv2.inpaint(x, mask8, 3, cv2.INPAINT_TELEA)
                repair = cache[key]
                assert np.array_equal(repair[~mask], x[~mask])
                assert np.array_equal(repair[regions['missed_damage']], x[regions['missed_damage']])
                err = np.square(repair.astype('int64') - clean)
                numbers = {k: {'pixels': int(region.sum()), 'sse': int(err[region].sum())} for k, region in regions.items()}
                assert sum(numbers[k]['sse'] for k in ('correctly_selected_damage', 'missed_damage', 'normal_proxy', 'other')) == numbers['full']['sse']
                if arm == 'original':
                    assert digest(repair) == original['repair_pixel_sha256']
                    assert all(numbers[k]['sse'] == original['regions'][k]['sse'] and numbers[k]['pixels'] == original['regions'][k]['pixels']
                        for k in ('full', 'any', 'spot', 'line', 'normal_proxy', 'outside_support'))
                rows.append({'id': g['id'] + '__' + kind, 'group_id': g['id'], 'source_id': g['source_id'],
                    'family': g['family'], 'density': g['density'], 'layout': g['layout'], 'condition': kind,
                    'arm': arm, 'input_pixel_sha256': g['input_hashes'][kind], 'mask_pixel_sha256': digest(mask8),
                    'repair_pixel_sha256': digest(repair), 'selected_pixels': int(mask.sum()),
                    'removed_pixels': int((masks['original'] & ~mask).sum()),
                    'visible_true_positive_pixels': int((mask & labels['any_visible']).sum()), 'regions': numbers})
        return rows, len(cache)
    records, repair_calls = [], 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (rr, calls) in enumerate(pool.map(process, p['groups']), 1):
            records.extend(rr)
            repair_calls += calls
            if i % 24 == 0:
                print('Attributed', i, '/144groups', flush=True)
    assert len(records) == 1152
    write(OUT / 'records.json', records)
    summary = {arm: {subset: summarize([r for r in records if r['arm'] == arm and belongs(r, subset)]) for subset in SLICES} for arm in ARMS}
    effects = attribution(summary)
    write(OUT / 'analysis.json', summary)
    write(OUT / 'attribution.json', effects)
    a, b = [summary[arm]['matched_mixed']['macro'] for arm in ('original', 'remove_near')]
    src = effects['matched_mixed']['per_source']
    near_effect = effects['matched_mixed']['macro']['full']
    rules = p['decision_rules']
    improving = sum(v['full']['near_marginal_reduction'] > 0 for v in src.values())
    checks = {'near_full_gain': b['full_mse'] <= a['full_mse'] * (1 - rules['near_full_mse_reduction_min']),
        'near_improving_sources': improving >= rules['near_full_improving_sources_min'],
        'spot_preserved_or_improved': b['spot_mse'] <= a['spot_mse'] * (1 + rules['near_spot_mse_increase_max']),
        'near_dominant_order_averaged': near_effect['joint_reduction'] > 0 and near_effect['near_order_averaged'] >= near_effect['joint_reduction'] * rules['near_attribution_share_of_positive_joint_min'],
        'heldout_direction_preserved': summary['remove_near']['heldout_mixed']['macro']['full_mse'] <= summary['original']['heldout_mixed']['macro']['full_mse'] * (1 + rules['heldout_near_full_mse_max_increase'])}
    write(OUT / 'interpretation.json', {'status': 'analyzed_pending_verification', 'checks': checks,
        'supports_local_constraint_investigation': all(checks.values()), 'near_full_improving_sources': improving,
        'matched_near_full_mse_reduction_fraction': 1 - b['full_mse'] / a['full_mse'],
        'matched_near_spot_mse_reduction_fraction': 1 - b['spot_mse'] / a['spot_mse'],
        'matched_full_attribution': near_effect, 'detector_improvement_claimed': False,
        'ground_truth_used_for_diagnostic_masks': True, 'deployment_recipe_created': False,
        'next_step_scope': 'Use the counterfactual only to judge whether a separately frozen training-only local constraint has sufficient motivation; retain existing570weights and detection gains.'})
    frozen()
    write(OUT / 'run_complete.json', {'status': 'complete', 'logical_rows': len(records),
        'unique_mixed_inputs': len({r['input_pixel_sha256'] for r in records}), 'telea_calls': repair_calls,
        'seconds': time.perf_counter() - start, 'model_inference_calls': 0, 'training_updates': 0, 'downloads': 0,
        'records_sha256': sha(OUT / 'records.json')})
    print(json.dumps({'checks': checks, 'near_reduction': 1 - b['full_mse'] / a['full_mse'], 'full_attribution': near_effect}), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['freeze', 'run'])
    {'freeze': freeze, 'run': run}[ap.parse_args().phase]()
