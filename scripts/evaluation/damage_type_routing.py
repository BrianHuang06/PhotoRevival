"""Frozen-mask category-routing diagnostic, no neural inference or training.

Stages: freeze -> select (four training sources only) -> evaluate (rule locked).
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.training import pilot_spot_detection_smallfit as prior

read, write, sha, image, rel = prior.read, prior.write, prior.sha, prior.image, prior.rel
OUT = ROOT/'artifacts/evaluations/damage_type_routing_20261027'
PARENT = prior.OUT
ARMS = ('line', 'union', 'routed')


def frozen():
    p = read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    for name, digest in p['references'].items():
        assert sha(ROOT/name) == digest, name
    assert shutil.disk_usage(ROOT).free > p['resources']['minimum_free_bytes']
    assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) < p['resources']['max_new_bytes']
    return p


def freeze():
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists()
    pp = prior.frozen()
    verification = read(PARENT/'verification.json')
    assert verification['status'] == 'passed'
    assert sha(PARENT/'evaluation_records.json') == verification['evaluation_sha256']
    parent_rows = read(PARENT/'evaluation_records.json')
    rows = [r for r in parent_rows if r['arm'] in ('frozen', 'spot')]
    assert len(rows) == 440
    for r in rows:
        assert sha(ROOT/r['mask']['path']) == r['mask']['sha256']
        assert sha(ROOT/r['input_path']) == r['input_sha256']
    rules = [dict(id=f'a{area}_r{aspect}', max_area=area, max_aspect=aspect,
                  max_span=32, min_fill=.2, min_area=1, connectivity=8)
             for area in (16, 64, 256) for aspect in (2, 3, 6)]
    resources = dict(estimated_new_bytes=16000000, max_new_bytes=30000000, minimum_free_bytes=5000000000,
                     cache_retention='Reuse440old binary masks; save440new binary masks, scalar tables and<=8boards; no models, full images, probability maps or optimizer states.')
    plan = {'schema': 'scratch-experiment-plan-v1', 'stage': 'diagnostic',
        'question': 'Can training-selected compact-component routing combine frozen line/point weights while retaining point repair gains and controlling false edits?',
        'decision_if_supported': 'Keep the simple routed research configuration for future confirmation; no default replacement or automatic training.',
        'decision_if_rejected': 'Keep quantified partial benefits but stop this nine-rule diagnostic; no post-hoc tuning on heldout sources.',
        'hypothesis_evidence': [rel(PARENT/'analysis.json'), rel(PARENT/'interpretation.json')],
        'necessity': 'Point fine-tuning gained recall but destroyed line precision. A frozen two-expert composition can preserve line predictions; an existing-mask replay isolates whether simple geometry removes harmful point additions before training a router.',
        'simpler_alternatives': 'Keep line-only baseline; compare direct union. Reject added complexity if routing has insufficient benefit.',
        'pipeline': 'detect_then_repair', 'new_real_annotations': False, 'historical54_role': 'regression_only',
        'teacher_is_ground_truth': False, 'source_lineage_check': 'Reuse exact verified512 masks/inputs; four selection-training sources disjoint from twelve heldout sources; no historical54 inference.',
        'label_semantics': 'Point positives are frozen visible compact injection components; other damage ignored. Baseline predictions and pseudo-clean backgrounds are not human labels. Line protocol retains its original truth/ignore.',
        'sources': read(PARENT/'plan.json')['sources'], 'sources_verified_against_manifest': True,
        'resources': resources, 'overwrite_historical_outputs': False,
        'runs': [], 'run_count': 0, 'total_updates': 0,
        'cache_inputs': [rel(PARENT/'evaluation_records.json'), rel(PARENT/'protocol.json')],
        'stop_conditions': ['Exactly nine rules selected only on four training sources; freeze one rule before heldout evaluation.',
                            'No new weights, neural inference, threshold scan, annotations, input edits or downloads.',
                            'Stop on changed hashes/invalid masks or30MB output cap; preserve original outputs.'],
        'output_directory': rel(OUT)}
    errors = check(plan)
    assert not errors, errors
    references = {rel(Path(__file__)): sha(Path(__file__)), **pp['references']}
    for name in ('protocol.json', 'evaluation_records.json', 'analysis.json', 'verification.json', 'completion.json'):
        references[rel(PARENT/name)] = sha(PARENT/name)
    for r in rows:
        references[r['mask']['path']] = r['mask']['sha256']
    protocol = {'schema': 'frozen-damage-type-routing-v1', 'arms': list(ARMS), 'rules': rules,
        'route_definition': 'line_mask OR selected8connected_components(spot_mask). Preserve every line pixel; filter whole spot components by predicted area, bbox span/aspect/fill before union. No truth, reference clean image, filename or source role used by router.',
        'expert_thresholds': {'line': .39, 'spot': .39}, 'repair': {'algorithm': 'OpenCV Telea', 'radius': 3},
        'train_sources': sorted({r['source_id'] for r in pp['train']}),
        'heldout_sources': sorted({r['source_id'] for r in pp['heldout']}),
        'selection': {'cohort': 'four_training_sources_only', 'admissible_control_fpr_max': .002,
            'minimum_retained_extra_point_tp_vs_union': .70,
            'objective': 'Maximize source-macro F0.5 on twelve training point images, after eligibility. Tie: lower controlFPR, smaller area, smaller aspect.',
            'fallback': 'If no rule eligible, choose best source-macroF0.5 anyway, flag ineligible; still evaluate once as failed-feasibility diagnostic, never promote.'},
        'gates': {'point_recall_gain_vs_line': .10, 'retained_extra_point_tp_vs_union_min': .80,
            'point_precision_min': .90, 'point_mse_reduction_vs_line_min': .05,
            'full_mse_relative_increase_vs_line_max': .01, 'uninjected_relative_increase_vs_line_max': .01,
            'uninjected_absolute_slack': .0001, 'control_fpr_max': .002,
            'line_recall_loss_max': .01, 'line_precision_loss_max': .005,
            'line_full_mse_relative_increase_max': .01,
            'control_fpr_reduction_vs_union_min': .25, 'uninjected_mse_reduction_vs_union_min': .25},
        'resources': resources, 'references': references,
        'limitations': ['Shape routing is a heuristic, not a learned semantic category classifier.',
            'The point specialist was fitted on four sources; rule selection reuses those training sources and is optimistic.',
            'Twelve heldout sources were already inspected in earlier research; no new blind-test claim.',
            'Point inputs are old512 crops, potentially upstream-resized; line inputs use different native512 crops. No cross-domain metric mixing.',
            'Point subset includes small line fragments; existing texture assets may overlap across sources.',
            'Pseudo-clean backgrounds may contain old damage; measured false-positive rates apply to synthetic-label semantics.',
            'Fixed512 component areas do not establish arbitrary-resolution robustness.']}
    write(OUT/'plan.json', plan); write(OUT/'protocol.json', protocol)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n')
    write(OUT/'preflight.json', {'status': 'passed', 'errors': errors, 'training_updates': 0,
                               'neural_inference_calls': 0, 'input_mask_records': len(rows)})
    write(OUT/'iteration_before.json', read(ROOT/'docs/scratch_detector_iteration.json'))
    write(OUT/'policy_before.json', read(ROOT/'docs/experiment_retrospective_20261025.json'))
    print(json.dumps({'stage': 'frozen', 'rules': len(rules), 'bytes_cap': resources['max_new_bytes']}))


def combine(line, spot, rule=None):
    """Inference-only routing: the only inputs are two predicted binary masks."""
    import cv2
    import numpy as np
    assert line.shape == spot.shape and line.ndim == 2
    if rule is None:
        kept = spot > 0
    else:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((spot > 0).astype('uint8'), connectivity=8)
        accept = np.zeros(count, bool)
        for i in range(1, count):
            _, _, width, height, area = map(int, stats[i])
            accept[i] = (rule['min_area'] <= area <= rule['max_area']
                and max(width, height) <= rule['max_span']
                and max(width, height)/min(width, height) <= rule['max_aspect']
                and area/(width*height) >= rule['min_fill'])
        kept = accept[labels]
    result = ((line > 0) | kept).astype('uint8')*255
    assert np.all(result[line > 0] == 255)
    return result


def load_context():
    pp = read(PARENT/'protocol.json')
    rows = read(PARENT/'evaluation_records.json')
    index = {(r['arm'], r['kind'], r['id']): r for r in rows}
    points = {r['id']: r for r in pp['train']+pp['heldout']}
    lines = {r['id']: r for r in pp['line_regression']}
    return pp, rows, index, points, lines


def rate(num, den):
    return num/den if den else 0.


def point_counts(row, mask):
    import numpy as np
    _, _, _, _, target, ignore, *_ = prior.data.arrays(row)
    pred, valid = mask > 0, ~ignore
    return {k: int(arr.sum()) for k, arr in zip(('tp', 'fp', 'fn', 'tn'),
        (pred&target, pred&valid&~target, ~pred&target, ~pred&valid&~target))}


def select():
    p = frozen()
    assert not (OUT/'selection.json').exists()
    pp, rows, index, points, _ = load_context()
    training = [r for r in rows if r['arm'] == 'frozen' and r['cohort'] == 'train']
    assert len(training) == 16 and {r['source_id'] for r in training} == set(p['train_sources'])
    cached = []
    for r in training:
        line = image(ROOT/r['mask']['path'], True)
        spot = image(ROOT/index['spot', r['kind'], r['id']]['mask']['path'], True)
        # This stage never reads any heldout prediction arrays or heldout labels.
        if r['kind'] == 'point':
            baseline = point_counts(points[r['id']], line)
            union = point_counts(points[r['id']], combine(line, spot))
            cached.append((r, line, spot, baseline, union))
        else:
            assert r['kind'] == 'point_control'
            cached.append((r, line, spot, None, None))
    extra_union = sum(u['tp']-b['tp'] for r,l,s,b,u in cached if r['kind'] == 'point')
    results = []
    for rule in p['rules']:
        counts, controls = [], []
        for r, line, spot, baseline, union in cached:
            mask = combine(line, spot, rule)
            if r['kind'] == 'point':
                counts.append(dict(point_counts(points[r['id']], mask), source_id=r['source_id'], id=r['id'], baseline_tp=baseline['tp']))
            else:
                # Frozen smallfit controls have no matching native-ignore masks.
                row = next(t for t in pp['train'] if t['source_id'] == r['source_id'])
                assert row['native_ignore'] is None
                controls.append({'id': r['id'], 'selected': int((mask > 0).sum()), 'pixels': mask.size})
        source_scores = {}
        for sid in p['train_sources']:
            rr = [r for r in counts if r['source_id'] == sid]
            tp, fp, fn = (sum(r[k] for r in rr) for k in ('tp', 'fp', 'fn'))
            source_scores[sid] = rate(1.25*tp, 1.25*tp+.25*fn+fp)
        fpr = rate(sum(r['selected'] for r in controls), sum(r['pixels'] for r in controls))
        retained = rate(sum(r['tp']-r['baseline_tp'] for r in counts), extra_union)
        eligible = fpr <= p['selection']['admissible_control_fpr_max'] and retained >= p['selection']['minimum_retained_extra_point_tp_vs_union']
        results.append({'rule': rule, 'source_macro_f0_5': sum(source_scores.values())/len(source_scores),
            'per_source_f0_5': source_scores, 'control_fpr': fpr, 'retained_extra_point_tp': retained,
            'eligible': eligible, 'point_counts': counts, 'controls': controls})
    eligible = [r for r in results if r['eligible']]
    chosen = sorted(eligible or results, key=lambda r: (-r['source_macro_f0_5'], r['control_fpr'], r['rule']['max_area'], r['rule']['max_aspect']))[0]
    result = {'status': 'selected_locked', 'rule': chosen['rule'], 'selected_eligible': chosen['eligible'],
        'source_macro_f0_5': chosen['source_macro_f0_5'], 'results': results,
        'selection_sources': p['train_sources'], 'selection_input_ids': [r['id'] for r in training],
        'heldout_used_for_selection': False, 'protocol_sha256': sha(OUT/'protocol.json')}
    write(OUT/'selection.json', result)
    (OUT/'selection.sha256').write_text(sha(OUT/'selection.json')+'\n')
    print(json.dumps({k: result[k] for k in ('status', 'rule', 'selected_eligible', 'source_macro_f0_5')}))


def score_record(base, mask, arm, points, lines):
    import cv2
    import numpy as np
    x = image(ROOT/base['input_path']); pred = mask > 0
    repaired = cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA)
    assert np.array_equal(x[~pred], repaired[~pred])
    common = {k: base[k] for k in ('id', 'source_id', 'kind', 'cohort', 'input_path', 'input_sha256')}
    common.update(arm=arm, outside_prediction_changed=0)
    if base['kind'] == 'point':
        return dict(prior.point_record(points[base['id']], mask), **common)
    if base['kind'] == 'point_control':
        row = next(r for r in points.values() if r['source_id'] == base['source_id'])
        native = image(ROOT/row['native_ignore']['path'], True) > 0 if row['native_ignore'] else np.zeros(pred.shape, bool)
        return dict(common, selected_valid=int((pred&~native).sum()), valid_pixels=int((~native).sum()),
                    full_mse=float(np.square(repaired.astype(float)-x).mean()), mask_pixels=int(pred.sum()))
    row = lines[base['id']]
    clean = image(row['clean_path']); target = image(row['files']['truth']['path'], True) > 0
    valid = image(row['files']['ignore']['path'], True) == 0
    counts = {k: int(arr.sum()) for k, arr in zip(('tp', 'fp', 'fn', 'tn'),
        (pred&target&valid, pred&~target&valid, ~pred&target&valid, ~pred&~target&valid))}
    return dict(common, **counts, group=base['group'], full_mse=float(np.square(repaired.astype(float)-clean).mean()))


def summarize(records):
    import numpy as np
    summaries = {}
    for arm in ARMS:
        r = [r for r in records if r['arm'] == arm]; a = {}
        for cohort in ('train', 'heldout'):
            point = [x for x in r if x['kind'] == 'point' and x['cohort'] == cohort]
            control = [x for x in r if x['kind'] == 'point_control' and x['cohort'] == cohort]
            a[cohort] = prior.summarize(point)
            a[cohort]['control_fpr'] = rate(sum(x['selected_valid'] for x in control), sum(x['valid_pixels'] for x in control))
            a[cohort]['control_mse'] = float(np.mean([x['full_mse'] for x in control]))
        ll = [x for x in r if x['kind'] == 'line']; cc = [x for x in r if x['kind'] == 'line_control']
        counts = {k: sum(x[k] for x in ll) for k in ('tp', 'fp', 'fn', 'tn')}
        per = {}
        for sid in sorted({x['source_id'] for x in ll}):
            rr = [x for x in ll if x['source_id'] == sid]
            tp, fp, fn = (sum(x[k] for x in rr) for k in ('tp', 'fp', 'fn'))
            per[sid] = dict(recall=rate(tp,tp+fn), precision=rate(tp,tp+fp), full_mse=float(np.mean([x['full_mse'] for x in rr])))
        a['line'] = dict(**counts, precision=rate(counts['tp'],counts['tp']+counts['fp']),
                        source_macro_recall=float(np.mean([x['recall'] for x in per.values()])),
                        full_mse=float(np.mean([x['full_mse'] for x in ll])), per_source=per,
                        control_fpr=rate(sum(x['fp'] for x in cc),sum(x['fp']+x['tn'] for x in cc)))
        summaries[arm] = a
    return summaries


def decisions(a, selection, gates):
    r, u, b = (a[arm]['heldout'] for arm in ('routed', 'union', 'line'))
    rl, bl = a['routed']['line'], a['line']['line']
    extra = rate(r['counts']['tp']-b['counts']['tp'], u['counts']['tp']-b['counts']['tp'])
    checks = {'train_selection_eligible': selection['selected_eligible'],
        'point_recall_gain': r['source_macro_recall']-b['source_macro_recall'] >= gates['point_recall_gain_vs_line'],
        'retained_union_extra_point_tp': extra >= gates['retained_extra_point_tp_vs_union_min'],
        'point_precision': r['pixel_precision'] >= gates['point_precision_min'],
        'point_repair': r['point_mse'] <= b['point_mse']*(1-gates['point_mse_reduction_vs_line_min']),
        'full_repair': r['full_mse'] <= b['full_mse']*(1+gates['full_mse_relative_increase_vs_line_max']),
        'uninjected_repair': r['uninjected_mse'] <= b['uninjected_mse']*(1+gates['uninjected_relative_increase_vs_line_max'])+gates['uninjected_absolute_slack'],
        'control_fpr': r['control_fpr'] <= gates['control_fpr_max'],
        'line_recall': bl['source_macro_recall']-rl['source_macro_recall'] <= gates['line_recall_loss_max'],
        'line_precision': bl['precision']-rl['precision'] <= gates['line_precision_loss_max'],
        'line_repair': rl['full_mse'] <= bl['full_mse']*(1+gates['line_full_mse_relative_increase_max']),
        'control_fpr_reduction_vs_union': r['control_fpr'] <= u['control_fpr']*(1-gates['control_fpr_reduction_vs_union_min']),
        'uninjected_repair_reduction_vs_union': r['uninjected_mse'] <= u['uninjected_mse']*(1-gates['uninjected_mse_reduction_vs_union_min'])}
    return {'status': 'complete_bounded_routing_diagnostic', 'checks': checks, 'all_gates_passed': all(checks.values()),
        'retained_extra_point_tp_vs_union': extra, 'improving_point_recall_sources': sum(r['per_source'][s]['recall'] > b['per_source'][s]['recall'] for s in r['per_source']),
        'rule': selection['rule'], 'product_default_changed': False, 'training_updates': 0,
        'neural_inference_calls': 0, 'automatic_followup': False,
        'scope': 'Frozen-mask replay; routing heuristic is not an independently learned semantic classifier.'}


def evaluate():
    import numpy as np
    from PIL import Image
    p = frozen(); selection = read(OUT/'selection.json')
    assert sha(OUT/'selection.json') == (OUT/'selection.sha256').read_text().strip()
    assert not (OUT/'evaluation_started.json').exists()
    write(OUT/'evaluation_started.json', {'selection_sha256': sha(OUT/'selection.json'), 'no_rule_changes_after_selection': True})
    _, parent_rows, index, points, lines = load_context()
    baseline = [r for r in parent_rows if r['arm'] == 'frozen']; result = []
    start = time.perf_counter()
    for i, base in enumerate(baseline, 1):
        line = image(ROOT/base['mask']['path'], True)
        spot = image(ROOT/index['spot', base['kind'], base['id']]['mask']['path'], True)
        original = dict(base, arm='line', added_pixels=0, removed_line_pixels=0)
        result.append(original)
        for arm in ('union', 'routed'):
            mask = combine(line, spot, None if arm == 'union' else selection['rule'])
            dest = OUT/'masks'/arm/base['kind']/(base['id']+'.png')
            dest.parent.mkdir(parents=True, exist_ok=True); assert not dest.exists()
            Image.fromarray(mask).save(dest)
            r = score_record(base, mask, arm, points, lines)
            r.update(mask={'path': rel(dest), 'sha256': sha(dest)}, added_pixels=int(((mask > 0)&(line == 0)).sum()),
                     removed_line_pixels=int(((mask == 0)&(line > 0)).sum()))
            assert r['removed_line_pixels'] == 0
            result.append(r)
        if i % 55 == 0:
            print('Evaluated', i, '/220 input conditions', flush=True)
    assert len(result) == 660
    a = summarize(result); d = decisions(a, selection, p['gates'])
    write(OUT/'evaluation_records.json', result); write(OUT/'analysis.json', a); write(OUT/'decision.json', d)
    write(OUT/'evaluation_complete.json', {'status': 'complete', 'records': len(result), 'baseline_reused': 220,
        'new_binary_masks': 440, 'neural_inference_calls': 0, 'training_updates': 0, 'seconds': time.perf_counter()-start,
        'selection_sha256': sha(OUT/'selection.json'), 'records_sha256': sha(OUT/'evaluation_records.json')})
    frozen()
    print(json.dumps(d, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'select', 'evaluate'])
    stage = parser.parse_args().stage
    {'freeze': freeze, 'select': select, 'evaluate': evaluate}[stage]()
