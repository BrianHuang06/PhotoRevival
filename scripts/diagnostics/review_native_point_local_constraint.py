"""Necessity review: inspect existing supervision before repeating local loss training."""
from pathlib import Path
from collections import defaultdict
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.training import pilot_native_point_coverage as base
from scripts.diagnostics import attribute_native_point_false_edits as diag

OUT = ROOT / 'artifacts/evaluations/native_point_local_constraint_review_20261027'
read, write, sha, rel, digest = base.read, base.write, base.sha, base.rel, base.digest


def freeze():
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists()
    p = base.frozen()
    diag.frozen()
    jobs = []
    buckets = defaultdict(list)
    for j in p['jobs']['expanded']:
        if j['condition'] in ('control', 'line_only'):
            continue
        key = (j['family'], j['density'], j['layout'], 'mixed' if j['condition'] != 'spot_only' else 'point')
        buckets[key].append(j)
    assert len(buckets) == 16
    for key in sorted(buckets):
        jobs.extend(buckets[key][:2])
    assert len(jobs) == 32
    refs = dict(p['references'])
    evidence = [diag.OUT / 'decision.json', base.OUT / 'decision.json',
        ROOT / 'artifacts/evaluations/segformer_render_boundary_comparison_20261025/decision_notes.json',
        ROOT / 'artifacts/evaluations/segformer_paired_outside_pilot_20261025/decision.json',
        ROOT / 'artifacts/evaluations/segformer_retention_feasibility_20261025/decision.json',
        ROOT / 'docs/scratch_detection.md', ROOT / 'docs/experiment_retrospective_20261025.json']
    for path in [*evidence, Path(__file__), base.OUT / 'protocol.json',
                 base.OUT / 'expanded/endpoint.pt', base.OUT / 'expanded/training_log.json',
                 base.OUT / 'completion.json', diag.OUT / 'completion.json']:
        refs[rel(path)] = sha(path)
    resources = {'estimated_new_bytes': 1500000, 'max_new_bytes': 4000000, 'minimum_free_bytes': 5000000000,
        'cache_retention': '32training examples only,64model forwards, scalar statistics and reference hashes; no weights, score maps or RGB saved.'}
    plan = {'schema': 'scratch-experiment-plan-v1', 'stage': 'diagnostic',
        'question': 'Is nearby outside-support supervision actually missing or diluted in the current570source detector, and does the proposed local soft BCE target lower its false selections?',
        'decision_if_supported': 'Only if near errors lack a substantial share of existing background gradient and targets are mostly compatible, consider one separately frozen matched pilot. This is not a training result.',
        'decision_if_rejected': 'Withdraw automatic local-loss continuation; preserve detector gains and document the earlier failed/partial approaches. Do not convert an oracle repair gain into a training justification.',
        'hypothesis_evidence': [rel(q) for q in evidence], 'pipeline': 'detect_then_repair',
        'new_real_annotations': False, 'historical54_role': 'regression_only', 'teacher_is_ground_truth': False,
        'source_lineage_check': 'First two existing point-bearing training jobs in each16family/density/layout/point-vs-mixed stratum, selected without model scores. Native512 and original frozen training hashes.',
        'label_semantics': 'Known injected positive and support; outside support minus native uncertainty is a proxy region with soft reference targets, not hard clean truth.',
        'sources': p['source_roles'], 'sources_verified_against_manifest': True, 'resources': resources,
        'overwrite_historical_outputs': False, 'runs': [], 'run_count': 0, 'total_updates': 0,
        'cache_inputs': [rel(base.OUT / 'protocol.json'), rel(base.OUT / 'expanded/endpoint.pt')],
        'stop_conditions': ['Exactly32previous training cases/64eval-mode forwards; zero updates, no development/54image access or coefficient search.',
            'Abort on reference, input, label or support hash mismatches; disk outputs below4MB.'],
        'output_directory': rel(OUT)}
    errors = check(plan)
    assert not errors, errors
    protocol = {'schema': 'native-point-local-necessity-review-v1', 'jobs': jobs, 'references': refs,
        'teacher': p['init'], 'candidate': rel(base.OUT / 'expanded/endpoint.pt'), 'threshold': .39,
        'distance': 'Euclidean<=8to union injected support; excludes native uncertainty.',
        'measurement': 'FP32eval-mode candidate probability p and original frozen model(clean)target t. Soft BCE derivative wrt logit is p-t; report absolute gradient mass share near/far, direction and teacher threshold conflict. This is output-space diagnostic, not parameter gradient or update forecast.',
        'decision_rule': 'The claim that global averaging ignores nearby errors is not supported if near receives>=50%of total absolute background logit-gradient mass in>=24/32examples. Do not launch the proposed local amplification in that event. Otherwise investigate only if>=95%of near false selections have reference targets below fixed threshold; no automatic training.',
        'resources': resources, 'historical_review': [
            {'experiment': 'segformer_boundary_guard_20261025', 'kind': '860hand-picked sparse background labels,extraBCE0.10', 'result': 'Training false selections411to9; other-source core recall73.19%to67.06%; no repair improvement over matched control.', 'difference': 'Real sparse assistant labels versus current dense synthetic support; same risk of training fit and recall sacrifice.'},
            {'experiment': 'segformer_render_boundary_comparison_20261025', 'kind': 'Local distance auxiliary loss,three training orders', 'result': 'New-renderer recall approximately-0.01pp and near-label selected area-0.21%; no substantive benefit.', 'difference': 'Distance loss is not the current soft-target BCE, but prohibits presenting local geometry weighting as untried.'},
            {'experiment': 'segformer_paired_outside_pilot_20261025', 'kind': 'One-sided probability consistency outside support', 'result': 'Primary repairMSE-10.493%;R2recall26.5896%to25.6593%,failed guards;partial useful gain retained.', 'difference': 'Current plan would use fixed teacher and two-sided BCE instead of same-model one-sided targets; shared-weight recall risk remains.'},
            {'experiment': 'segformer_retention_feasibility_20261025', 'kind': 'No-training teacher-target audit', 'result': '26.95%of prior outside-support pixels would be pushed upward by extra softBCE; direct teacher imitation not justified.', 'difference': 'Current point/mixed sourcecoverage and teacher/student pair differ; direct check needed.'} ]}
    write(OUT / 'plan.json', plan)
    write(OUT / 'protocol.json', protocol)
    (OUT / 'protocol.sha256').write_text(sha(OUT / 'protocol.json') + '\n')
    write(OUT / 'preflight.json', {'status': 'passed', 'training_updates': 0, 'planned_model_forwards': 64, 'errors': errors})
    write(OUT / 'iteration_before.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    write(OUT / 'policy_before.json', read(ROOT / 'docs/experiment_retrospective_20261025.json'))
    print('Frozen32training-side cases,0updates;history review recorded.', flush=True)


def run():
    import numpy as np
    import torch
    from scipy.ndimage import distance_transform_edt
    from photo_revival import detector_zoo_models as models
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text().strip()
    for path, h in p['references'].items():
        assert sha(ROOT / path) == h, path
    assert not (OUT / 'started.json').exists()
    write(OUT / 'started.json', {'training_updates': 0, 'model_forwards': 64})
    base.configure()
    teacher, candidate = base.load_model(p['teacher']['checkpoint']), base.load_model(ROOT / p['candidate'])
    logs = {r['step']: r for r in read(base.OUT / 'expanded/training_log.json')}
    records = []
    for j in p['jobs']:
        rgb, packed, _, _, _ = base.data.render_group(j)
        x, clean = rgb[j['condition']], rgb['control']
        m = base.data.old.unpack(packed[j['condition']])
        support = m['line_support'] | m['spot_support']
        normal = m['normal_proxy']
        assert np.array_equal(normal, ~(support | m['native_uncertainty']))
        assert np.array_equal(x[normal], clean[normal])
        log = logs[j['step']]
        assert digest(x) == log['input_sha256'] and digest(normal) == log['anchor_sha256']
        assert digest(m['any_visible']) == log['target_sha256']
        near = normal & (distance_transform_edt(~support) <= 8)
        far = normal & ~near
        with torch.inference_mode():
            t = teacher(models.tensor(clean, 'cuda')).sigmoid()[0, 0].cpu().numpy()
            s = candidate(models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy()
        assert np.isfinite(t).all() and np.isfinite(s).all()
        grad = s.astype('float64') - t.astype('float64')
        neg_mass = float(np.abs(grad[normal]).sum())
        positive_mass = float((1-s[m['any_visible']]).mean())
        bands = {}
        for name, band in (('near', near), ('far', far)):
            selected = band & (s >= .39)
            count, selected_count = int(band.sum()), int(selected.sum())
            mass = float(np.abs(grad[band]).sum())
            bands[name] = {'pixels': count, 'selected': selected_count,
                'selection_rate': selected_count/count if count else None,
                'absolute_logit_gradient_sum': mass,
                'share_of_global_background_abs_gradient': mass/neg_mass if neg_mass else None,
                'share_of_background_pixels': count/int(normal.sum()),
                'would_push_score_up_pixels': int((band & (grad < 0)).sum()),
                'selected_target_below_threshold': int((selected & (t < .39)).sum()),
                'selected_push_down': int((selected & (grad > 0)).sum()),
                'extra_unit_local_term_to_existing_band_gradient_ratio': int(normal.sum())/count if count else None}
        records.append({'step': j['step'], 'source_id': j['source_id'], 'condition': j['condition'],
            'family': j['family'], 'density': j['density'], 'layout': j['layout'],
            'input_sha256': digest(x), 'teacher_response_sha256': digest(t), 'candidate_response_sha256': digest(s),
            'positive_gradient_mass_after_normalization': positive_mass,
            'background_gradient_mass_after_normalization': neg_mass/int(normal.sum()), 'bands': bands})
    write(OUT / 'records.json', records)
    dominant = sum(r['bands']['near']['share_of_global_background_abs_gradient'] >= .5 for r in records)
    selected = sum(r['bands']['near']['selected'] for r in records)
    compatible = sum(r['bands']['near']['selected_target_below_threshold'] for r in records)
    summary = {'cases': len(records), 'sources': len({r['source_id'] for r in records}),
        'near_dominates_existing_background_gradient_cases': dominant,
        'near_gradient_share_median': float(np.median([r['bands']['near']['share_of_global_background_abs_gradient'] for r in records])),
        'near_pixel_share_median': float(np.median([r['bands']['near']['share_of_background_pixels'] for r in records])),
        'unit_local_term_extra_gradient_multiplier_median': float(np.median([r['bands']['near']['extra_unit_local_term_to_existing_band_gradient_ratio'] for r in records])),
        'near_selected_target_below_threshold_fraction': compatible/selected,
        'global_averaging_ignores_near_claim_supported': dominant < 24,
        'proposed_local_amplification_ready': dominant < 24 and compatible/selected >= .95,
        'training_updates': 0, 'model_forwards': 64,
        'limits': 'Seen training examples,32stratified cases,output-space gradient only. Does not prove that local weighting cannot work or predict shared-parameter updates. Enough to reject a claim of missing/ignored supervision if it already dominates.'}
    write(OUT / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['freeze', 'run'])
    {'freeze': freeze, 'run': run}[parser.parse_args().phase]()
