"""Frozen no-training test: remove the opposite lobe, preserve every main-lobe pixel."""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import cv2
import numpy as np
from scripts.diagnostics import diagnose_r2_miss_geometry as prior
from scripts.diagnostics.experiment_preflight import check

previous = prior.previous
base, train = previous.base, previous.train
read, sha, digest = prior.read, prior.sha, prior.digest
PARENT = prior.PARENT
OUT = ROOT / 'artifacts/evaluations/segformer_r2_shoulder_ablation_20261026'
ARMS = ('control', 'paired')
CONDITIONS = ('original', 'shoulder_removed')
CAP, RESERVE = 20_000_000, 10 * 2**30


def size():
    return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) if OUT.exists() else 0


def store(name, data):
    path = OUT / name
    assert not path.exists(), str(path)
    assert size() + len(data) < CAP and shutil.disk_usage(ROOT).free - len(data) > RESERVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write(name, value):
    store(name, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def pair(case, p):
    x, clean, truth, invisible, _, parts, g = prior.load_inputs(case, p)
    shoulder = (g['instances'] > 0) & (g['effect'] < 0)
    main = truth & (g['effect'] > 0)
    main_axis = main & g['axis']
    modified = x.copy()
    modified[shoulder] = clean[shoulder]
    remaining_support = (g['instances'] > 0) & ~shoulder
    modified_truth, modified_invisible = base.render.labels(clean, modified, remaining_support)
    assert np.array_equal(modified_truth, main)
    assert np.array_equal(modified[~shoulder], x[~shoulder])
    assert np.array_equal(modified[shoulder], clean[shoulder])
    assert not (main & shoulder).any() and main_axis.any()
    assert np.array_equal(parts['axis'], main_axis)
    assert np.array_equal(main, parts['axis'] | parts['main_side'])
    regions = dict(main_visible=main, main_lowvisible=remaining_support & ~main,
                   removed_shoulder=shoulder, unchanged_outside=g['instances'] == 0)
    assert np.all(sum(a.astype(np.uint8) for a in regions.values()) == 1)
    return dict(original=x, shoulder_removed=modified, clean=clean, main=main, axis=main_axis,
                original_truth=truth, original_invisible=invisible, new_invisible=modified_invisible,
                shoulder=shoulder, regions=regions, geometry=g)


def signatures(values):
    return {k: digest(values[k]) for k in ('original', 'shoulder_removed', 'main', 'axis', 'shoulder')}


def prepare():
    assert not OUT.exists(), 'Preserve earlier experiment output'
    p = train.frozen()
    prior.frozen()
    old = read(PARENT / 'records.json')
    cases = sorted([r for r in old if r['case']['dataset'] == 'r2_withheld' and r['case']['delta'] == 12], key=lambda r: r['case']['id'])
    assert len(cases) == 48 and len({r['case']['source_id'] for r in cases}) == 12
    selections = read(PARENT / 'frozen_selections.json')
    assert selections['control']['threshold'] == .77 and selections['paired']['threshold'] == .24
    smoke = ['r2_withheld__image-007_w1_d12_bright', 'r2_withheld__image-373_w2_d12_dark',
             'r2_withheld__photo-0414_w1_d12_dark', 'r2_withheld__photo-0806_w2_d12_bright']
    assert set(smoke) <= {r['case']['id'] for r in cases}
    plan = dict(schema='scratch-experiment-plan-v1', stage='diagnostic', id=OUT.name,
        question='保持主带像素完全不变，仅移去反向旁带后，同一模型的主带检出是否明显恢复？',
        decision_if_supported='仅在两模型均有广泛且至少5pp中心线恢复时，优先核查训练外观覆盖；另行判断是否值得训练。',
        decision_if_rejected='两模型总体提升均小于1pp且任一宽度均未达到5pp时，停止旁带干扰支线；负变化说明旁带提供了检测线索。',
        hypothesis_evidence=[str((prior.OUT / f).relative_to(ROOT)) for f in ('decision.json', 'analysis.json', 'next_step_brief.json')],
        pipeline='detect_then_repair', new_real_annotations=False, teacher_is_ground_truth=False,
        historical54_role='regression_only', source_lineage_check='复用12开发来源原生512裁块；逐项核对原输入、实例、旧mask及修复hash；固定输入对的新hash。',
        label_semantics='原可见真值=maxRGB差>=3；新图仅恢复effect<0的全部旁带支持。主带真值=原truth且effect>0，两个条件共同使用相同分母。底图旧伤未知。',
        sources=read(PARENT / 'plan.json')['sources'], sources_verified_against_manifest=True,
        run_count=0, runs=[], total_updates=0,
        cache_inputs=[str((PARENT / f).relative_to(ROOT)) for f in ('masks', 'records.json', 'frozen_selections.json', 'control/endpoint.pt', 'paired/endpoint.pt')],
        resources=dict(estimated_new_bytes=6_000_000, max_new_bytes=CAP, minimum_free_bytes=RESERVE,
                       cache_retention='仅新条件压缩二值mask、标量、最多6个局部对照图。图像重建在内存，不存浮点分数、不复制权重。'),
        overwrite_historical_outputs=False,
        stop_conditions=['原输入/标签/mask/hash或8次旧图推理复现不符则停', '新增文件超过20MB或剩余空间低于10GiB则停',
                         '不调整阈值/模型/原生成器/Telea半径，不运行训练或54来源回归'],
        scope=dict(sources=12, cases=48, tracks=192, widths=[1, 2], peak_delta=12, polarities=['bright', 'dark']),
        inference=dict(new_condition_forwards=96, original_smoke_forwards=8, smoke_case_ids=smoke,
                       fp32=True, batch_size=1, original_full_outputs='reuse cached masks', downloads=0, training_updates=0),
        primary=dict(metric='source-macro centerline recall within Euclidean1 of predicted MAIN true positives',
                     denominator='identical original visible axis in both conditions', source_aggregation='pool counts within source, equal weight over12 sources'),
        decision_rules=dict(large_recovery='BOTH models gain>=0.05, >=8/12 source gains>0, BOTH width gains>0',
                            little_or_negative_recovery='BOTH overall gains<0.01 AND all model-width gains<0.05',
                            mixed='all other outcomes: keep strata, no broad success or automatic training',
                            rationale='5pp defines a decision-relevant recovery, 1pp defines a small mean effect; descriptive development thresholds, not significance or deployment gates'),
        uncertainty=dict(method='5000 paired source bootstrap draws, equal source weights, percentile95%', seed=2026102601,
                         limitation='12 repeatedly used sources; uncertainty is conditional on these probes, not fresh-image or real-world generalization'),
        secondary=['main pixel recall', 'exact visible-axis recall', 'zero-main-TP tracks', 'width/polarity/source strata',
                   'selected unchanged-outside area', 'selected removed-shoulder area', 'fixed Telea radius3 main/outside/whole error and worse-than-own-input counts'],
        repair_rule='Only predicted masks drive Telea. Compare identical main region and unchanged outside; whole input damage differs, so also compare each repair with its own input.',
        examples='max and min case axis-recall change for each model; fixed image-007 w2 bright and photo-0414 w1 dark; deduplicate IDs; full512 shown at native scale',
        limitations=['仅定位合成R2外观敏感性；删除旁带不是可部署预处理，因其需要真值。',
                     'effect<0的净反号像素被移除；主带中已叠加的高斯旁带贡献不变，不宣称移除了数学上的完整高斯分量。',
                     '同一来源下宽度和极性共享路径，192轨迹不是192个独立来源。',
                     '各模型用原冻结阈值，比较同一模型两个输入条件；不能据此判断新最优阈值。'])
    errors = check(plan)
    assert not errors, errors
    references = {}
    for f in [PARENT / k for k in ('protocol.json', 'records.json', 'frozen_selections.json', 'decision.json')]:
        references[str(f)] = sha(f)
    for arm in ARMS:
        f = PARENT / arm / 'endpoint.pt'
        assert sha(f) == selections[arm]['checkpoint_sha256']
        references[str(f)] = sha(f)
    for src in p['sources'].values():
        for key in ('clean', 'ignore'):
            assert sha(src[key + '_path']) == src[key + '_sha256']
            references[src[key + '_path']] = src[key + '_sha256']
    manifest = []
    for r in cases:
        c = r['case']; v = pair(c, p)
        f = PARENT / 'masks' / (c['id'] + '.npz')
        assert sha(f) == r['mask_file_sha256']
        references[str(f)] = sha(f)
        with np.load(f) as z:
            assert np.array_equal(z['truth'], v['original_truth'])
            assert np.array_equal(z['invisible'], v['original_invisible'])
            for arm in ARMS:
                assert digest(z[arm + '_selected']) == r['variants'][arm]['selected']['mask_digest']
        manifest.append(dict(case=c, signatures=signatures(v), region_pixels={k: int(a.sum()) for k, a in v['regions'].items()},
                             changed_pixels=int(np.any(v['original'] != v['shoulder_removed'], axis=2).sum())))
    OUT.mkdir(parents=True)
    write('equivalence_review.json', dict(equivalent_cache_found=False,
        searched='scripts plus evaluation plan/protocol/decision files; shoulder/unipolar/monopolar/旁带/单极; related directory inventory',
        inspected=dict(path='scripts/evaluation/scratch_polarity_ablation.py', conclusion='20260912 full-image grayscale inversion, different model and images; not main-lobe-fixed R2 ablation'),
        existing_geometry='prior diagnosis reuses original bipolar inputs only; no matching shoulder-removed outputs', no_duplicate_inference_required=False))
    write('plan.json', plan); write('input_manifest.json', manifest); write('reference_manifest.json', references)
    write('iteration_before_experiment.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    write('policy_before_experiment.json', read(ROOT / 'docs/experiment_retrospective_20261025.json'))
    dependencies = [Path(__file__), Path(prior.__file__), Path(previous.__file__), Path(base.__file__), Path(train.__file__),
                    Path(base.render.__file__), Path(train.models.__file__), Path(train.old.__file__), Path(train.old.base.previous.__file__)]
    protocol = dict(created_utc=base.now(), sources=p['sources'], selections=selections,
                    scripts={str(f): sha(f) for f in dependencies},
                    **{name + '_sha256': sha(OUT / (name + '.json')) for name in ('plan', 'input_manifest', 'reference_manifest')})
    write('protocol.json', protocol); store('protocol.sha256', sha(OUT / 'protocol.json').encode('ascii'))
    write('preflight.json', dict(status='passed', errors=errors, input_pairs=48, main_pixels_unchanged=True,
                                 old_masks_verified=96, scope_source_verified=True, free_bytes=shutil.disk_usage(ROOT).free))
    print('PREPARED: 48 pairs; 96 new predictions +8 original smoke; zero training/downloads', flush=True)


def frozen():
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text()
    for name in ('plan', 'input_manifest', 'reference_manifest'):
        assert sha(OUT / (name + '.json')) == p[name + '_sha256']
    for f, h in p['scripts'].items():
        assert sha(f) == h, f
    for f, h in read(OUT / 'reference_manifest.json').items():
        assert sha(f) == h, f
    train.frozen()
    return p


def measure(x, v, mask):
    main, axis = v['main'], v['axis']
    repaired = base.repair(x, mask)
    near = prior.near_axis(mask, main, axis)
    track_stats = []
    for ident in range(1, 5):
        area = main & (v['geometry']['instances'] == ident)
        axis_area = axis & area
        track_stats.append(dict(instance=ident, main_pixels=int(area.sum()), axis_pixels=int(axis_area.sum()),
                                main_tp=int((mask & area).sum()), axis_exact=int((mask & axis_area).sum()),
                                axis_radius1=int((near & axis_area).sum())))
    return dict(main_pixels=int(main.sum()), axis_pixels=int(axis.sum()), main_tp=int((mask & main).sum()),
                axis_exact=int((mask & axis).sum()), axis_radius1=int(near.sum()),
                selected_pixels=int(mask.sum()), selected_regions={k: int((mask & a).sum()) for k, a in v['regions'].items()},
                mask_digest=digest(mask), repair_digest=digest(repaired), tracks=track_stats,
                repair=base.regional(base.error_map(repaired, v['clean']), v['regions']))


def run():
    import torch
    p = frozen(); train.old.configure()
    assert not (OUT / 'run_started.json').exists(), 'No implicit rerun of frozen inference'
    manifest = read(OUT / 'input_manifest.json'); plan = read(OUT / 'plan.json')
    original = {r['case']['id']: r for r in read(PARENT / 'records.json')}
    models = {arm: train.old.base.previous.load_model(PARENT / arm / 'endpoint.pt').eval().requires_grad_(False) for arm in ARMS}
    write('run_started.json', dict(utc=base.now(), protocol_sha256=sha(OUT / 'protocol.json'), device=torch.cuda.get_device_name(),
                                   parameters={a: sum(t.numel() for t in m.parameters()) for a, m in models.items()},
                                   torch_version=torch.__version__, downloads=0, training_updates=0))
    start = time.perf_counter(); smoke_results = []; records = []
    def predict(arm, x):
        score = models[arm](train.models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy()
        assert score.dtype == np.float32 and np.isfinite(score).all()
        return score >= p['selections'][arm]['threshold']
    with torch.inference_mode():
        for item in manifest:
            c = item['case']
            if c['id'] not in plan['inference']['smoke_case_ids']:
                continue
            v = pair(c, p); assert signatures(v) == item['signatures']
            with np.load(PARENT / 'masks' / (c['id'] + '.npz')) as z:
                for arm in ARMS:
                    mask = predict(arm, v['original'])
                    assert np.array_equal(mask, z[arm + '_selected']), ('original mask reproduction failed', c['id'], arm)
                    smoke_results.append(dict(id=c['id'], arm=arm, mask_digest=digest(mask), exact=True))
        assert len(smoke_results) == 8
        write('smoke_verification.json', dict(status='passed', results=smoke_results))
        for index, item in enumerate(manifest, 1):
            c = item['case']; v = pair(c, p); assert signatures(v) == item['signatures']
            new_masks = {}; arms = {}
            with np.load(PARENT / 'masks' / (c['id'] + '.npz')) as z:
                for arm in ARMS:
                    old_mask = z[arm + '_selected']
                    new_mask = predict(arm, v['shoulder_removed']); new_masks[arm] = new_mask
                    a = measure(v['original'], v, old_mask)
                    ref = original[c['id']]['variants'][arm]['selected']
                    assert a['mask_digest'] == ref['mask_digest'] and a['repair_digest'] == ref['repair_digest']
                    b = measure(v['shoulder_removed'], v, new_mask)
                    arms[arm] = dict(original=a, shoulder_removed=b,
                                     main_events={k: int(a.sum()) for k, a in prior.events(old_mask, new_mask, v['main']).items()})
            data = io.BytesIO(); np.savez_compressed(data, **new_masks)
            f = 'masks/' + c['id'] + '.npz'; store(f, data.getvalue())
            records.append(dict(case=c, signatures=item['signatures'], arms=arms, mask_file_sha256=sha(OUT / f),
                                inputs={cond: base.regional(base.error_map(v[cond], v['clean']), v['regions']) for cond in CONDITIONS}))
            if index % 12 == 0:
                print('PAIRED INFERENCE', index, '/48', flush=True)
    write('records.json', records)
    write('execution.json', dict(status='complete', new_condition_forwards=96, original_smoke_forwards=8,
                                reused_original_masks=96, original_repairs_replayed=96, new_repairs=96,
                                seconds=time.perf_counter()-start, training_updates=0, downloads=0, float_scores_saved=False))
    del models; gc.collect(); torch.cuda.empty_cache()
    print('COMPLETE: 48 paired cases, 2 frozen detectors', flush=True)


def aggregate(rows, arm):
    sources = sorted({r['case']['source_id'] for r in rows})
    totals = {}
    for cond in CONDITIONS:
        per_source = []
        for sid in sources:
            values = [r['arms'][arm][cond] for r in rows if r['case']['source_id'] == sid]
            num = lambda k: sum(v[k] for v in values)
            per_source.append(dict(main_recall=num('main_tp')/num('main_pixels'),
                                   axis_exact_recall=num('axis_exact')/num('axis_pixels'),
                                   axis_radius1_recall=num('axis_radius1')/num('axis_pixels')))
        values = [r['arms'][arm][cond] for r in rows]
        totals[cond] = dict(**{k: float(np.mean([v[k] for v in per_source])) for k in per_source[0]},
                            zero_main_tp_tracks=sum(t['main_tp'] == 0 for v in values for t in v['tracks']),
                            selected_outside_pixels=sum(v['selected_regions']['unchanged_outside'] for v in values),
                            selected_shoulder_pixels=sum(v['selected_regions']['removed_shoulder'] for v in values),
                            repair={k: float(np.mean([v['repair'][k] for v in values])) for k in values[0]['repair'] if k.endswith('contribution') or k == 'whole_mse'},
                            input_mse=float(np.mean([r['inputs'][cond]['whole_mse'] for r in rows])),
                            worse_than_input=sum(r['arms'][arm][cond]['repair']['whole_mse'] > r['inputs'][cond]['whole_mse']+1e-12 for r in rows))
    gains = {k: totals['shoulder_removed'][k]-totals['original'][k] for k in ('main_recall','axis_exact_recall','axis_radius1_recall')}
    return dict(cases=len(rows), sources=len(sources), **totals, gains=gains)


def summarize():
    frozen(); rows = read(OUT / 'records.json')
    assert len(rows) == 48
    sources = sorted({r['case']['source_id'] for r in rows})
    result = dict(overall={arm: aggregate(rows, arm) for arm in ARMS})
    for label, key in [('by_source', 'source_id'), ('by_width', 'width'), ('by_polarity', 'polarity'), ('by_group', 'group')]:
        result[label] = {str(value): {arm: aggregate([r for r in rows if r['case'][key] == value], arm) for arm in ARMS}
                         for value in sorted({r['case'][key] for r in rows})}
    draws = np.random.default_rng(2026102601).integers(0, len(sources), size=(5000, len(sources)))
    result['uncertainty'] = {}
    for arm in ARMS:
        delta = np.array([result['by_source'][sid][arm]['gains']['axis_radius1_recall'] for sid in sources])
        result['uncertainty'][arm] = dict(source_gains=dict(zip(sources, delta.tolist())),
            improving_sources=int((delta > 0).sum()), worsening_sources=int((delta < 0).sum()), unchanged_sources=int((delta == 0).sum()),
            source_bootstrap_95ci=np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist())
    large = all(result['overall'][a]['gains']['axis_radius1_recall'] >= .05 and result['uncertainty'][a]['improving_sources'] >= 8
                and all(result['by_width'][str(w)][a]['gains']['axis_radius1_recall'] > 0 for w in (1, 2)) for a in ARMS)
    little = all(result['overall'][a]['gains']['axis_radius1_recall'] < .01 for a in ARMS) and all(
        result['by_width'][str(w)][a]['gains']['axis_radius1_recall'] < .05 for a in ARMS for w in (1, 2))
    outcome = 'large_recovery' if large else 'little_or_negative_recovery' if little else 'mixed'
    write('analysis.json', result)
    write('decision.json', dict(outcome=outcome, frozen_rules_applied=True,
        diagnostic_only=True, product_default_changed=False, training_authorized_by_result=False,
        old_pilot_verdict='unchanged: primary improved but R2 recall and control repair guards failed',
        action=dict(large_recovery='先核查独立训练来源的外观覆盖；另做必要性评估，不自动训练。',
                    little_or_negative_recovery='停止“旁带妨碍主带检测”的支线，不为该假设增加训练或调参。',
                    mixed='保留来源/宽度依赖，不能宣称普遍恢复；先核查是否有值得推进的具体问题。')[outcome]))
    print(json.dumps(dict(outcome=outcome, gains={a:result['overall'][a]['gains'] for a in ARMS}, uncertainty=result['uncertainty']),ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'run', 'summarize'])
    globals()[parser.parse_args().action]()
