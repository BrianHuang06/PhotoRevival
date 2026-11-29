"""Frozen, streaming R1/R2 development evaluation with a 200 MB disk cap.

Only existing endpoints are loaded. No optimizer, training, downloads or historical
54-source scoring. Full inputs/scores are saved for four predeclared cases only.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.diagnostics.experiment_preflight import check
from scripts.training import scratch_research_renderers as render
from scripts.training import scratch_matched_renderer as matched_render

OUT = ROOT / 'artifacts/evaluations/segformer_cross_renderer_development_20261025'
PRIOR = ROOT / 'artifacts/evaluations/segformer_retention_feasibility_20261025'
MATCHED = ROOT / 'artifacts/evaluations/segformer_geometry_matched_rendering_20261025'
RESEARCH = ROOT / 'artifacts/evaluations/segformer_render_boundary_comparison_20261025'
NATIVE = ROOT / 'artifacts/evaluations/segformer_original_pixel_crops_20261024'
ARMS = {'frozen': RESEARCH / 'frozen', 'control': RESEARCH / 'control_s1', 'matched': MATCHED / 'matched_s1'}
CAP = 200_000_000
RESERVE = 10 * 2**30
SIZE = 512 * 512


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def disk_bytes():
    return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) if OUT.exists() else 0


def store(name, payload):
    path = OUT / name
    assert not path.exists(), f'Preserve prior output: {path}'
    assert disk_bytes() + len(payload) < CAP
    assert shutil.disk_usage(ROOT).free - len(payload) > RESERVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def write(name, value):
    store(name, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def image(path, mode='RGB'):
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def trace_eval_lines(clean, seed, group):
    """Trace the old single-class evaluation generator; exact replay is mandatory."""
    rng = np.random.default_rng(seed)
    h, w = clean.shape[:2]
    damaged = clean.astype(np.float32).copy()
    support = np.zeros((h, w), bool)
    strokes = []
    for index in range(3):
        kind, polarity = group.split('_')
        bright = polarity == 'bright'
        widths = [4, 6] if kind == 'thick' else [1, 2]
        opacity = rng.uniform(.08, .35) if kind == 'weak' else rng.uniform(.55, .95)
        center = rng.uniform(.15, .85, 2) * [w, h]
        angle = rng.uniform(0, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        cross = np.array([-direction[1], direction[0]])
        length = rng.uniform(.55, .95) * min(h, w)
        bend = 0 if index % 3 == 0 else rng.uniform(-.1, .1) * min(h, w)
        points = [tuple(center + t * length * direction + bend * np.sin((t + .5) * np.pi) * cross)
                  for t in np.linspace(-.5, .5, 41)]
        layer = Image.new('L', (w, h))
        width = int(rng.choice(widths))
        ImageDraw.Draw(layer).line(points, fill=255, width=width, joint='curve')
        selected = np.asarray(layer) > 0
        support |= selected
        alpha = selected.astype(np.float32) * opacity
        color = int(rng.integers(220, 251) if bright else rng.integers(5, 36))
        damaged = damaged * (1 - alpha[:, :, None]) + color * alpha[:, :, None]
        strokes.append({'points': points, 'width': width, 'bright': bright})
    damaged = np.rint(damaged).clip(0, 255).astype(np.uint8)
    truth, invisible = render.labels(clean, damaged, support)
    return damaged, truth, invisible, strokes


def generate(case, clean, original_cases):
    if case['dataset'] == 'r1_matched':
        row = original_cases[case['r0_id']]
        if row['group'].split('_')[0] in ('short', 'broken', 'faint'):
            job = dict(seed=row['seed'], group=row['group'], rotate=0, flip=False, control=False)
            r0, truth, invisible, strokes, _ = render.trace_r0(clean, job)
        else:
            r0, truth, invisible, strokes = trace_eval_lines(clean, row['seed'], row['group'])
        # The tracer must agree with all three frozen R0 arrays on every use.
        assert np.array_equal(r0, image(row['files']['input']['path']))
        assert np.array_equal(truth, image(row['files']['truth']['path'], 'L') > 0)
        assert np.array_equal(invisible, image(row['files']['ignore']['path'], 'L') > 0)
        x, audit = matched_render.matched_r1(clean, r0, truth, strokes)
        assert np.array_equal(x[~truth], r0[~truth])
        metadata = {k: v for k, v in audit.items() if k != 'polarity_magnitude_histogram'}
        metadata['histogram_sha256'] = hashlib.sha256(json.dumps(audit['polarity_magnitude_histogram'], sort_keys=True).encode()).hexdigest()
        instances = None
    else:
        x, truth, invisible, instances = render.withheld_r2(clean, case['source_id'], case['width'], case['delta'], case['polarity'])
        metadata = {'instance_visible_pixels': {str(i): int((truth & (instances == i)).sum()) for i in range(1, 5)}}
    return x, truth, invisible, instances, metadata


def region_masks(truth, invisible, native):
    support = truth | invisible
    return {'visible': truth, 'subvisible': invisible, 'native_ignore': native & ~support,
            'outside': ~support & ~native}


def validate_input(x, clean, truth, invisible, native):
    diff = np.abs(x.astype(np.int16) - clean.astype(np.int16)).max(2)
    assert x.dtype == np.uint8 and x.shape == (512, 512, 3)
    assert np.array_equal(truth, diff >= 3) and not (truth & invisible).any()
    assert np.array_equal(x[~(truth | invisible)], clean[~(truth | invisible)])
    regions = region_masks(truth, invisible, native)
    assert np.all(sum(v.astype(np.uint8) for v in regions.values()) == 1)
    return regions


def prepare():
    assert not OUT.exists(), 'Use a new output directory'
    parent = read(MATCHED / 'protocol.json')
    previous = read(PRIOR / 'protocol.json')
    sources = {r['source_id']: r for r in read(NATIVE / 'sources.json')['rows'] if r['split'] == 'development'}
    original = {r['id']: r for r in parent['evaluation']['development']}
    assert set(sources) == set(previous['sources']) and len(sources) == 12
    split_sets = {}
    pools = {'train': parent['train'], 'selection': list(sources.values()), 'regression': parent['evaluation']['confirmation']}
    for field in ('source_id', 'content_group', 'clean_sha256'):
        sets = {k: {r[field] for r in rows} for k, rows in pools.items()}
        assert not sets['train'] & sets['selection'] and not sets['train'] & sets['regression'] and not sets['selection'] & sets['regression']
        split_sets[field] = {k: len(v) for k, v in sets.items()}
    first, second = sorted(sources)[:2]
    examples = [f'r1_matched__{first}_faint_dark', f'r1_matched__{second}_broken_bright',
                f'r2_withheld__{first}_w1_d6_bright', f'r2_withheld__{second}_w2_d24_dark']
    selections = read(RESEARCH / 'frozen_selections.json')
    chosen = {'frozen': selections['frozen'], 'control': selections['control_s1'],
              'matched': read(MATCHED / 'frozen_selections.json')['matched_s1']}
    checkpoints = {a: {'path': str(folder / 'endpoint.pt'), 'sha256': chosen[a]['checkpoint_sha256'], 'threshold': chosen[a]['threshold']} for a, folder in ARMS.items()}
    for row in checkpoints.values():
        assert sha(row['path']) == row['sha256']
    parent_hashes = {path: sha(path) for path in parent['scripts']}
    assert parent_hashes == parent['scripts']
    plan = {'schema': 'scratch-experiment-plan-v1', 'id': 'cross_renderer_development_20261025', 'stage': 'diagnostic',
        'question': '匹配多绘制在12开发来源的R1/R2是否保留有意义的检出收益，支持外新增响应是否是可单独约束的修复代价？',
        'decision_if_supported': '保留跨绘制收益证据；只有支持外定向干预显示足够修复价值时才另登记一个同预算负样本加权小试。本轮不训练。',
        'decision_if_rejected': '关闭当前支持外加权训练计划；保留模型/已有证据，不追调阈值或系数。',
        'hypothesis_evidence': [str((PRIOR / f).relative_to(ROOT)) for f in ('decision.json', 'analysis.json', 'supplementary_analysis.json')],
        'pipeline': 'detect_then_repair', 'repair_control': 'Telea radius 3', 'new_real_annotations': False,
        'teacher_is_ground_truth': False, 'historical54_role': 'regression_only',
        'source_lineage_check': '校验12原文件hash与原生裁块逐像素一致；来源/内容分组/底图hash三重隔离；R1逐例精确重放旧R0；新输入hash在推理前冻结。',
        'label_semantics': 'truth=maxRGB差>=3；完整绘制support含低可见区；已有native-ignore另列；支持外不是人证正常。',
        'sources': {k: sorted({r['source_id'] for r in rows}) for k, rows in pools.items()},
        'sources_verified_against_manifest': True, 'run_count': 0, 'runs': [], 'total_updates': 0,
        'cache_inputs': [str(NATIVE.relative_to(ROOT) / 'inputs/development'), str(PRIOR.relative_to(ROOT) / 'records.json')] + [str(f.relative_to(ROOT) / 'endpoint.pt') for f in ARMS.values()],
        'resources': {'estimated_new_bytes': 40_000_000, 'max_new_bytes': CAP, 'minimum_free_bytes': RESERVE,
            'cache_retention': '流式生成；保存288输入hash和指标；仅4固定例图×3模型完整float32分数与4输入；复用R0/底图缓存，不下载。'},
        'overwrite_historical_outputs': False,
        'stop_conditions': ['任何来源/输入/模型hash或标签语义不符则停止', '新增输出达到200000000字节或剩余空间低于10GiB则停止',
            'R0冒烟重放误差>1e-6或既定阈值mask变化则停止', '结果只决定后续研究资格，不启动训练或修改产品默认',
            '不根据本轮结果改阈值/绘制参数；不重评54来源'],
        'inference_calls_expected': 870, 'training_updates': 0,
        'decision_gates': {
            'cross_renderer_gain': {'r2_macro_recall_min_gain_pp': 3., 'r2_precision_max_loss_pp': 1., 'r2_positive_sources_min': 8,
                'rationale': '新设开发筛选门槛：要求超过微小波动、覆盖至少2/3来源，且不能主要靠精确率下降换召回；不宣称显著性。'},
            'outside_weighting_opportunity': {'r2_remove_new_outside_min_whole_mse_reduction_percent': 5.,
                'r1_remove_new_outside_max_whole_mse_regression_percent': 1.,
                'rationale': '仅诊断支持外候选方向；R0前轮约6%可解释干预收益，要求R2也有约5%的整图修复价值，并避免R1明显变差。不是对真实训练收益的承诺。'},
            'promotion': 'never in this diagnostic; even a diagnostic pass requires separately frozen matched pilot and repair guardrails'},
    }
    errors = check(plan); assert not errors, errors
    OUT.mkdir(parents=True)
    write('plan.json', plan)
    script_files = [Path(__file__), Path(render.__file__), Path(matched_render.__file__), ROOT / 'scripts/diagnostics/experiment_preflight.py',
        ROOT / 'src/photo_revival/line_method_models.py', ROOT / 'src/photo_revival/detector_zoo_models.py']
    protocol = {'schema': 'cross-renderer-development-v1', 'created_utc': now(), 'plan_sha256': sha(OUT / 'plan.json'),
        'parent_protocol_sha256': sha(MATCHED / 'protocol.json'), 'previous_diagnostic_protocol_sha256': sha(PRIOR / 'protocol.json'),
        'checkpoints': checkpoints, 'scripts': {str(path): sha(path) for path in script_files}, 'parent_script_hashes': parent_hashes,
        'sources': sources, 'split_checks': split_sets, 'datasets': {'r1_matched': 144, 'r2_withheld': 144},
        'r1_rule': '同一R0开发病例的完整几何/可见标签/不可见support；按旧matched_r1重分配对比强度，保持各笔画极性强度多重集；非注入和低可见像素不变。',
        'r2_rule': '既有withheld_r2；宽度1/2×峰值6/12/24×明暗；source_id驱动原seed_for，四轨迹两断续，无训练使用。',
        'r2_seeds': {sid: render.seed_for('withheld:' + sid) for sid in sources},
        'examples': examples, 'smoke_r0_ids': [first + '_control', first + '_thin_bright'], 'strict_fp32': True,
        'common_threshold': .39, 'common_threshold_scope': 'detection only, no repair rerun and no threshold selection',
        'repair': 'Telea radius3, uint8 RGB, writeback only on predicted mask; MSE vs pre-injection native base',
        'regions': 'visible, subvisible support, native ignore outside support, remaining outside; disjoint exhaustive',
        'diagnostic_interventions': ['matched mask removing newly selected eligible outside pixels relative to same-budget control', 'matched mask removing all eligible outside pixels'],
        'intervention_limit': 'Uses known synthetic support, never deployment, a learned gain, or a strict upper bound; TP masks unchanged but Telea neighborhoods may change.',
        'distance_bins': [[0, 2], [2, 8], [8, None]], 'aggregation': 'recall pooled within source then source mean; precision pooled pixels; case-mean MSE; source directions not independent model repetitions',
        'old_reference_paths': {name: {'path': str(PRIOR / name), 'sha256': sha(PRIOR / name)} for name in ('records.json', 'analysis.json', 'verification.json')},
        'model_config': {'path': str(ROOT / 'models/weights/segformer_mit_b0_imagenet/config.json'), 'sha256': sha(ROOT / 'models/weights/segformer_mit_b0_imagenet/config.json')},
        'training_runs': 0, 'new_real_annotations': 0, 'historical54_scored': False,
        'limits': ['Same12 reused development sources; not a new blind test.', 'Only first predeclared training order, not independent seeds.', 'Exact synthetic injection labels do not certify original background as damage-free.']}
    write('protocol.json', protocol); store('protocol.sha256', sha(OUT / 'protocol.json').encode('ascii'))
    write('iteration_before_experiment.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    files = {}
    for source in sources.values():
        for prefix in ('clean', 'original', 'ignore'):
            path = source[prefix + '_path']; files[path] = sha(path)
            assert files[path] == source[prefix + '_sha256']
        clean = image(source['clean_path']); full = image(source['original_path'])
        x0, y0, x1, y1 = source['native_crop_box']
        assert np.array_equal(clean, full[y0:y1, x0:x1])
    for row in original.values():
        for value in row['files'].values():
            assert sha(value['path']) == value['sha256']
            files[value['path']] = value['sha256']
    cases = []
    for row in sorted(original.values(), key=lambda r: r['id']):
        if not row['control']:
            cases.append({'id': 'r1_matched__' + row['id'], 'r0_id': row['id'], 'source_id': row['source_id'],
                'dataset': 'r1_matched', 'group': row['group'], 'seed': row['seed']})
    for sid in sorted(sources):
        for width in (1, 2):
            for delta in (6, 12, 24):
                for polarity in ('bright', 'dark'):
                    group = f'w{width}_d{delta}_{polarity}'
                    cases.append({'id': 'r2_withheld__' + sid + '_' + group, 'source_id': sid, 'dataset': 'r2_withheld',
                        'group': group, 'width': width, 'delta': delta, 'polarity': polarity, 'seed': render.seed_for('withheld:' + sid)})
    assert len(cases) == 288
    tick = time.perf_counter()
    for index, case in enumerate(cases, 1):
        source = sources[case['source_id']]; clean = image(source['clean_path'])
        native = image(source['ignore_path'], 'L') > 0
        x, truth, invisible, instances, extra = generate(case, clean, original)
        regions = validate_input(x, clean, truth, invisible, native)
        case.update({'image_digest': digest(x), 'truth_digest': digest(truth), 'invisible_digest': digest(invisible),
                     'region_pixels': {k: int(m.sum()) for k, m in regions.items()}, 'renderer_audit': extra})
        if instances is not None: case['instance_digest'] = digest(instances)
        if index % 48 == 0: print('INPUT FREEZE', index, '/288', round(time.perf_counter() - tick, 1), 's', flush=True)
    write('input_manifest.json', cases); store('input_manifest.sha256', sha(OUT / 'input_manifest.json').encode('ascii'))
    write('source_file_manifest.json', files)
    write('preflight.json', {'status': 'passed', 'errors': errors, 'generator_numeric_checks': matched_render.numeric_checks(),
        'input_cases_frozen_before_model_load': 288, 'r0_exact_trace_replays': 144, 'native_source_crops_exact': 12,
        'plan_sha256': sha(OUT / 'plan.json'), 'protocol_sha256': sha(OUT / 'protocol.json'), 'input_manifest_sha256': sha(OUT / 'input_manifest.json'),
        'new_bytes': disk_bytes(), 'minimum_free_bytes': RESERVE, 'free_bytes': shutil.disk_usage(ROOT).free})
    print('PREPARED: 288 new cases, 3 existing models, 200000000 byte cap, no training', flush=True)


def counts(mask, truth, ignore):
    return {'tp': int((mask & truth).sum()), 'fp': int((mask & ~truth & ~ignore).sum()),
            'fn': int((~mask & truth).sum()), 'tn': int((~mask & ~truth & ~ignore).sum())}


def repair(x, mask):
    result = cv2.inpaint(x, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA) if mask.any() else x.copy()
    result[~mask] = x[~mask]
    assert np.array_equal(result[~mask], x[~mask])
    return result


def error_map(x, clean):
    return np.square(x.astype(np.float64) - clean.astype(np.float64)).mean(2)


def regional(error, regions):
    result = {'whole_mse': float(error.mean())}
    for name, mask in regions.items():
        result[name + '_contribution'] = float(error[mask].sum() / SIZE)
        result[name + '_mse'] = float(error[mask].mean()) if mask.any() else None
    assert abs(sum(result[k + '_contribution'] for k in regions) - result['whole_mse']) < 1e-10
    return result


def overlay(x, mask, color):
    result = x.copy()
    result[mask] = np.rint(.4 * result[mask] + .6 * np.array(color)).astype(np.uint8)
    return result


def example(case, x, clean, truth, invisible, scores, masks, repairs, regions):
    panels = [('合成前底图', clean), ('跨绘制输入', x), ('绿：可见注入标签', overlay(x, truth, (20, 225, 90))),
        ('红：相对同预算对照的支持外新增', overlay(x, masks['matched'] & ~masks['control'] & regions['outside'], (245, 65, 55))),
        ('冻结原生基线 → Telea', repairs['frozen']), ('同预算常规续训 → Telea', repairs['control']),
        ('几何匹配多绘制 → Telea', repairs['matched']), ('仅诊断：删除支持外新增 → Telea', repairs['remove_new_outside'])]
    canvas = Image.new('RGB', (2048, 1088), (24, 29, 28)); draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    for index, (label, data) in enumerate(panels):
        left, top = index % 4 * 512, index // 4 * 544
        draw.text((left + 8, top + 6), label, font=font, fill='white')
        canvas.paste(Image.fromarray(data), (left, top + 32))
    stream = io.BytesIO(); canvas.save(stream, format='PNG'); store('examples/' + case['id'] + '.png', stream.getvalue())
    stream = io.BytesIO(); np.savez_compressed(stream, image=x, truth=truth, invisible=invisible, clean=clean,
                                             **{a + '_score': score for a, score in scores.items()})
    store('examples/' + case['id'] + '.npz', stream.getvalue())


def evaluate():
    assert not (OUT / 'records.json').exists() and not (OUT / 'inference_started.json').exists(), 'Preserve prior attempt'
    protocol = read(OUT / 'protocol.json'); plan = read(OUT / 'plan.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text()
    assert sha(OUT / 'plan.json') == protocol['plan_sha256']
    assert not check(plan)
    for path, expected in protocol['scripts'].items(): assert sha(path) == expected, path
    for path, expected in read(OUT / 'source_file_manifest.json').items(): assert sha(path) == expected, path
    for item in protocol['old_reference_paths'].values(): assert sha(item['path']) == item['sha256']
    assert sha(protocol['model_config']['path']) == protocol['model_config']['sha256']
    assert sha(MATCHED / 'protocol.json') == protocol['parent_protocol_sha256']
    assert sha(OUT / 'input_manifest.json') == (OUT / 'input_manifest.sha256').read_text()
    cases = read(OUT / 'input_manifest.json')
    original = {r['id']: r for r in read(MATCHED / 'protocol.json')['evaluation']['development']}
    # Model builders only read local config and the verified endpoint state_dict.
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from photo_revival import detector_zoo_models as models
    torch.set_num_threads(4); cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    nets = {}; thresholds = {}; base_masks = {}; smoke = []; inference_calls = 0
    write('inference_started.json', {'created_utc': now(), 'script_sha256': sha(__file__), 'input_manifest_sha256': sha(OUT / 'input_manifest.json'),
        'device': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__,
        'fp32': True, 'tf32': False, 'training': False, 'expected_calls': 870})
    for arm, info in protocol['checkpoints'].items():
        assert sha(info['path']) == info['sha256']
        net = models.build('segformer_b0', pretrained=False)
        net.load_state_dict(torch.load(info['path'], map_location='cpu', weights_only=True)['state_dict'], strict=True)
        nets[arm] = net.to('cuda').float().eval().requires_grad_(False)
        assert sum(p.numel() for p in net.parameters()) == 3449569
        assert not any(p.requires_grad for p in net.parameters())
        thresholds[arm] = info['threshold']; base_masks[arm] = {}
        old_records = {r['id']: r for r in read(ARMS[arm] / 'development/records.json')}
        for sid in protocol['sources']:
            ident = sid + '_control'; path = ARMS[arm] / 'development/scores' / (ident + '.npz')
            assert sha(path) == old_records[ident]['score_sha256']
            with np.load(path, allow_pickle=False) as z: base_masks[arm][sid] = z['score'] >= thresholds[arm]
        for ident in protocol['smoke_r0_ids']:
            x = image(original[ident]['files']['input']['path'])
            with torch.inference_mode(): score = net(models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy()
            inference_calls += 1
            path = ARMS[arm] / 'development/scores' / (ident + '.npz')
            assert sha(path) == old_records[ident]['score_sha256']
            with np.load(path, allow_pickle=False) as z: cached = z['score']
            maximum = float(np.max(np.abs(score - cached)))
            assert maximum <= 1e-6 and np.array_equal(score >= thresholds[arm], cached >= thresholds[arm])
            smoke.append({'arm': arm, 'id': ident, 'max_abs_score_error': maximum, 'same_selected_mask': True})
    write('smoke_verification.json', smoke)
    records = []; start = time.perf_counter()
    for index, case in enumerate(cases, 1):
        source = protocol['sources'][case['source_id']]
        clean = image(source['clean_path']); native = image(source['ignore_path'], 'L') > 0
        x, truth, invisible, instances, _ = generate(case, clean, original)
        assert (digest(x), digest(truth), digest(invisible)) == (case['image_digest'], case['truth_digest'], case['invisible_digest'])
        if instances is not None: assert digest(instances) == case['instance_digest']
        regions = validate_input(x, clean, truth, invisible, native)
        valid_ignore = invisible | (native & ~truth)
        scores = {}
        with torch.inference_mode():
            tensor = models.tensor(x, 'cuda')
            for arm, net in nets.items():
                score = net(tensor).sigmoid()[0, 0].cpu().numpy()
                inference_calls += 1
                assert score.shape == (512, 512) and score.dtype == np.float32 and np.isfinite(score).all() and score.min() >= 0 and score.max() <= 1
                scores[arm] = score
        masks = {a: s >= thresholds[a] for a, s in scores.items()}
        repairs = {a: repair(x, m) for a, m in masks.items()}
        errors = {a: error_map(im, clean) for a, im in repairs.items()}
        row = {k: case[k] for k in ('id', 'source_id', 'dataset', 'group')}
        row['region_pixels'] = case['region_pixels']; row['input_repair'] = regional(error_map(x, clean), regions)
        row['arms'] = {}
        for arm, score in scores.items():
            row['arms'][arm] = {'counts': counts(masks[arm], truth, valid_ignore),
                'fixed039_counts': counts(score >= .39, truth, valid_ignore), 'repair': regional(errors[arm], regions),
                'score_digest': digest(score), 'mask_digest': digest(masks[arm]), 'repair_digest': digest(repairs[arm]),
                'base_selected_outside_pixels': int((base_masks[arm][case['source_id']] & regions['outside']).sum())}
        distance = cv2.distanceTransform((~(truth | invisible)).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        row['comparisons'] = {}
        for ref in ('frozen', 'control'):
            new = masks['matched'] & ~masks[ref]; lost = masks[ref] & ~masks['matched']
            extra = new & regions['outside']; delta = errors['matched'] - errors[ref]
            bins = {}
            for name, lo, hi in [('within2', 0, 2), ('over2_to8', 2, 8), ('over8', 8, float('inf'))]:
                region = extra & (distance > lo) & (distance <= hi)
                bins[name] = {'pixels': int(region.sum()), 'whole_mse_contribution': float(delta[region].sum() / SIZE)}
            row['comparisons'][ref] = {'new_by_region': {k: int((new & m).sum()) for k, m in regions.items()},
                'lost_by_region': {k: int((lost & m).sum()) for k, m in regions.items()},
                'outside_extra_only_on_injected': int((extra & ~base_masks['matched'][case['source_id']]).sum()),
                'new_outside_distance_bins': bins,
                'outside_delta': {'new': float(delta[extra].sum() / SIZE),
                    'both': float(delta[regions['outside'] & masks['matched'] & masks[ref]].sum() / SIZE),
                    'lost': float(delta[regions['outside'] & lost].sum() / SIZE)}}
            assert abs(sum(row['comparisons'][ref]['outside_delta'].values()) - float(delta[regions['outside']].sum() / SIZE)) < 1e-10
        for label, mask in [('remove_new_outside', masks['matched'] & ~(regions['outside'] & ~masks['control'])),
                            ('remove_all_outside', masks['matched'] & ~regions['outside'])]:
            assert np.array_equal(mask[~regions['outside']], masks['matched'][~regions['outside']])
            result = repair(x, mask); repairs[label] = result
            row[label] = {'counts': counts(mask, truth, valid_ignore), 'repair': regional(error_map(result, clean), regions), 'mask_digest': digest(mask)}
            assert row[label]['counts']['tp'] == row['arms']['matched']['counts']['tp']
        if case['id'] in protocol['examples']:
            example(case, x, clean, truth, invisible, scores, masks, repairs, regions)
        records.append(row)
        assert disk_bytes() < CAP and shutil.disk_usage(ROOT).free > RESERVE
        if index % 24 == 0:
            # Durable incremental records only; no full scores or copied models.
            write(f'progress/records_{index:03}.json', records[-24:])
            print('EVAL', index, '/288', round(time.perf_counter() - start, 1), 's', 'disk_MB', round(disk_bytes() / 1e6, 2), flush=True)
    assert inference_calls == 870
    write('records.json', records)
    write('execution_verification.json', {'status': 'passed', 'completed_utc': now(), 'cases': len(records), 'sources': 12,
        'inference_calls': inference_calls, 'new_case_inference_calls': 864, 'cached_r0_smoke_calls': 6,
        'training_updates': 0, 'new_real_annotations': 0, 'historical54_scored': False, 'downloads': 0,
        'fixed_examples': protocol['examples'], 'saved_score_arrays': 12, 'max_new_bytes': CAP, 'new_bytes_before_verification': disk_bytes(),
        'all_input_replay_hashes_match': True, 'all_interventions_preserve_injected_mask': True,
        'model_parameters_each': 3449569, 'seconds_excluding_model_load_and_smoke': time.perf_counter() - start,
        'protocol_sha256': sha(OUT / 'protocol.json'), 'input_manifest_sha256': sha(OUT / 'input_manifest.json'),
        'records_sha256': sha(OUT / 'records.json'), 'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated()})
    print('EVALUATION COMPLETE; no training', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'evaluate'])
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else evaluate)()
