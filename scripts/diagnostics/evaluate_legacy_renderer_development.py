"""Add the frozen original multi-renderer to the existing R0/R1/R2 comparison.

No training or threshold search. Reuse all comparator metrics and legacy R0
scores, regenerate exact frozen R1/R2 inputs, and retain only four score maps.
"""
from __future__ import annotations
import argparse
import io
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
from scripts.diagnostics import evaluate_cross_renderer_development as base
from scripts.diagnostics.experiment_preflight import check

OUT = ROOT / 'artifacts/evaluations/segformer_legacy_renderer_development_20261025'
LEGACY = base.RESEARCH / 'multi_renderer_s1'
CAP = 50_000_000
RESERVE = 10 * 2**30
read, sha, digest, now = base.read, base.sha, base.digest, base.now


def size():
    return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) if OUT.exists() else 0


def store(name, payload):
    path = OUT / name
    assert not path.exists(), f'Preserve existing file: {path}'
    assert size() + len(payload) < CAP and shutil.disk_usage(ROOT).free - len(payload) > RESERVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def write(name, obj):
    import json
    store(name, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def prepare():
    assert not OUT.exists(), 'Use a fresh directory'
    parent = read(base.OUT / 'protocol.json')
    assert sha(base.OUT / 'protocol.json') == (base.OUT / 'protocol.sha256').read_text()
    assert sha(base.OUT / 'input_manifest.json') == (base.OUT / 'input_manifest.sha256').read_text()
    for path, expected in parent['scripts'].items():
        assert sha(path) == expected, path
    for path, expected in read(base.OUT / 'source_file_manifest.json').items():
        assert sha(path) == expected, path
    old = read(base.RESEARCH / 'frozen_selections.json')['multi_renderer_s1']
    assert old['threshold'] == .92
    assert sha(LEGACY / 'endpoint.pt') == old['checkpoint_sha256']
    assert sha(LEGACY / 'development/records.json') == old['records_sha256']
    old_rows = read(LEGACY / 'development/records.json')
    old_protocol = read(base.RESEARCH / 'protocol.json')
    geo = read(base.MATCHED / 'protocol.json')
    for role in ('development', 'confirmation'):
        assert old_protocol['evaluation'][role] == geo['evaluation'][role]
    assert {r['source_id'] for r in old_protocol['train']} == {r['source_id'] for r in geo['train']}
    assert len(old_rows) == 156 and {r['id'] for r in old_rows} == {r['id'] for r in geo['evaluation']['development']}
    paths = [base.OUT / p for p in ('plan.json', 'protocol.json', 'input_manifest.json', 'source_file_manifest.json', 'records.json', 'analysis.json', 'execution_verification.json')]
    paths += [base.PRIOR / p for p in ('records.json', 'analysis.json', 'verification.json')]
    paths += [base.RESEARCH / 'frozen_selections.json', LEGACY / 'development/records.json', LEGACY / 'endpoint.pt', base.MATCHED / 'protocol.json', base.RESEARCH / 'protocol.json']
    refs = {str(p): sha(p) for p in paths}
    cache_files = {}
    for r in old_rows:
        p = LEGACY / 'development/scores' / (r['id'] + '.npz')
        assert sha(p) == r['score_sha256']
        cache_files[str(p)] = r['score_sha256']
    plan = {
        'schema': 'scratch-experiment-plan-v1', 'id': OUT.name, 'stage': 'diagnostic',
        'question': '同一12开发来源、已冻结阈值与Telea3下，旧版多绘制是否比匹配多绘制提供更好的检测→修复折中？',
        'decision_if_supported': '保留旧版优势并据完整R0/R1/R2结果调整研究优先级；不自动训练或替换产品默认。',
        'decision_if_rejected': '保留旧版权重作对照，继续以匹配多绘制为改进对象，先诊断R0及细弱误改。',
        'hypothesis_evidence': [str((base.MATCHED / 'analysis.json').relative_to(ROOT)), str((base.OUT / 'analysis.json').relative_to(ROOT))],
        'pipeline': 'detect_then_repair', 'repair_control': 'Telea radius 3', 'new_real_annotations': False,
        'teacher_is_ground_truth': False, 'historical54_role': 'regression_only',
        'source_lineage_check': '沿用上一轮冻结的12原像素底图、R0文件与288个R1/R2数组hash；验证旧版训练和评价来源与当前版相同。',
        'label_semantics': 'truth=maxRGB差>=3；支撑内低可见区ignore；native-ignore单列；未注入区不是人证无损。',
        'sources': read(base.OUT / 'plan.json')['sources'], 'sources_verified_against_manifest': True,
        'run_count': 0, 'runs': [], 'total_updates': 0,
        'cache_inputs': [str(p.relative_to(ROOT)) for p in (LEGACY / 'endpoint.pt', LEGACY / 'development/scores', base.OUT / 'records.json', base.PRIOR / 'records.json')],
        'resources': {'estimated_new_bytes': 16_000_000, 'max_new_bytes': CAP, 'minimum_free_bytes': RESERVE,
            'cache_retention': '288新输入流式重放，仅旧版4个分数数组和4张对照图；复用156个旧版R0分数与其他模型全部指标，不复制模型或旧缓存。'},
        'overwrite_historical_outputs': False,
        'stop_conditions': ['任一输入/模型/缓存hash不符即停', 'R0两例推理与缓存差>1e-6或选区不同即停',
            '50MB新文件上限和10GiB剩余空间下限', '不追调阈值、不挑训练顺序、不重评54来源、不启动训练'],
        'comparison_rule': '按R0/R1/R2分别报告召回、精确率、整图和未注入修复MSE；只在四项均不差时称该任务占优。全任务占优需三个任务同时成立；有取舍则保留双方，不加权混合不同任务MSE。',
        'inference_calls_expected': 290, 'cached_r0_cases': 156,
    }
    errors = check(plan); assert not errors, errors
    OUT.mkdir(parents=True)
    write('plan.json', plan)
    write('reference_manifest.json', refs)
    write('cache_manifest.json', cache_files)
    protocol = {
        'schema': 'legacy-renderer-development-v1', 'created_utc': now(), 'plan_sha256': sha(OUT / 'plan.json'),
        'reference_manifest_sha256': sha(OUT / 'reference_manifest.json'), 'cache_manifest_sha256': sha(OUT / 'cache_manifest.json'),
        'scripts': {str(Path(__file__)): sha(__file__), **parent['scripts']},
        'checkpoint': {'path': str(LEGACY / 'endpoint.pt'), 'sha256': old['checkpoint_sha256'], 'threshold': old['threshold']},
        'sources': parent['sources'], 'examples': parent['examples'], 'smoke_r0_ids': parent['smoke_r0_ids'],
        'thresholds': {**{a: x['threshold'] for a, x in parent['checkpoints'].items()}, 'legacy': old['threshold']},
        'datasets': {'r0': 144, 'r0_uninjected_controls': 12, 'r1_matched': 144, 'r2_withheld': 144},
        'aggregation': parent['aggregation'], 'common039_scope': 'detection-only sensitivity at the pre-existing .39 threshold; no selection and no calibration-equivalence claim',
        'repair': parent['repair'], 'training_updates': 0, 'downloads': 0, 'historical54_scored': False,
        'limitations': ['重复使用的12开发来源；第一训练顺序，非独立盲测或多种子确认。',
            'R1采用匹配多绘制训练时的外观规则，旧版采用另一多绘制生成配方；R1不是两者都未见的绘制方式。R2绘制规则对两者均未参与训练。',
            '本轮是补测旧权重，非新训练收益。所有方法的阈值都沿用原开发集冻结值。']}
    write('protocol.json', protocol); store('protocol.sha256', sha(OUT / 'protocol.json').encode('ascii'))
    write('iteration_before_experiment.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    write('preflight.json', {'status': 'passed', 'errors': errors, 'existing_r0_cache_files_verified': len(cache_files),
        'frozen_cross_renderer_inputs': 288, 'native_source_and_input_file_hashes_verified': True,
        'old_and_matched_source_pools_and_r0_cases_identical': True, 'free_bytes': shutil.disk_usage(ROOT).free})
    print('PREPARED: legacy threshold .92; 288 new predictions + 2 smoke; 156 cached R0; cap 50 MB', flush=True)


def score_check(score):
    assert score.shape == (512, 512) and score.dtype == np.float32
    assert np.isfinite(score).all() and score.min() >= 0 and score.max() <= 1


def measure(x, clean, truth, invisible, native, score, threshold):
    score_check(score)
    regions = base.validate_input(x, clean, truth, invisible, native)
    mask = score >= threshold; result = base.repair(x, mask)
    ignore = invisible | (native & ~truth)
    return {'counts': base.counts(mask, truth, ignore), 'fixed039_counts': base.counts(score >= .39, truth, ignore),
        'repair': base.regional(base.error_map(result, clean), regions), 'score_digest': digest(score),
        'mask_digest': digest(mask), 'repair_digest': digest(result)}, regions


def example(case, score, threshold, reference):
    path = base.OUT / 'examples' / (case['id'] + '.npz')
    with np.load(path, allow_pickle=False) as z:
        x, clean, truth = z['image'], z['clean'], z['truth']
        assert digest(x) == case['image_digest'] and digest(truth) == case['truth_digest']
        old_mask = score >= threshold
        current_mask = z['matched_score'] >= reference['thresholds']['matched']
        legacy_repair, matched_repair = base.repair(x, old_mask), base.repair(x, current_mask)
        panels = [('合成前底图', clean), ('同一输入', x), ('绿：可见划痕标签', base.overlay(x, truth, (20, 225, 90))),
            ('普通续训 → Telea', base.repair(x, z['control_score'] >= reference['thresholds']['control'])),
            ('旧版检测（阈值0.92）', base.overlay(x, old_mask, (245, 70, 60))),
            ('匹配版检测（阈值0.77）', base.overlay(x, current_mask, (245, 70, 60))),
            ('旧版多绘制 → Telea', legacy_repair), ('匹配多绘制 → Telea', matched_repair)]
        canvas = Image.new('RGB', (2048, 1088), (24, 29, 28)); draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
        for i, (label, data) in enumerate(panels):
            left, top = i % 4 * 512, i // 4 * 544
            draw.text((left + 8, top + 6), label, font=font, fill='white')
            canvas.paste(Image.fromarray(data), (left, top + 32))
        stream = io.BytesIO(); canvas.save(stream, format='PNG'); store('examples/' + case['id'] + '.png', stream.getvalue())
    stream = io.BytesIO(); np.savez_compressed(stream, legacy_score=score)
    store('examples/' + case['id'] + '.npz', stream.getvalue())


def evaluate():
    assert not (OUT / 'inference_started.json').exists(), 'Preserve previous attempt'
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text()
    assert sha(OUT / 'plan.json') == p['plan_sha256'] and not check(read(OUT / 'plan.json'))
    assert sha(OUT / 'reference_manifest.json') == p['reference_manifest_sha256']
    assert sha(OUT / 'cache_manifest.json') == p['cache_manifest_sha256']
    for path, expected in {**read(OUT / 'reference_manifest.json'), **p['scripts'], **read(base.OUT / 'source_file_manifest.json')}.items():
        assert sha(path) == expected, path
    parent = read(base.OUT / 'protocol.json')
    assert sha(parent['model_config']['path']) == parent['model_config']['sha256']
    original = {r['id']: r for r in read(base.MATCHED / 'protocol.json')['evaluation']['development']}
    cache_manifest = read(OUT / 'cache_manifest.json')
    cache_rows = {r['id']: r for r in read(LEGACY / 'development/records.json')}

    def cached(ident):
        path = LEGACY / 'development/scores' / (ident + '.npz')
        assert sha(path) == cache_manifest[str(path)]
        with np.load(path, allow_pickle=False) as z: result = z['score'].copy()
        score_check(result)
        return result

    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from photo_revival import detector_zoo_models as models
    torch.set_num_threads(4); cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    write('inference_started.json', {'created_utc': now(), 'device': torch.cuda.get_device_name(0),
        'torch': torch.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__, 'fp32': True, 'tf32': False,
        'training': False, 'expected_forward_calls': 290, 'protocol_sha256': sha(OUT / 'protocol.json')})
    net = models.build('segformer_b0', pretrained=False)
    net.load_state_dict(torch.load(p['checkpoint']['path'], map_location='cpu', weights_only=True)['state_dict'], strict=True)
    net = net.to('cuda').float().eval().requires_grad_(False)
    assert sum(v.numel() for v in net.parameters()) == 3449569
    threshold = p['checkpoint']['threshold']; calls = 0
    def predict(x):
        nonlocal calls
        with torch.inference_mode(): result = net(models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy()
        calls += 1; score_check(result)
        return result
    smoke = []
    for ident in p['smoke_r0_ids']:
        score = predict(base.image(original[ident]['files']['input']['path'])); old = cached(ident)
        delta = float(np.max(np.abs(score - old)))
        assert delta <= 1e-6 and np.array_equal(score >= threshold, old >= threshold)
        assert np.array_equal(score >= .39, old >= .39)
        smoke.append({'id': ident, 'max_abs_score_error': delta, 'selected_and_common_masks_exact': True})
    write('smoke_verification.json', smoke)
    start = time.perf_counter(); records = []
    for index, r in enumerate(original.values(), 1):
        source = p['sources'][r['source_id']]
        clean = base.image(source['clean_path']); native = base.image(source['ignore_path'], 'L') > 0
        # The existing R0 comparator counted only rendering-ignore; all native-ignore masks are empty here.
        assert not native.any()
        x = base.image(r['files']['input']['path']); truth = base.image(r['files']['truth']['path'], 'L') > 0
        invisible = base.image(r['files']['ignore']['path'], 'L') > 0
        cell, regions = measure(x, clean, truth, invisible, native, cached(r['id']), threshold)
        if r['control']:
            assert cell['counts']['fp'] == cache_rows[r['id']]['selected'][str(threshold)]
        else:
            assert cell['counts'] == cache_rows[r['id']]['curve'][str(threshold)]
            assert cell['fixed039_counts'] == cache_rows[r['id']]['curve']['0.39']
        records.append({'id': r['id'], 'source_id': r['source_id'], 'dataset': 'r0_controls' if r['control'] else 'r0',
            'group': r['group'], 'input_digest': digest(x), 'region_pixels': {k: int(m.sum()) for k, m in regions.items()},
            'input_repair': base.regional(base.error_map(x, clean), regions), 'legacy': cell})
        if index % 52 == 0: print('R0 CACHE', index, '/156', round(time.perf_counter() - start, 1), 's', flush=True)
    write('r0_records.json', records)
    rows = []; cases = read(base.OUT / 'input_manifest.json')
    for index, case in enumerate(cases, 1):
        source = p['sources'][case['source_id']]
        clean = base.image(source['clean_path']); native = base.image(source['ignore_path'], 'L') > 0
        x, truth, invisible, instances, _ = base.generate(case, clean, original)
        assert (digest(x), digest(truth), digest(invisible)) == (case['image_digest'], case['truth_digest'], case['invisible_digest'])
        if instances is not None: assert digest(instances) == case['instance_digest']
        score = predict(x); cell, regions = measure(x, clean, truth, invisible, native, score, threshold)
        assert {k: int(m.sum()) for k, m in regions.items()} == case['region_pixels']
        rows.append({**{k: case[k] for k in ('id', 'source_id', 'dataset', 'group')}, 'input_digest': digest(x),
            'region_pixels': case['region_pixels'], 'input_repair': base.regional(base.error_map(x, clean), regions), 'legacy': cell})
        if case['id'] in p['examples']: example(case, score, threshold, p)
        if index % 24 == 0:
            write(f'progress/records_{index:03}.json', rows[-24:])
            print('CROSS', index, '/288', round(time.perf_counter() - start, 1), 's', 'disk_MB', round(size() / 1e6, 2), flush=True)
        assert size() < CAP and shutil.disk_usage(ROOT).free > RESERVE
    assert calls == 290
    write('records.json', rows)
    write('execution_verification.json', {'status': 'passed', 'completed_utc': now(), 'sources': 12,
        'new_case_inference_calls': 288, 'smoke_inference_calls': 2, 'inference_calls': calls, 'cached_r0_cases': 156,
        'all_288_input_hash_replays_exact': True, 'all_r0_cached_detection_counts_match': True,
        'training_updates': 0, 'new_real_annotations': 0, 'downloads': 0, 'historical54_scored': False,
        'parameters': 3449569, 'threshold': threshold, 'saved_score_arrays': 4, 'max_new_bytes': CAP,
        'new_bytes': size(), 'seconds_after_smoke': time.perf_counter() - start,
        'records_sha256': sha(OUT / 'records.json'), 'r0_records_sha256': sha(OUT / 'r0_records.json'),
        'protocol_sha256': sha(OUT / 'protocol.json'), 'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated()})
    print('COMPLETE: no training; 290 total forward calls', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'evaluate'])
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else evaluate)()
