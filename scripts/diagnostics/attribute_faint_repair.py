"""Frozen small-scope mask/Telea attribution, with compact masks and no training."""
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
from scripts.diagnostics import evaluate_legacy_renderer_development as legacy
from scripts.diagnostics.experiment_preflight import check

OUT = ROOT / 'artifacts/evaluations/segformer_faint_repair_attribution_20261025'
GROUPS = ('faint_bright', 'faint_dark', 'short_bright')
ARMS = ('frozen', 'control', 'legacy', 'matched')
FOLDERS = {**base.ARMS, 'legacy': legacy.LEGACY}
CAP = 50_000_000
RESERVE = 10 * 2**30
read, sha, digest, now = base.read, base.sha, base.digest, base.now


def size():
    return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) if OUT.exists() else 0


def store(name, data):
    p = OUT / name
    assert not p.exists(), f'Preserve output: {p}'
    assert size() + len(data) < CAP and shutil.disk_usage(ROOT).free - len(data) > RESERVE
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)


def write(name, data):
    import json
    store(name, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def npz(name, **arrays):
    stream = io.BytesIO(); np.savez_compressed(stream, **arrays); store(name, stream.getvalue())


def norm(cell):
    return {k.replace('_whole_contribution', '_contribution'): v for k, v in cell.items()}


def cases_and_sources():
    p = read(base.OUT / 'protocol.json')
    originals = {r['id']: r for r in read(base.MATCHED / 'protocol.json')['evaluation']['development']}
    r0 = [{'id': 'r0__' + r['id'], 'r0_id': r['id'], 'source_id': r['source_id'], 'group': r['group'], 'dataset': 'r0'}
          for r in sorted(originals.values(), key=lambda r: r['id']) if r['group'] in GROUPS]
    r1 = [c for c in read(base.OUT / 'input_manifest.json') if c['dataset'] == 'r1_matched' and c['group'] in GROUPS]
    assert len(r0) == len(r1) == 36
    return r0 + r1, p, originals


def inputs(case, sources, originals):
    source = sources[case['source_id']]
    clean = base.image(source['clean_path']); native = base.image(source['ignore_path'], 'L') > 0
    assert not native.any(), 'Preserve prior empty native-ignore development semantics'
    if case['dataset'] == 'r0':
        row = originals[case['r0_id']]
        x = base.image(row['files']['input']['path']); truth = base.image(row['files']['truth']['path'], 'L') > 0
        invisible = base.image(row['files']['ignore']['path'], 'L') > 0
    else:
        x, truth, invisible, _, _ = base.generate(case, clean, originals)
        assert (digest(x), digest(truth), digest(invisible)) == (case['image_digest'], case['truth_digest'], case['invisible_digest'])
    regions = base.validate_input(x, clean, truth, invisible, native)
    return x, clean, truth, invisible, native, regions


def prepare():
    assert not OUT.exists()
    cases, parent, originals = cases_and_sources()
    old = read(legacy.OUT / 'protocol.json')
    assert old['sources'] == parent['sources']
    checkpoints = {**parent['checkpoints'], 'legacy': old['checkpoint']}
    for c in checkpoints.values(): assert sha(c['path']) == c['sha256']
    for root in (base.OUT, legacy.OUT):
        assert sha(root / 'protocol.json') == (root / 'protocol.sha256').read_text()
        for f, expected in read(root / 'protocol.json')['scripts'].items(): assert sha(f) == expected, f
    reference_paths = [base.OUT / f for f in ('protocol.json', 'plan.json', 'input_manifest.json', 'source_file_manifest.json', 'records.json', 'analysis.json')]
    reference_paths += [legacy.OUT / f for f in ('protocol.json', 'records.json', 'r0_records.json', 'analysis.json', 'decision.json')]
    reference_paths += [base.PRIOR / 'records.json', base.MATCHED / 'protocol.json']
    files = {str(f): sha(f) for f in reference_paths}
    for f, expected in read(base.OUT / 'source_file_manifest.json').items(): assert sha(f) == expected, f
    files.update(read(base.OUT / 'source_file_manifest.json'))
    cache_records = {}
    for arm in ARMS:
        f = FOLDERS[arm] / 'development/records.json'; files[str(f)] = sha(f)
        cache_records[arm] = {r['id']: r for r in read(f)}
        for ident in sorted({c['r0_id'] for c in cases if c['dataset'] == 'r0'} | set(parent['smoke_r0_ids'])):
            f = FOLDERS[arm] / 'development/scores' / (ident + '.npz')
            expected = cache_records[arm][ident]['score_sha256']; assert sha(f) == expected
            files[str(f)] = expected
    cached_r1 = []
    for c in cases:
        if c['dataset'] == 'r1_matched' and c['id'] in parent['examples']:
            cached_r1.append(c['id'])
            for root in (base.OUT, legacy.OUT):
                f = root / 'examples' / (c['id'] + '.npz'); files[str(f)] = sha(f)
    assert len(cached_r1) == 1
    for c in cases:
        x, clean, truth, invisible, native, regions = inputs(c, parent['sources'], originals)
        c.update({'image_digest': digest(x), 'truth_digest': digest(truth), 'invisible_digest': digest(invisible),
            'region_pixels': {k: int(v.sum()) for k, v in regions.items()}})
    first, second = sorted(parent['sources'])[:2]
    examples = [f'{dataset}__{sid}_{group}' for dataset in ('r0', 'r1_matched') for sid, group in ((first, 'faint_bright'), (first, 'faint_dark'), (second, 'short_bright'))]
    plan = {'schema': 'scratch-experiment-plan-v1', 'id': OUT.name, 'stage': 'diagnostic',
        'question': 'R0/R1细弱划痕中匹配版相对旧版的修复代价，来自支持外误选、低可见选区、可见漏检还是正确标签下的Telea修改？',
        'decision_if_supported': '若已知支持裁剪消除两版细弱误差差距，优先研究不压制划痕召回的选区控制；先记录机制证据，不自动训练。',
        'decision_if_rejected': '若裁剪后仍有差距或真值修复也劣于不修复，分别记录掩膜连通/漏检或修复算子代价，避免承诺提高召回必然提高修复。',
        'hypothesis_evidence': [str((legacy.OUT / f).relative_to(ROOT)) for f in ('analysis.json', 'decision.json', 'posthoc_strata.json')],
        'pipeline': 'detect_then_repair', 'repair_control': 'Telea radius 3', 'new_real_annotations': False,
        'teacher_is_ground_truth': False, 'historical54_role': 'regression_only',
        'source_lineage_check': '复用原12来源原生裁块与冻结输入hash；本轮72例全部预先枚举，144份R0分数和4份R1分数复用，缺失R1仅补35×4推理。',
        'label_semantics': 'T为可见注入truth(maxRGB差>=3)，I为support内低可见区域，S=T|I；未注入底图可能有真实旧伤；本轮native-ignore为空。',
        'sources': read(base.OUT / 'plan.json')['sources'], 'sources_verified_against_manifest': True,
        'run_count': 0, 'runs': [], 'total_updates': 0,
        'cache_inputs': [str((FOLDERS[a] / 'development/scores').relative_to(ROOT)) for a in ARMS] + [str((base.OUT / 'records.json').relative_to(ROOT))],
        'resources': {'estimated_new_bytes': 20_000_000, 'max_new_bytes': CAP, 'minimum_free_bytes': RESERVE,
            'cache_retention': '保存72×4紧凑二值掩膜，不保存新增浮点分数；仅6固定例保存输入/底图和对照图，流式修复指标，无权重副本。'},
        'overwrite_historical_outputs': False,
        'stop_conditions': ['输入/模型/缓存hash不符即停', '补推理分数hash、原预测mask与原修复结果不符即停',
            '新输出达50MB或剩余不足10GiB即停', '不改阈值/半径，不扩类别/来源，不新增训练或重评R2/54来源'],
        'groups': list(GROUPS), 'case_count': 72, 'primary_subset': '每个R0/R1内的24个faint_bright/faint_dark病例；short_bright各12例另列',
        'masks': {'predicted': 'P', 'inside_support': 'P & (T | I)', 'visible_only': 'P & T', 'oracle_visible': 'T', 'oracle_support': 'T | I', 'no_repair': 'empty'},
        'attribution': 'E(P)-E(input)=[E(P)-E(P∩S)]+[E(P∩S)-E(P∩T)]+[E(P∩T)-E(T)]+[E(T)-E(input)]',
        'decision_rule': '分别比较R0/R1细弱的matched-minus-legacy误差差距；原差距>0且支持裁剪后<=0称该顺序干预消除平均差距，仍>0则报告剩余及抵消比例，不设置训练通过线。真值相对不修复的均值/逐例损伤另列。',
        'limitations': ['所有真值/支持掩膜仅用于解释，部署不可得，不改变实际先检测再修复流程。', '分解依赖干预顺序及Telea邻域，不能视作独立可加因果效应、理论上界或训练收益。', '同12重复开发来源、第一训练顺序；R1为匹配训练外观，不能外推真实素材。'],
        'new_case_inference_calls': 140, 'smoke_inference_calls': 8, 'training_updates': 0}
    errors = check(plan); assert not errors, errors
    OUT.mkdir(parents=True); write('plan.json', plan)
    write('reference_manifest.json', files); write('input_manifest.json', cases)
    scripts = {**parent['scripts'], str(Path(__file__)): sha(__file__)}
    p = {'created_utc': now(), 'plan_sha256': sha(OUT / 'plan.json'), 'reference_manifest_sha256': sha(OUT / 'reference_manifest.json'),
        'input_manifest_sha256': sha(OUT / 'input_manifest.json'), 'checkpoints': checkpoints, 'sources': parent['sources'],
        'scripts': scripts, 'model_config': parent['model_config'], 'examples': examples, 'cached_r1': cached_r1,
        'smoke_r0_ids': parent['smoke_r0_ids'], 'expected_forward_calls': 148, 'fp32': True, 'repair_radius': 3}
    write('protocol.json', p); store('protocol.sha256', sha(OUT / 'protocol.json').encode('ascii'))
    write('iteration_before_experiment.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    write('preflight.json', {'status': 'passed', 'errors': errors, 'input_cases_frozen': len(cases), 'input_hashes_reused': True,
        'cached_r0_scores': 144, 'cached_r1_scores': 4, 'expected_new_predictions': 140, 'free_bytes': shutil.disk_usage(ROOT).free})
    print('PREPARED: 72 cases; 140 missing R1 predictions + 8 smoke; 50 MB cap', flush=True)


def measure(x, clean, mask, truth, invisible, regions):
    repaired = base.repair(x, mask)
    return {'counts': base.counts(mask, truth, invisible), 'selected_pixels': int(mask.sum()), 'mask_digest': digest(mask),
        'repair_digest': digest(repaired), 'repair': base.regional(base.error_map(repaired, clean), regions)}, repaired


def analyze_case(x, clean, truth, invisible, regions, masks):
    variants = {}; shared = {}; pictures = {}
    for name, mask in [('no_repair', np.zeros_like(truth)), ('oracle_visible', truth), ('oracle_support', truth | invisible)]:
        shared[name], pictures[name] = measure(x, clean, mask, truth, invisible, regions)
    for arm, mask in masks.items():
        variants[arm] = {}
        for kind, sub in [('predicted', mask), ('inside_support', mask & (truth | invisible)), ('visible_only', mask & truth)]:
            variants[arm][kind], result = measure(x, clean, sub, truth, invisible, regions)
            if kind == 'predicted': pictures[arm] = result
            if arm == 'matched': pictures[kind] = result
            if kind != 'predicted': assert variants[arm][kind]['counts']['tp'] == variants[arm]['predicted']['counts']['tp']
        e = {k: v['repair']['whole_mse'] for k, v in variants[arm].items()}
        oracle = shared['oracle_visible']['repair']['whole_mse']; initial = shared['no_repair']['repair']['whole_mse']
        variants[arm]['attribution'] = {'outside_removal_effect': e['predicted'] - e['inside_support'],
            'subvisible_removal_effect': e['inside_support'] - e['visible_only'],
            'incomplete_visible_mask_gap': e['visible_only'] - oracle,
            'oracle_vs_input': oracle - initial}
        assert abs(sum(variants[arm]['attribution'].values()) - (e['predicted'] - initial)) < 1e-10
    return variants, shared, pictures


def board(case, x, clean, truth, invisible, masks, pictures):
    panels = [('合成前底图', clean), ('输入／不修复', x), ('绿：可见注入真值', base.overlay(x, truth, (20, 225, 90))),
        ('匹配版原预测（红）', base.overlay(x, masks['matched'], (245, 70, 60))),
        ('匹配版预测 → Telea', pictures['matched']), ('仅诊断：去支持外选区 → Telea', pictures['inside_support']),
        ('仅诊断：可见真值 → Telea', pictures['oracle_visible']), ('旧版预测 → Telea', pictures['legacy'])]
    canvas = Image.new('RGB', (2048, 1088), (24, 29, 28)); draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    for i, (label, data) in enumerate(panels):
        left, top = i % 4 * 512, i // 4 * 544
        draw.text((left + 8, top + 6), label, font=font, fill='white'); canvas.paste(Image.fromarray(data), (left, top + 32))
    stream = io.BytesIO(); canvas.save(stream, format='PNG'); store('examples/' + case['id'] + '.png', stream.getvalue())
    npz('examples/' + case['id'] + '.npz', image=x, clean=clean)


def evaluate():
    assert not (OUT / 'execution_started.json').exists()
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text()
    for name in ('plan', 'reference_manifest', 'input_manifest'): assert sha(OUT / (name + '.json')) == p[name + '_sha256']
    assert not check(read(OUT / 'plan.json'))
    for f, expected in {**read(OUT / 'reference_manifest.json'), **p['scripts']}.items(): assert sha(f) == expected, f
    assert sha(p['model_config']['path']) == p['model_config']['sha256']
    cases = read(OUT / 'input_manifest.json'); _, _, originals = cases_and_sources()
    old0 = {r['id']: r for r in read(base.PRIOR / 'records.json')}; old1 = {r['id']: r for r in read(base.OUT / 'records.json')}
    leg0 = {r['id']: r for r in read(legacy.OUT / 'r0_records.json')}; leg1 = {r['id']: r for r in read(legacy.OUT / 'records.json')}
    files = read(OUT / 'reference_manifest.json')
    def cached_r0(arm, ident):
        path = FOLDERS[arm] / 'development/scores' / (ident + '.npz')
        assert sha(path) == files[str(path)]
        with np.load(path, allow_pickle=False) as z: result = z['score'].copy()
        legacy.score_check(result); return result
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from photo_revival import detector_zoo_models as models
    torch.set_num_threads(4); cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    write('execution_started.json', {'created_utc': now(), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'numpy': np.__version__, 'opencv': cv2.__version__, 'strict_fp32': True, 'tf32': False, 'training': False,
        'expected_forward_calls': p['expected_forward_calls'], 'protocol_sha256': sha(OUT / 'protocol.json')})
    nets = {}; calls = 0
    def predict(arm, x):
        nonlocal calls
        with torch.inference_mode(): score = nets[arm](models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy()
        calls += 1; legacy.score_check(score); return score
    smoke = []
    for arm in ARMS:
        info = p['checkpoints'][arm]; assert sha(info['path']) == info['sha256']
        net = models.build('segformer_b0', pretrained=False)
        net.load_state_dict(torch.load(info['path'], map_location='cpu', weights_only=True)['state_dict'], strict=True)
        nets[arm] = net.to('cuda').float().eval().requires_grad_(False)
        assert sum(v.numel() for v in net.parameters()) == 3449569
        for ident in p['smoke_r0_ids']:
            score = predict(arm, base.image(originals[ident]['files']['input']['path'])); cached = cached_r0(arm, ident)
            err = float(np.abs(score - cached).max()); assert err <= 1e-6
            assert np.array_equal(score >= info['threshold'], cached >= info['threshold'])
            smoke.append({'arm': arm, 'id': ident, 'max_abs_score_error': err, 'selected_mask_exact': True})
    write('smoke_verification.json', smoke)
    rows = []; start = time.perf_counter(); reused_r0 = reused_r1 = reinferred = 0
    for index, case in enumerate(cases, 1):
        x, clean, truth, invisible, native, regions = inputs(case, p['sources'], originals)
        assert (digest(x), digest(truth), digest(invisible)) == (case['image_digest'], case['truth_digest'], case['invisible_digest'])
        scores = {}
        if case['dataset'] == 'r0':
            scores = {arm: cached_r0(arm, case['r0_id']) for arm in ARMS}; reused_r0 += 4
            refs = {**old0[case['r0_id']]['arms'], 'legacy': leg0[case['r0_id']]['legacy']}
        else:
            refs = {**old1[case['id']]['arms'], 'legacy': leg1[case['id']]['legacy']}
            if case['id'] in p['cached_r1']:
                for arm in ARMS:
                    path = (legacy.OUT if arm == 'legacy' else base.OUT) / 'examples' / (case['id'] + '.npz')
                    assert sha(path) == files[str(path)]
                    with np.load(path, allow_pickle=False) as z: scores[arm] = z[arm + '_score'].copy()
                reused_r1 += 4
            else:
                scores = {arm: predict(arm, x) for arm in ARMS}; reinferred += 4
        masks = {arm: score >= p['checkpoints'][arm]['threshold'] for arm, score in scores.items()}
        variants, shared, pictures = analyze_case(x, clean, truth, invisible, regions, masks)
        for arm in ARMS:
            current = variants[arm]['predicted']; ref = refs[arm]
            assert current['counts'] == ref['counts']
            for k, value in norm(ref['repair']).items():
                assert current['repair'][k] is None if value is None else abs(current['repair'][k] - value) < 1e-12
            if 'score_digest' in ref:
                assert digest(scores[arm]) == ref['score_digest']
                assert all(current[k] == ref[k] for k in ('mask_digest', 'repair_digest'))
        record = {k: case[k] for k in ('id', 'source_id', 'dataset', 'group', 'image_digest', 'truth_digest', 'invisible_digest', 'region_pixels')}
        record.update({'arms': variants, 'shared': shared})
        npz('masks/' + case['id'] + '.npz', truth=truth, invisible=invisible, **{a + '_mask': m for a, m in masks.items()})
        if case['id'] in p['examples']: board(case, x, clean, truth, invisible, masks, pictures)
        rows.append(record)
        if index % 12 == 0:
            write(f'progress/records_{index:03}.json', rows[-12:])
            print('ATTRIBUTION', index, '/72', round(time.perf_counter() - start, 1), 's', 'MB', round(size()/1e6, 2), flush=True)
    assert calls == 148 and (reused_r0, reused_r1, reinferred) == (144, 4, 140)
    write('records.json', rows)
    write('execution_verification.json', {'status': 'passed', 'completed_utc': now(), 'cases': len(rows), 'sources': 12,
        'new_case_inference_calls': reinferred, 'smoke_inference_calls': len(smoke), 'forward_calls': calls,
        'r0_score_caches_reused': reused_r0, 'r1_score_caches_reused': reused_r1,
        'predicted_mask_and_repair_reproductions': len(rows)*4, 'mask_evaluations': len(rows)*15,
        'all_input_hashes_exact': True, 'all_original_predictions_and_repairs_reproduced': True,
        'training_updates': 0, 'downloads': 0, 'new_real_annotations': 0, 'historical54_scored': False,
        'new_float_score_caches': 0, 'compact_model_masks': 288, 'fixed_examples': p['examples'],
        'seconds_excluding_model_load': time.perf_counter() - start, 'new_bytes_before_analysis': size(),
        'records_sha256': sha(OUT / 'records.json'), 'protocol_sha256': sha(OUT / 'protocol.json')})
    print('COMPLETE: no training; 140 missing-case predictions; compact masks retained', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('phase', choices=['prepare', 'evaluate'])
    args = parser.parse_args(); (prepare if args.phase == 'prepare' else evaluate)()
