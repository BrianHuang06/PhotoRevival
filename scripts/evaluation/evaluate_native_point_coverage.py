"""Frozen-threshold evaluation of the matched source-coverage pilot."""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.training import pilot_native_point_coverage as exp
from scripts.evaluation import evaluate_mixed_damage as metrics

OUT, data = exp.OUT, exp.data
read, write, sha, rel, image, digest = exp.read, exp.write, exp.sha, exp.rel, exp.image, exp.digest
ARMS = ('line', 'control', 'expanded', 'control_union', 'expanded_union')
SUBSETS = [f'{fam}_{kind}' for fam in ('matched', 'heldout') for kind in
           ('control', 'line_only', 'spot_only', 'mixed', 'mixed_sparse', 'mixed_dense', 'mixed_separated', 'mixed_crossing')]
SUBSETS += ['legacy_line', 'legacy_control']


@lru_cache(maxsize=1)
def group_map():
    return {g['id']: g for g in read(data.OUT / 'groups.json')}


def manifest():
    p = exp.frozen()
    rows = []
    for g in p['evaluation_groups']:
        for condition in data.KINDS:
            rows.append({'id': g['id'] + '__' + condition, 'kind': 'native_v2', 'group_id': g['id'],
                'source_id': g['source_id'], 'condition': condition, 'family': g['family'], 'density': g['density'],
                'layout': g['layout'], 'input_pixel_sha256': g['input_hashes'][condition], 'role': 'development'})
    for row in p['line_regression']:
        rows.append({'id': 'legacy__' + row['id'], 'kind': 'legacy', 'source_id': row['source_id'],
            'condition': 'control' if row['control'] else 'line_only', 'family': 'legacy', 'density': 'legacy',
            'layout': 'legacy', 'input_pixel_sha256': digest(image(row['files']['input']['path'])),
            'role': 'development', 'row': row})
    assert len(rows) == 876 and len({r['id'] for r in rows}) == 876
    return rows


def load(row, labels=True):
    import numpy as np
    if row['kind'] == 'native_v2':
        return data.load_case(group_map()[row['group_id']], row['condition'], with_labels=labels)
    r = row['row']
    x = image(r['files']['input']['path'])
    assert digest(x) == row['input_pixel_sha256']
    if not labels:
        return x
    clean = image(r['clean_path'])
    y, ignore = [image(r['files'][key]['path'], True) > 0 for key in ('truth', 'ignore')]
    assert not np.any(y & ignore)
    m = {k: np.zeros((512, 512), bool) for k in data.old.BITS}
    m.update(line_support=y | ignore, any_visible=y, line_visible=y, native_uncertainty=ignore,
        ignore_any=ignore, ignore_line=ignore, ignore_spot=ignore, normal_proxy=~(y | ignore))
    return x, clean, m


def configs():
    p = exp.frozen()
    result = {'line': p['init']}
    for arm in ('control', 'expanded'):
        trained = read(OUT / arm / 'complete.json')
        assert trained['updates'] == 1280 and trained['skipped_updates'] == 0
        result[arm] = {'checkpoint': str(OUT / arm / 'endpoint.pt'), 'checkpoint_sha256': trained['checkpoint_sha256']}
    return result


def infer():
    import torch
    import numpy as np
    from PIL import Image
    from photo_revival import detector_zoo_models as models
    p = exp.frozen()
    exp.configure()
    cfgs = configs()
    rows = manifest()
    unique = {r['input_pixel_sha256']: r for r in rows}
    assert not (OUT / 'inference_started.json').exists()
    write(OUT / 'evaluation_manifest.json', rows)
    write(OUT / 'inference_started.json', {'protocol_sha256': sha(OUT / 'protocol.json'),
        'evaluator_sha256': sha(Path(__file__)), 'unique_inputs': len(unique), 'models': cfgs})
    assets = []
    start = time.perf_counter()
    for arm, cfg in cfgs.items():
        assert sha(cfg['checkpoint']) == cfg['checkpoint_sha256']
        model = exp.load_model(cfg['checkpoint'])
        for i, (key, row) in enumerate(unique.items(), 1):
            x = load(row, False)
            with torch.inference_mode():
                score = model(models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy()
            assert score.shape == (512, 512) and np.isfinite(score).all()
            mask = (score >= p['threshold']).astype('uint8') * 255
            path = OUT / 'masks' / arm / (key + '.png')
            path.parent.mkdir(parents=True, exist_ok=True)
            assert not path.exists()
            Image.fromarray(mask).save(path)
            assets.append({'arm': arm, 'input_pixel_sha256': key, 'mask_path': rel(path),
                'mask_sha256': sha(path), 'mask_pixel_sha256': digest(mask), 'selected_pixels': int((mask > 0).sum())})
            if i % 132 == 0:
                print(arm, 'inferred', i, '/', len(unique), flush=True)
        del model
        torch.cuda.empty_cache()
    write(OUT / 'predictions.json', assets)
    write(OUT / 'inference_complete.json', {'status': 'passed', 'forward_calls': len(assets), 'unique_inputs': len(unique),
        'models': len(cfgs), 'seconds': time.perf_counter() - start, 'predictions_sha256': sha(OUT / 'predictions.json'),
        'float_scores_saved': False, 'threshold': p['threshold'], 'gpu': torch.cuda.get_device_name(0)})
    exp.frozen()


@lru_cache(maxsize=128)
def mask_array(path, expected):
    import numpy as np
    assert sha(ROOT / path) == expected
    x = image(ROOT / path, True)
    assert np.isin(x, [0, 255]).all()
    return x


def masks(row, assets):
    import numpy as np
    base = {}
    for arm in ('line', 'control', 'expanded'):
        a = assets[arm, row['input_pixel_sha256']]
        base[arm] = mask_array(a['mask_path'], a['mask_sha256'])
    return {**base, 'control_union': np.bitwise_or(base['line'], base['control']),
            'expanded_union': np.bitwise_or(base['line'], base['expanded'])}


def belongs(row, subset):
    if subset.startswith('legacy_'):
        return row['kind'] == 'legacy' and (row['condition'] == 'control') == (subset == 'legacy_control')
    if row['kind'] != 'native_v2':
        return False
    family, kind = subset.split('_', 1)
    if (row['family'] == data.HELDOUT_FAMILY) != (family == 'heldout'):
        return False
    if kind in data.KINDS:
        return row['condition'] == kind
    if row['condition'] not in ('line_then_spot', 'spot_then_line'):
        return False
    return kind == 'mixed' or kind == 'mixed_' + row['density'] or kind == 'mixed_' + row['layout']


def analyze(rows):
    return {arm: {subset: metrics.summarize([r for r in rows if r['arm'] == arm and belongs(r, subset)])
                  for subset in SUBSETS} for arm in ARMS}


def interpret(summary):
    p = exp.frozen()
    g = p['gates']
    def macro(arm, subset):
        return summary[arm][subset]['macro']
    base, ctrl, cand = [macro(a, 'matched_mixed') for a in ('line', 'control_union', 'expanded_union')]
    delta = cand['spot_selection'] - ctrl['spot_selection']
    per = summary['expanded_union']['matched_mixed']['per_source']
    cp = summary['control_union']['matched_mixed']['per_source']
    changes = {sid: {k: per[sid][k] - cp[sid][k] for k in ('spot_selection', 'precision', 'spot_mse', 'full_mse', 'outside_support_mse')} for sid in per}
    improved = sum(v['spot_selection'] > 0 for v in changes.values())
    held, heldc = [macro(a, 'heldout_mixed') for a in ('expanded_union', 'control_union')]
    old, oldbase = [macro(a, 'legacy_line') for a in ('expanded_union', 'line')]
    checks = {'point_gain': delta >= g['primary_point_gain'], 'improving_sources': improved >= g['improving_sources'],
        'matched_precision_absolute': cand['precision'] >= g['precision_min'],
        'matched_precision_retained': cand['precision'] >= ctrl['precision'] - g['precision_max_drop'],
        'heldout_point_retained': held['spot_selection'] >= heldc['spot_selection'] - g['heldout_point_recall_max_drop'],
        'heldout_precision': held['precision'] >= g['precision_min'] and held['precision'] >= heldc['precision'] - g['precision_max_drop'],
        'control_selection': macro('expanded_union', 'matched_control')['normal_proxy_selection'] <= g['control_fpr_max'],
        'point_repair_gain': cand['spot_mse'] <= ctrl['spot_mse'] * (1 - g['point_mse_reduction']),
        'full_repair_vs_control': cand['full_mse'] <= ctrl['full_mse'] * (1 + g['full_mse_max_increase']),
        'full_repair_vs_frozen': cand['full_mse'] <= base['full_mse'] * (1 + g['full_mse_max_increase']),
        'outside_vs_control': cand['outside_support_mse'] <= ctrl['outside_support_mse'] * (1 + g['outside_mse_max_increase']) + g['outside_absolute_slack'],
        'outside_vs_frozen': cand['outside_support_mse'] <= base['outside_support_mse'] * (1 + g['outside_mse_max_increase']) + g['outside_absolute_slack'],
        'old_line_precision': old['precision'] >= oldbase['precision'] - g['old_line_precision_max_drop'],
        'old_line_recall': old['recall'] >= oldbase['recall'] - g['old_line_recall_max_drop'],
        'old_line_full_repair': old['full_mse'] <= oldbase['full_mse'] * (1 + g['full_mse_max_increase'])}
    return {'status': 'analyzed_pending_verification', 'primary_delta': delta, 'improving_sources': improved,
        'source_changes': changes, 'checks': checks, 'all_gates_passed': all(checks.values()),
        'product_default_changed': False, 'one_seed_only': True, 'stopped_weak_longline_research_resumed': False,
        'candidate_retention': 'Keep both bounded research endpoints and all tradeoffs; no automatic extra training.',
        'comparison_scope': '8vs570source exposure under a common newv2soft-reference recipe, not oldsmallfit versus newdata and not an ablation of the regularizer.',
        'limits': 'Source-disjoint for this training, historically reused development photos; no real annotated evaluation or historical54test.'}


def score():
    assert not (OUT / 'evaluation_records.json').exists()
    exp.frozen()
    assert read(OUT / 'inference_started.json')['evaluator_sha256'] == sha(Path(__file__))
    rows = read(OUT / 'evaluation_manifest.json')
    predictions = read(OUT / 'predictions.json')
    assert read(OUT / 'inference_complete.json')['predictions_sha256'] == sha(OUT / 'predictions.json')
    assets = {(a['arm'], a['input_pixel_sha256']): a for a in predictions}
    records = []
    start = time.perf_counter()
    for i, row in enumerate(rows, 1):
        x, clean, m = load(row)
        for arm, mask in masks(row, assets).items():
            records.append({**{k: v for k, v in row.items() if k != 'row'}, 'arm': arm, **metrics.measure(x, clean, m, mask)})
        if i % 144 == 0:
            print('Scored', i, '/', len(rows), flush=True)
    write(OUT / 'evaluation_records.json', records)
    summary = analyze(records)
    write(OUT / 'analysis.json', summary)
    result = interpret(summary)
    write(OUT / 'interpretation.json', result)
    write(OUT / 'scoring_complete.json', {'rows': len(records), 'seconds': time.perf_counter() - start,
        'evaluator_sha256': sha(Path(__file__)), 'records_sha256': sha(OUT / 'evaluation_records.json')})
    exp.frozen()
    print(json.dumps({'primary_delta': result['primary_delta'], 'improving_sources': result['improving_sources'],
        'checks': result['checks']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['infer', 'score'])
    arg = parser.parse_args()
    {'infer': infer, 'score': score}[arg.phase]()
