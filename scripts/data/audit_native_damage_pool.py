"""Read-only source audit and native crop proposals; no model or new pixel labels."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.diagnostics.prepare_spot_detection_smallfit import read, write, sha, rel, digest, image

OUT = ROOT / 'artifacts/datasets/native_point_mixed_v2_20261027'
NATIVE = ROOT / 'artifacts/evaluations/segformer_original_pixel_crops_20261024/sources.json'
ROLES = ROOT / 'artifacts/evaluations/segformer_geometry_matched_rendering_20261025/protocol.json'


def stats(rgb):
    import cv2
    import numpy as np
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hist = np.bincount(g.ravel(), minlength=256) / g.size
    nz = hist[hist > 0]
    grad = np.abs(np.diff(g.astype(float), axis=0)).mean() + np.abs(np.diff(g.astype(float), axis=1)).mean()
    dct = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype('float32'))[:8, :8].ravel()[1:]
    phash = int(''.join('1' if x > np.median(dct) else '0' for x in dct), 2)
    return {'mean': float(g.mean()), 'std': float(g.std()), 'entropy': float(-(nz * np.log2(nz)).sum()),
        'gradient': float(grad), 'laplacian_var': float(cv2.Laplacian(g, cv2.CV_32F).var()),
        'near_black_fraction': float((g <= 3).mean()), 'near_white_fraction': float((g >= 252).mean()),
        'phash63': f'{phash:016x}'}


def mapped_ignore(row, box):
    import numpy as np
    if not row.get('old_ignore_path'):
        return np.zeros((512, 512), bool)
    old = image(row['old_ignore_path'], True) > 0
    l, t, r, b = row['old_crop_box']
    xs = ((np.arange(box[0], box[2], dtype='int64') * 2 + 1 - 2 * l) * 512) // (2 * (r - l))
    ys = ((np.arange(box[1], box[3], dtype='int64') * 2 + 1 - 2 * t) * 512) // (2 * (b - t))
    assert xs.min() >= 0 and xs.max() < 512 and ys.min() >= 0 and ys.max() < 512
    return old[ys[:, None], xs[None, :]]


def crop_array(crop):
    import numpy as np
    from PIL import Image
    assert sha(ROOT / crop['original_path']) == crop['original_sha256']
    with Image.open(ROOT / crop['original_path']) as im:
        x = np.asarray(im.convert('RGB').crop(tuple(crop['box']))).copy()
    assert x.shape == (512, 512, 3) and digest(x) == crop['pixel_sha256']
    return x


def audit():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from scripts.diagnostics.experiment_preflight import check

    assert not OUT.exists()
    source = read(NATIVE)['rows']
    roles = read(ROLES)
    train_ids = sorted({r['source_id'] for r in roles['train']})
    dev_ids = sorted({r['source_id'] for r in roles['evaluation']['development']})
    regress_ids = sorted({r['source_id'] for r in roles['evaluation']['confirmation']})
    assert len(train_ids) == 571 and len(dev_ids) == 12
    resources = {'estimated_new_bytes': 60000000, 'max_new_bytes': 100000000, 'minimum_free_bytes': 5000000000,
        'cache_retention': 'Reference original photos; seed manifests and scalar audits; <=24contact sheets/quality boards and<=16damage previews. No full RGB or probability cache, checkpoints or downloads.'}
    plan = {'schema': 'scratch-experiment-plan-v1', 'stage': 'diagnostic',
        'question': 'Can the existing training pool support broader native point/mixed supervision with explicit quality flags and richer traceable point appearance?',
        'decision_if_supported': 'Release verified online dataset and source/appearance exposure registry for a separately frozen matched training plan.',
        'decision_if_rejected': 'Quarantine invalid or duplicate records; retain uncertain backgrounds only as weak-reference material, never fabricate clean truth.',
        'hypothesis_evidence': ['artifacts/reviews/mixed_data_scope_review_20261027/review.json',
            'artifacts/evaluations/mixed_damage_fixed_experts_20261027/interpretation.json'],
        'necessity': 'Point specialization used4sources and12fixed positives;20background diagnostic and ellipse-only points do not cover available scene and damage variation.',
        'pipeline': 'detect_then_repair', 'new_real_annotations': False, 'historical54_role': 'regression_only',
        'teacher_is_ground_truth': False, 'source_lineage_check': 'Audit571training originals and native crops; use12existing development centers, metadata-only cross-role hash checks; no54pixels read.',
        'label_semantics': 'Synthetic class positives known by construction; original damage unknown except existing sparse ignores. Content labels inherited, not human-certified.',
        'sources': {'train': train_ids, 'selection': dev_ids, 'regression': regress_ids},
        'sources_verified_against_manifest': True, 'resources': resources, 'overwrite_historical_outputs': False,
        'runs': [], 'run_count': 0, 'total_updates': 0, 'cache_inputs': [rel(NATIVE), rel(ROLES)],
        'stop_conditions': ['No training, detector inference, downloads, new real pixel annotation or stopped weak-longline training.',
            'Stop on coordinate/hash inconsistency or cross-role exact identity; low sharpness and hard textures are flags, not automatic evidence of damage.',
            'Maximum100MB artifacts and minimum5GB free. Render RGB on demand; preserve previous experiments.'],
        'output_directory': rel(OUT)}
    assert not check(plan), check(plan)
    write(OUT / 'plan.json', plan)
    write(OUT / 'preflight.json', {'status': 'passed', 'stage': 'source_audit_and_data_preparation', 'training_updates': 0})
    write(OUT / 'iteration_before.json', read(ROOT / 'docs/scratch_detector_iteration.json'))
    write(OUT / 'policy_before.json', read(ROOT / 'docs/experiment_retrospective_20261025.json'))
    # No regression image is opened: compare existing metadata identities only.
    for key in ('source_id', 'content_group', 'original_sha256', 'pixel_sha256'):
        sets = [{r[key] for r in source if r['split'] == role} for role in ('train', 'development', 'confirmation')]
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i)), key
    rows, crops = [], []
    originals = sorted([r for r in source if r['split'] == 'train'], key=lambda r: r['source_id'])
    originals += sorted([r for r in source if r['split'] == 'development'], key=lambda r: r['source_id'])
    sheet_images = []
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 14)
    for index, r in enumerate(originals):
        for k in ('original', 'clean', 'ignore', 'metadata'):
            assert sha(r[k + '_path']) == r[k + '_sha256'], (r['source_id'], k)
        metadata = read(r['metadata_path'])['original_index_record']
        with Image.open(r['original_path']) as raw:
            assert list(raw.size) == r['original_size'] and min(raw.size) >= 512
            original = raw.convert('RGB')
            native = np.asarray(original.crop(tuple(r['native_crop_box']))).copy()
            assert np.array_equal(native, image(r['clean_path'])) and digest(native) == r['pixel_sha256']
            assert np.array_equal(mapped_ignore(r, r['native_crop_box']), image(r['ignore_path'], True) > 0)
            center_stats = stats(native)
            row = {**r, 'audit_index': index + 1, 'content_type': metadata.get('content_type', 'unknown'),
                'inherited_quality_label': metadata.get('quality_label', 'unknown'),
                'inherited_damage_labels': metadata.get('damage_label_list', ''),
                'content_label_provenance': 'existing source metadata, not reannotated or assumed gold',
                'center_stats': center_stats, 'file_checks': 'passed', 'human_certified_clean': False}
            rows.append(row)
            key = hashlib.sha256(r['source_id'].encode()).hexdigest()[:16]
            choices = [('center', r['native_crop_box'], native, center_stats)]
            if r['split'] == 'train':
                l, t, right, bottom = r['old_crop_box']
                corners = list({(x, y, x + 512, y + 512) for x in (l, right - 512) for y in (t, bottom - 512)})
                candidates = []
                for box in sorted(corners):
                    if tuple(box) == tuple(r['native_crop_box']):
                        continue
                    xx = np.asarray(original.crop(box)).copy()
                    ss = stats(xx)
                    distance = abs(box[0] - r['native_crop_box'][0]) + abs(box[1] - r['native_crop_box'][1])
                    acceptable = ss['std'] >= 5 and max(ss['near_black_fraction'], ss['near_white_fraction']) < .95
                    candidates.append((acceptable, distance, hashlib.sha256((key + str(box)).encode()).hexdigest(), box, xx, ss))
                eligible = [c for c in candidates if c[0] and c[1] >= 128]
                if eligible:
                    chosen = sorted(eligible, key=lambda v: (-v[1], v[2]))[0]
                    choices.append(('alternate', list(chosen[3]), chosen[4], chosen[5]))
            for label, box, xx, ss in choices:
                crops.append({'id': key + '_' + label, 'source_id': r['source_id'], 'content_group': r['content_group'],
                    'role': r['split'], 'audit_index': index + 1, 'kind': label, 'box': list(box),
                    'original_path': rel(r['original_path']), 'original_sha256': r['original_sha256'],
                    'pixel_sha256': digest(xx), 'stats': ss, 'content_type': row['content_type'],
                    'ignore_pixel_sha256': digest(mapped_ignore(r, box).astype('uint8')),
                    'known_ignore_pixels': int(mapped_ignore(r, box).sum()), 'native_resize': False,
                    'background_supervision': 'weak_reference_only_not_certified_normal'})
            if r['split'] == 'train':
                thumb = Image.new('RGB', (192, 224), '#f4f6f8')
                thumb.paste(Image.fromarray(native).resize((192, 192), Image.Resampling.LANCZOS), (0, 0))
                draw = ImageDraw.Draw(thumb)
                draw.text((3, 193), f'{index + 1:03d} {row["content_type"]}', font=font, fill='#152b43')
                draw.text((3, 208), r['source_id'][-25:], font=font, fill='#152b43')
                sheet_images.append(thumb)
        if (index + 1) % 100 == 0:
            print('Audit', index + 1, '/583', flush=True)
    # Flag tails within the observed corpus; no claim that these diagnose real damage.
    train_rows = [r for r in rows if r['split'] == 'train']
    limits = {key: np.quantile([r['center_stats'][key] for r in train_rows], [.05, .95]).tolist()
              for key in ('laplacian_var', 'gradient', 'mean', 'std')}
    for row in rows:
        s = row['center_stats']
        row['quality_flags'] = [name for name, yes in {
            'low_detail_tail': s['laplacian_var'] <= limits['laplacian_var'][0],
            'high_frequency_tail': s['laplacian_var'] >= limits['laplacian_var'][1],
            'dark_tail': s['mean'] <= limits['mean'][0], 'bright_tail': s['mean'] >= limits['mean'][1],
            'low_contrast_tail': s['std'] <= limits['std'][0],
            'known_native_uncertainty': row['ignore_pixels'] > 0,
        }.items() if yes]
    exact_groups = []
    for key in ('original_sha256', 'pixel_sha256'):
        groups = {}
        for r in train_rows:
            groups.setdefault(r[key], []).append(r['audit_index'])
        exact_groups += [{'kind': key, 'indices': ids} for ids in groups.values() if len(ids) > 1]
    near = []
    for i, a in enumerate(train_rows):
        for b in train_rows[:i]:
            distance = (int(a['center_stats']['phash63'], 16) ^ int(b['center_stats']['phash63'], 16)).bit_count()
            if distance <= 6:
                near.append({'indices': [b['audit_index'], a['audit_index']], 'phash_hamming': distance,
                    'status': 'candidate_only_requires_visual_review'})
    sheets = []
    for offset in range(0, len(sheet_images), 48):
        canvas = Image.new('RGB', (1536, 1344), '#dce3eb')
        for j, thumb in enumerate(sheet_images[offset:offset + 48]):
            canvas.paste(thumb, ((j % 8) * 192, (j // 8) * 224))
        path = OUT / 'source_sheets' / f'{offset // 48 + 1:02d}.jpg'
        path.parent.mkdir(exist_ok=True)
        canvas.save(path, quality=88)
        sheets.append({'path': rel(path), 'sha256': sha(path), 'first_index': offset + 1,
            'last_index': min(offset + 48, len(sheet_images)), 'thumbnail_only': True})
    summary = {'status': 'automated_audit_passed_visual_review_pending', 'training_sources': len(train_rows),
        'development_sources': 12, 'training_crops': sum(c['role'] == 'train' for c in crops),
        'development_crops': sum(c['role'] == 'development' for c in crops),
        'content_metadata_counts': dict(Counter(r['content_type'] for r in train_rows)),
        'inherited_quality_counts': dict(Counter(r['inherited_quality_label'] for r in train_rows)),
        'flags': dict(Counter(f for r in train_rows for f in r['quality_flags'])), 'quantile_flag_thresholds': limits,
        'exact_duplicate_groups': exact_groups, 'near_duplicate_candidates': near,
        'all_native_center_replays_passed': True, 'all_role_identity_sets_disjoint': True,
        'no_regression_pixels_read': True, 'new_real_pixel_annotations': 0,
        'alternate_crop_selection': 'Farthest corner within original audited square; >=128px center displacement, std>=5, <95% near black/white. Hash tie break, no model-based selection.',
        'limitations': ['Quality flags are numerical proxies, not human clean labels.',
            'Contact sheets can reveal broad content or gross issues, not certify tiny scratches absent.',
            'Inherited content and damage labels may be noisy. Original damage outside sparse ignores remains unknown.']}
    write(OUT / 'source_audit.json', rows)
    write(OUT / 'crop_candidates.json', crops)
    write(OUT / 'audit_summary.json', summary)
    write(OUT / 'source_sheets.json', sheets)
    write(OUT / 'audit_provenance.json', {'inputs': {rel(p): sha(p) for p in (NATIVE, ROLES, Path(__file__))},
        'audit_sha256': sha(OUT / 'source_audit.json'), 'crop_sha256': sha(OUT / 'crop_candidates.json')})
    print(json.dumps({k: summary[k] for k in ('training_sources', 'training_crops', 'content_metadata_counts',
        'flags', 'exact_duplicate_groups', 'near_duplicate_candidates')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    audit()
