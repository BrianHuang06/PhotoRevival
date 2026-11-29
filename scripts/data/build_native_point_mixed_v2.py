"""Online native point/mixed data: audited sources, irregular layers, held-out appearance."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import argparse
import hashlib
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.data import audit_native_damage_pool as audit
from scripts.data import build_mixed_damage_diagnostic as old

OUT = audit.OUT
read, write, sha, rel, image, digest = audit.read, audit.write, audit.sha, audit.rel, audit.image, audit.digest
KINDS = old.KINDS
TRAIN_FAMILIES = ('ragged_chip', 'granular_flake')
HELDOUT_FAMILY = 'soft_pit'


def seed(key):
    return int.from_bytes(hashlib.sha256(('native-point-mixed-v2:' + key).encode()).digest()[:8], 'little')


@lru_cache(maxsize=1)
def sources():
    return {r['source_id']: r for r in read(OUT / 'source_audit.json')}


@lru_cache(maxsize=1)
def crops():
    return {r['id']: r for r in read(OUT / 'crop_candidates.json')}


@lru_cache(maxsize=8)
def background(crop_id):
    r = crops()[crop_id]
    return audit.crop_array(r), audit.mapped_ignore(sources()[r['source_id']], r['box'])


def source_review():
    rows = list(sources().values())
    quarantine = next(r for r in rows if r['audit_index'] == 571)
    correction = next(r for r in rows if r['audit_index'] == 244)
    result = {
        'status': 'coarse_visual_review_completed_not_pixel_gold', 'training_thumbnails_reviewed': 571,
        'reviewed_source_sheets': [r['path'] for r in read(OUT / 'source_sheets.json')],
        'native_detail_indices_reviewed': [14, 244, 571], 'full_original_indices_reviewed': [244, 571],
        'quarantined_source_ids': [quarantine['source_id']],
        'quarantine_reason': '571号人像原图及裁块存在广泛原生斑驳，未有可靠像素边界；本版不作为配对训练参考，原文件保留。不是新增损伤掩码。',
        'content_overrides': {correction['source_id']: 'outdoor_scene'},
        'override_reason': '244号原标签single_portrait与整图明显不符。原图为爆炸与飞散泥土；点状外观是场景内容，保留作困难背景，不标成破损。',
        'observations': ['建筑、枝叶、屋瓦、衣服纹理和普通人像均有覆盖；大量底图为历史黑白/褐色照片。',
            '14号中心裁块明显失焦，保留并标记低细节，不把所有模糊或复杂纹理一律剔除。',
            '近似干净目录不等于无损金标准，已检查来源也可能有未标出的细小瑕疵。',
            '本版仅发布已作缩略图检查的中心裁块；另571个候选裁块只保留坐标/统计，不纳入训练清单。'],
        'no_new_real_pixel_labels': True,
        'review_scope': 'Contact-sheet triage plus three native details/two originals; not571full-resolution clean certifications.',
    }
    write(OUT / 'source_visual_review.json', result)


def group_specs():
    review = read(OUT / 'source_visual_review.json')
    excluded = set(review['quarantined_source_ids'])
    selected = [r for r in crops().values() if r['kind'] == 'center' and r['source_id'] not in excluded]
    groups = []
    for r in selected:
        families = TRAIN_FAMILIES if r['role'] == 'train' else (*TRAIN_FAMILIES, HELDOUT_FAMILY)
        for family in families:
            for density in ('sparse', 'dense'):
                for layout in ('separated', 'crossing'):
                    key = f'{r["id"]}__{family}__{density}__{layout}'
                    groups.append({'id': key, 'crop_id': r['id'], 'source_id': r['source_id'], 'role': r['role'],
                        'family': family, 'appearance_role': 'heldout_generator' if family == HELDOUT_FAMILY else 'matched_generator',
                        'density': density, 'layout': layout, 'line_seed': seed(r['id'] + ':line'),
                        'shape_seed': seed(r['id'] + ':' + family + ':' + density),
                        'placement_seed': seed(r['id'] + ':' + family + ':' + density + ':' + layout)})
    return selected, groups


def point_layers(clean, group, line_alpha):
    import cv2
    import numpy as np
    rng = np.random.default_rng(group['shape_seed'])
    placement = np.random.default_rng(group['placement_seed'])
    count = int(rng.integers(8, 25) if group['density'] == 'sparse' else rng.integers(80, 161))
    alpha = np.zeros((512, 512), np.uint8)
    paint = np.zeros((512, 512, 3), np.uint8)
    forbid = cv2.dilate((line_alpha > 0).astype('uint8'), np.ones((7, 7), np.uint8)) > 0
    anchors = np.argwhere(line_alpha > 0)
    clusters = placement.uniform(28, 484, (8, 2))
    primitives = []
    base = cv2.GaussianBlur(clean.astype('float32'), (0, 0), 1.2)
    for i in range(count):
        radius = float(rng.uniform(1.0, 2.5) if i % 3 == 0 else rng.uniform(2.5, 7.5))
        half = int(np.ceil(radius * 1.8)) + 3
        size = 2 * half + 1
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype('float32')
        family = group['family']
        shape = np.zeros((size, size), np.uint8)
        if family == 'ragged_chip':
            n = int(rng.integers(7, 14))
            angles = np.arange(n) * 2 * np.pi / n + rng.uniform(-.15, .15, n)
            rr = radius * rng.uniform(.5, 1.25, n)
            vertices = np.rint(np.column_stack([half + rr * np.cos(angles), half + rr * np.sin(angles)])).astype('int32')
            cv2.fillPoly(shape, [vertices], 255)
            support = shape > 0
            if i % 3 == 1:
                shape[rng.random(shape.shape) < .15] = 0
            soft = cv2.GaussianBlur(shape.astype('float32') / 255, (3, 3), .45)
        elif family == 'granular_flake':
            noise = cv2.GaussianBlur(rng.random((size, size)).astype('float32'), (3, 3), .7)
            field = 1 - np.sqrt(xx * xx + yy * yy) / radius + (noise - .5) * 2.4
            shape = (field > .05).astype('uint8') * 255
            shape[rng.random(shape.shape) < .12] = 0
            soft = cv2.GaussianBlur(shape.astype('float32') / 255, (3, 3), .55)
        elif family == 'soft_pit':
            # An independent smooth multi-lobe family, reserved from training.
            field = np.zeros((size, size), np.float32)
            for _ in range(int(rng.integers(2, 5))):
                dx, dy = rng.uniform(-radius * .45, radius * .45, 2)
                sx, sy = rng.uniform(.35, .85, 2) * radius
                field = np.maximum(field, np.exp(-.5 * (((xx - dx) / sx) ** 2 + ((yy - dy) / sy) ** 2)))
            soft = np.where(field >= .12, field, 0)
        else:
            raise ValueError(family)
        opacity = float(rng.uniform(.6, 1.0))
        patch = np.rint(255 * soft * opacity).clip(0, 255).astype('uint8')
        patch[patch < 8] = 0
        # Both layouts use identical morphology, including a nonempty center.
        if patch[half, half] == 0:
            patch[half, half] = max(16, int(patch.max()))
        # Choose the requested contrast before placement so layout pairs share morphology/strength.
        band = ('weak', 'medium', 'strong')[i % 3]
        delta = float(rng.uniform(*{'weak': (6, 16), 'medium': (20, 50), 'strong': (60, 130)}[band]))
        sign = 1 if i % 2 == 0 else -1
        grain = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype('float32'), (3, 3), .5)
        # Spatially varying RGB paint preserves local color rather than forcing grayscale dots.
        forced = group['layout'] == 'crossing' and i < max(1, count // 5)
        for attempts in range(1, 2001):
            if forced:
                y, x = map(int, anchors[int(placement.integers(len(anchors)))])
            elif group['density'] == 'dense':
                x, y = np.rint(clusters[i % 8] + placement.normal(0, 16, 2)).astype(int)
            else:
                x, y = placement.integers(half + 1, 511 - half, 2)
            x, y = int(np.clip(x, half, 511 - half)), int(np.clip(y, half, 511 - half))
            sy, sx = slice(y - half, y + half + 1), slice(x - half, x + half + 1)
            if group['layout'] == 'separated' and np.any(forbid[sy, sx] & (patch > 0)):
                continue
            break
        else:
            raise AssertionError('Placement exhausted')
        color = np.rint(base[sy, sx] + sign * delta + grain[..., None] * delta * .08).clip(0, 255).astype('uint8')
        support = patch > 0
        # Explicit last-primitive overwrite within class; both orders across classes retained.
        alpha[sy, sx][support] = patch[support]
        paint[sy, sx][support] = color[support]
        primitives.append({'center': [x, y], 'radius': radius, 'contrast_band': band, 'requested_delta': delta,
            'bright': sign > 0, 'forced': forced, 'placement_attempts': attempts, 'support_pixels': int(support.sum())})
    return alpha, paint, primitives


def blend(under, alpha, paint):
    import numpy as np
    aa = alpha.astype('uint32')[..., None]
    pp = paint.astype('uint32')
    if pp.ndim == 2:
        pp = pp[..., None]
    return (((255 - aa) * under.astype('uint32') + aa * pp + 127) // 255).astype('uint8')


def render_group(group):
    clean, native = background(group['crop_id'])
    la, lp, _ = old.line_layer({'line_seed': group['line_seed']})
    sa, sp, primitives = point_layers(clean, group, la)
    line, spot = blend(clean, la, lp), blend(clean, sa, sp)
    rgb = {'control': clean, 'line_only': line, 'spot_only': spot,
        'line_then_spot': blend(line, sa, sp), 'spot_then_line': blend(spot, la, lp)}
    labels, counts = old.label_all(clean, native, la, sa, rgb)
    return rgb, labels, counts, (la, lp, sa, sp), primitives


def preview():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    assert not (OUT / 'generator_previews.json').exists()
    if not (OUT / 'source_visual_review.json').exists():
        source_review()
    selected, groups = group_specs()
    review = read(OUT / 'source_visual_review.json')
    override = review['content_overrides']
    chosen = []
    for i, category in enumerate(sorted({override.get(r['source_id'], r['content_type']) for r in selected if r['role'] == 'train'})):
        pool = [r for r in selected if r['role'] == 'train' and override.get(r['source_id'], r['content_type']) == category]
        c = sorted(pool, key=lambda r: seed(r['id'] + ':preview'))[0]
        chosen.append(next(g for g in groups if g['crop_id'] == c['id'] and g['family'] == TRAIN_FAMILIES[i % 2]
            and g['density'] == ('sparse' if i % 2 == 0 else 'dense') and g['layout'] == ('separated' if i % 2 == 0 else 'crossing')))
    for i, c in enumerate([r for r in selected if r['role'] == 'development'][:2]):
        chosen.append(next(g for g in groups if g['crop_id'] == c['id'] and g['family'] == HELDOUT_FAMILY
            and g['density'] == ('sparse' if i == 0 else 'dense') and g['layout'] == ('separated' if i == 0 else 'crossing')))
    previews = []
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 20)
    small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    titles = ('无新增破损', '仅线状对照', '仅点状', '先线后点', '先点后线')
    for i, group in enumerate(chosen, 1):
        rgb, labels, counts, _, _ = render_group(group)
        title = f'{group["role"]} | {group["source_id"]} | {group["family"]} | {group["density"]}/{group["layout"]}'
        canvas = Image.new('RGB', (2612, 1168), '#f2f5f8')
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), title, font=font, fill='#17304a')
        for j, kind in enumerate(KINDS):
            left = 10 + 520 * j
            x = rgb[kind]
            m = old.unpack(labels[kind])
            overlay = x.astype(float).copy()
            for key, color in [('ignore_any', [255, 160, 0]), ('line_visible', [0, 220, 120]),
                               ('spot_visible', [255, 40, 70]), ('visible_overlap', [220, 55, 245]),
                               ('ambiguous_visible', [255, 220, 0])]:
                overlay[m[key]] = .35 * overlay[m[key]] + .65 * np.array(color)
            draw.text((left, 48), titles[j], font=small, fill='#17304a')
            draw.text((left, 606), f'标签：线{counts[kind]["line_visible"]} 点{counts[kind]["spot_visible"]}', font=small, fill='#17304a')
            canvas.paste(Image.fromarray(x), (left, 78))
            canvas.paste(Image.fromarray(overlay.astype('uint8')), (left, 636))
        path = OUT / 'generator_previews' / f'{i:02d}.png'
        path.parent.mkdir(exist_ok=True)
        assert not path.exists()
        canvas.save(path)
        previews.append({'id': i, 'group': group, 'path': rel(path), 'sha256': sha(path),
            'selection': 'First seeded crop in each inherited content stratum; two predefined development sources for heldout family. No model-based selection.',
            'input_hashes': {k: digest(v) for k, v in rgb.items()}, 'label_hashes': {k: digest(v) for k, v in labels.items()}})
    write(OUT / 'generator_previews.json', previews)
    write(OUT / 'generator_preview_provenance.json', {'code_sha256': sha(Path(__file__)),
        'source_review_sha256': sha(OUT / 'source_visual_review.json'), 'previews_sha256': sha(OUT / 'generator_previews.json')})
    print('Eight native generator previews ready.', flush=True)


def freeze():
    import cv2
    import numpy as np
    import PIL
    assert not (OUT / 'protocol.json').exists()
    assert read(OUT / 'generator_visual_review.json')['status'] == 'accepted_for_controlled_synthetic_release'
    assert read(OUT / 'generator_preview_provenance.json')['code_sha256'] == sha(Path(__file__))
    selected, groups = group_specs()
    refs = {rel(path): sha(path) for path in [Path(__file__), Path(audit.__file__), Path(old.__file__),
        ROOT / 'scripts/diagnostics/prepare_spot_detection_smallfit.py', OUT / 'source_audit.json',
        OUT / 'crop_candidates.json', OUT / 'source_visual_review.json', OUT / 'generator_visual_review.json',
        OUT / 'generator_previews.json', OUT / 'plan.json']}
    for c in selected:
        refs[c['original_path']] = c['original_sha256']
        r = sources()[c['source_id']]
        if r['old_ignore_path']:
            refs[rel(r['old_ignore_path'])] = sha(r['old_ignore_path'])
    protocol = {'schema': 'native-point-mixed-v2', 'status': 'frozen_before_full_generation',
        'training_source_count': sum(c['role'] == 'train' for c in selected), 'development_source_count': 12,
        'crops': selected, 'groups': groups, 'conditions': list(KINDS), 'bits': old.BITS,
        'training_families': list(TRAIN_FAMILIES), 'heldout_generator_family': HELDOUT_FAMILY,
        'native_pixels': True, 'crop_size': 512, 'training_updates': 0,
        'line_policy': 'Reuse old six-curve generator only as frozen regression/control layer; not a new weak-longline research branch.',
        'point_policy': 'Jagged polygons and granular flake fields, variable edges/opacity/local RGB paint; weak/medium/strong contrast, alternating bright/dark;8-24sparse or80-160clustered primitives.',
        'order_policy': 'Class layer uses last-primitive overwrite; both cross-class alpha-composition orders retained.',
        'label_policy': 'Reuse verified3unit visible/counterfactual class attribution. Classes nonexclusive. Hidden/cancelled/ambiguous and existing native uncertainty ignored; outside support remains weak reference, not gold negative.',
        'appearance_holdout_scope': 'soft_pit absent from new training manifest. Shared helper/compositing and shared code are documented; not real-photo or entirely independent renderer generalization.',
        'source_scope': '570training sources after one conservative source quarantine;12historically reused development sources;54pixels untouched. Alternate crop candidates excluded from this release.',
        'versions': {'numpy': np.__version__, 'opencv': cv2.__version__, 'pillow': PIL.__version__},
        'resources': read(OUT / 'plan.json')['resources'], 'references': refs}
    write(OUT / 'protocol.json', protocol)
    (OUT / 'protocol.sha256').write_text(sha(OUT / 'protocol.json') + '\n')
    print(json.dumps({'frozen_sources': len(selected), 'groups': len(groups), 'logical_conditions': len(groups) * 5}), flush=True)


def frozen():
    p = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text().strip()
    for path, h in p['references'].items():
        assert sha(ROOT / path) == h, path
    assert shutil.disk_usage(ROOT).free > p['resources']['minimum_free_bytes']
    assert sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()) < p['resources']['max_new_bytes']
    return p


def build():
    import numpy as np
    p = frozen()
    assert not (OUT / 'generation_started.json').exists()
    write(OUT / 'generation_started.json', {'protocol_sha256': sha(OUT / 'protocol.json'), 'training_updates': 0})
    records = []
    hist = Counter()
    unique = {'train': set(), 'development': set()}
    for i, group in enumerate(p['groups'], 1):
        rgb, labels, counts, (la, lp, sa, sp), primitives = render_group(group)
        support = (la > 0) | (sa > 0)
        assert np.array_equal(rgb['line_then_spot'][~support], rgb['control'][~support])
        if group['layout'] == 'separated':
            assert not np.any((la > 0) & (sa > 0))
            assert np.array_equal(rgb['line_then_spot'], rgb['spot_then_line'])
        else:
            assert np.any((la > 0) & (sa > 0)) and np.any(rgb['line_then_spot'] != rgb['spot_then_line'])
        assert counts['spot_only']['spot_visible'] > 0
        hashes = {k: digest(v) for k, v in rgb.items()}
        unique[group['role']].update(hashes.values())
        for item in primitives:
            hist[group['role'] + '/' + group['family'] + '/' + item['contrast_band']] += 1
        diff = np.max(np.abs(rgb['spot_only'].astype('int16') - rgb['control'].astype('int16')), axis=2)
        visible_bins = {name: int(mask.sum()) for name, mask in {
            'support_under3': (sa > 0) & (diff < 3), 'visible3_9': (sa > 0) & (diff >= 3) & (diff < 10),
            'visible10_29': (sa > 0) & (diff >= 10) & (diff < 30), 'visible30plus': (sa > 0) & (diff >= 30)}.items()}
        records.append({**group, 'input_hashes': hashes, 'label_hashes': {k: digest(v) for k, v in labels.items()},
            'layer_hashes': {k: digest(v) for k, v in zip(('line_alpha', 'line_paint', 'spot_alpha', 'spot_paint'), (la, lp, sa, sp))},
            'counts': counts, 'primitive_count': len(primitives), 'point_visible_contrast_bins': visible_bins})
        if i % 250 == 0:
            print('Built', i, '/', len(p['groups']), 'groups', flush=True)
    assert not unique['train'] & unique['development']
    write(OUT / 'groups.json', records)
    for role in ('train', 'development'):
        write(OUT / (role + '_manifest.json'), {'group_ids': [g['id'] for g in records if g['role'] == role],
            'groups_file': rel(OUT / 'groups.json'), 'groups_sha256': sha(OUT / 'groups.json'),
            'conditions': list(KINDS), 'scope': 'Group list, not independent-photo count.'})
    review = read(OUT / 'source_visual_review.json')
    categories = {c['source_id']: review['content_overrides'].get(c['source_id'], c['content_type']) for c in p['crops'] if c['role'] == 'train'}
    category_counts = Counter(categories.values())
    raw = {sid: category_counts[cat] ** -.5 for sid, cat in categories.items()}
    total = sum(raw.values())
    write(OUT / 'sampling.json', {'source_probability': {sid: v / total for sid, v in raw.items()},
        'formula': 'P(source) proportional1/sqrt(inherited-content-category source count); tempers scene imbalance, not a loss weight.',
        'corrected_content_counts': dict(category_counts),
        'within_source': 'Uniform2training families x2densities x2layouts; then condition probabilities below.',
        'condition_probability': {'control': .25, 'line_only': .25, 'spot_only': .25, 'line_then_spot': .125, 'spot_then_line': .125},
        'must_not_use_for_training': [HELDOUT_FAMILY, 'development sources', 'quarantined source', 'alternate candidate crops'],
        'background_target_confidence': 'weak_reference; no default hard-normal label or loss multiplier specified'})
    write(OUT / 'generation_summary.json', {'status': 'generated_pending_independent_verification',
        'training_sources': p['training_source_count'], 'development_sources': 12, 'groups': len(records),
        'logical_conditions': len(records) * 5, 'groups_by_role': dict(Counter(g['role'] for g in records)),
        'unique_rgb_inputs_by_role': {k: len(v) for k, v in unique.items()},
        'point_primitive_contrast_counts': dict(hist),
        'visible_point_contrast_bins': {k: sum(r['point_visible_contrast_bins'][k] for r in records) for k in records[0]['point_visible_contrast_bins']},
        'full_rgb_cache_saved': False, 'training_updates': 0, 'model_inference_calls': 0, 'downloads': 0,
        'bytes_at_generation': sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())})
    frozen()
    print('Generated', len(records), 'groups;', len(records) * 5, 'logical conditions.', flush=True)


def load_case(group, condition, with_labels=True):
    assert condition in KINDS
    rgb, packed, _, _, _ = render_group(group)
    assert digest(rgb[condition]) == group['input_hashes'][condition]
    if not with_labels:
        return rgb[condition]
    assert digest(packed[condition]) == group['label_hashes'][condition]
    return rgb[condition], rgb['control'], old.unpack(packed[condition])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preview', 'freeze', 'build'])
    {'preview': preview, 'freeze': freeze, 'build': build}[parser.parse_args().stage]()
