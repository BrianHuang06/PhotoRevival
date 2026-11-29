"""Independently verify native crops, RGB composition and visible class semantics."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.data import build_native_point_mixed_v2 as data
from scripts.data.verify_mixed_damage_diagnostic import label_expected, edge_cases

OUT = data.OUT
read, write, sha, digest = data.read, data.write, data.sha, data.digest


def floating_blend(base, alpha, color):
    import numpy as np
    a = alpha.astype('float64')[..., None] / 255
    c = color.astype('float64')
    if c.ndim == 2:
        c = c[..., None]
    return np.rint(base * (1 - a) + c * a).clip(0, 255).astype('uint8')


def verify():
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_dilation
    start = time.perf_counter()
    p = data.frozen()
    groups = read(OUT / 'groups.json')
    summary = read(OUT / 'generation_summary.json')
    assert len(groups) == 4704 and len({g['id'] for g in groups}) == 4704
    assert [{k: g[k] for k in ref} for g, ref in zip(groups, p['groups'])] == p['groups']
    assert len(p['crops']) == 582
    quarantine = set(read(OUT / 'source_visual_review.json')['quarantined_source_ids'])
    assert not quarantine & {c['source_id'] for c in p['crops']}
    lineage = read(data.audit.NATIVE)['rows']
    for key in ('source_id', 'content_group', 'original_sha256', 'pixel_sha256'):
        sets = [{r[key] for r in lineage if r['split'] == role} for role in ('train', 'development', 'confirmation')]
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i)), key
    for c in p['crops']:
        assert c['kind'] == 'center' and c['native_resize'] is False
        row = data.sources()[c['source_id']]
        assert sha(ROOT / c['original_path']) == c['original_sha256']
        with Image.open(ROOT / c['original_path']) as im:
            l, t, r, b = c['box']
            assert 0 <= l < r <= im.width and 0 <= t < b <= im.height
            original_crop = np.asarray(im.convert('RGB').crop(c['box']))
        assert original_crop.shape == (512, 512, 3) and digest(original_crop) == c['pixel_sha256']
        assert np.array_equal(original_crop, data.image(row['clean_path']))
        if row['old_ignore_path']:
            prior = data.image(row['old_ignore_path'], True) > 0
            left, top, right, bottom = row['old_crop_box']
            x = np.floor((np.arange(l, r) + .5 - left) / (right - left) * 512).astype(int)
            y = np.floor((np.arange(t, b) + .5 - top) / (bottom - top) * 512).astype(int)
            mask = prior[np.ix_(y, x)]
        else:
            mask = np.zeros((512, 512), bool)
        assert digest(mask.astype('uint8')) == c['ignore_pixel_sha256']
        assert np.array_equal(mask, data.image(row['ignore_path'], True) > 0)
    print('Verified582native crops and role isolation; regression pixels not read.', flush=True)
    unique = {'train': set(), 'development': set()}
    bands, bins, per_crop = Counter(), Counter(), Counter()
    shapes, lines = {}, {}
    packed_planes = 0
    loader_checks = 0
    def verify_one(item):
        i, g = item
        local_planes, local_loads = 0, 0
        local_hashes, local_bands = set(), Counter()
        clean, native = data.background(g['crop_id'])
        la, lp, _ = data.old.line_layer(g)
        sa, sp, primitives = data.point_layers(clean, g, la)
        actual_layers = dict(zip(('line_alpha', 'line_paint', 'spot_alpha', 'spot_paint'), (la, lp, sa, sp)))
        assert all(digest(v) == g['layer_hashes'][k] for k, v in actual_layers.items())
        assert la.dtype == sa.dtype == sp.dtype == np.uint8 and sp.shape == clean.shape
        line_hash = (digest(la), digest(lp))
        morphology = [{k: item[k] for k in ('radius', 'contrast_band', 'requested_delta', 'bright', 'support_pixels')} for item in primitives]
        assert len(primitives) == g['primitive_count']
        assert (8 <= len(primitives) <= 24) if g['density'] == 'sparse' else (80 <= len(primitives) <= 160)
        if g['role'] == 'train':
            assert g['family'] in data.TRAIN_FAMILIES
        if g['layout'] == 'separated':
            assert not np.any(binary_dilation(la > 0, structure=np.ones((7, 7))) & (sa > 0))
        else:
            assert np.any((la > 0) & (sa > 0))
        outputs = {'control': clean, 'line_only': floating_blend(clean, la, lp), 'spot_only': floating_blend(clean, sa, sp)}
        outputs['line_then_spot'] = floating_blend(outputs['line_only'], sa, sp)
        outputs['spot_then_line'] = floating_blend(outputs['spot_only'], la, lp)
        assert np.array_equal(outputs['line_then_spot'], outputs['spot_then_line']) == (g['layout'] == 'separated')
        for kind, rgb in outputs.items():
            assert digest(rgb) == g['input_hashes'][kind], (g['id'], kind, 'composition')
            masks = label_expected(clean, native, la, sa, outputs, kind)
            packed = np.zeros((512, 512), np.uint16)
            for name, bit in data.old.BITS.items():
                assert int(masks[name].sum()) == g['counts'][kind][name]
                packed |= masks[name].astype('uint16') << bit
                local_planes += 1
            assert digest(packed) == g['label_hashes'][kind], (g['id'], kind, 'labels')
            outside = ~(masks['line_support'] | masks['spot_support'])
            assert np.array_equal(rgb[outside], clean[outside])
            local_hashes.add(digest(rgb))
        diff = np.abs(outputs['spot_only'].astype('int16') - clean.astype('int16')).max(axis=2)
        cc = {'support_under3': int(((sa > 0) & (diff < 3)).sum()),
            'visible3_9': int(((sa > 0) & (diff >= 3) & (diff < 10)).sum()),
            'visible10_29': int(((sa > 0) & (diff >= 10) & (diff < 30)).sum()),
            'visible30plus': int(((sa > 0) & (diff >= 30)).sum())}
        assert cc == g['point_visible_contrast_bins']
        for item in primitives:
            local_bands[g['role'] + '/' + g['family'] + '/' + item['contrast_band']] += 1
        if i in (1, 2, 4561, 4704):
            for kind in data.KINDS:
                x, target, masks = data.load_case(g, kind)
                assert np.array_equal(x, outputs[kind]) and np.array_equal(target, clean)
                assert masks['native_uncertainty'].shape == (512, 512)
                local_loads += 1
        return g, line_hash, morphology, cc, local_hashes, local_bands, local_planes, local_loads

    # Four CPU workers; aggregation is serial to avoid shared-counter races.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(verify_one, enumerate(groups, 1)), 1):
            g, line_hash, morphology, cc, hashes, cb, np_, nl = result
            assert lines.setdefault(g['crop_id'], line_hash) == line_hash
            key = (g['crop_id'], g['family'], g['density'])
            assert shapes.setdefault(key, morphology) == morphology
            bins.update(cc)
            bands.update(cb)
            unique[g['role']].update(hashes)
            per_crop[(g['role'], g['crop_id'])] += 1
            packed_planes += np_
            loader_checks += nl
            if i % 250 == 0:
                print('Independently verified', i, '/', len(groups), 'groups', flush=True)
    assert all(v == (8 if role == 'train' else 12) for (role, _), v in per_crop.items())
    assert not unique['train'] & unique['development']
    assert summary['unique_rgb_inputs_by_role'] == {k: len(v) for k, v in unique.items()}
    assert summary['point_primitive_contrast_counts'] == dict(bands)
    assert summary['visible_point_contrast_bins'] == dict(bins)
    for role in unique:
        manifest = read(OUT / (('train' if role == 'train' else role) + '_manifest.json'))
        assert manifest['group_ids'] == [g['id'] for g in groups if g['role'] == role]
        assert manifest['groups_sha256'] == sha(OUT / 'groups.json')
    sampling = read(OUT / 'sampling.json')
    assert abs(sum(sampling['source_probability'].values()) - 1) < 1e-12
    assert sum(sampling['condition_probability'].values()) == 1
    review = read(OUT / 'source_visual_review.json')
    categories = {c['source_id']: review['content_overrides'].get(c['source_id'], c['content_type']) for c in p['crops'] if c['role'] == 'train'}
    counts = Counter(categories.values())
    assert sampling['corrected_content_counts'] == dict(counts)
    norm = sum(counts[cat] ** -.5 for cat in categories.values())
    assert all(abs(sampling['source_probability'][sid] - counts[cat] ** -.5 / norm) < 1e-12 for sid, cat in categories.items())
    # Exhaustive alpha and base values for all three differing RGB paint channels.
    aa, base = np.meshgrid(np.arange(256, dtype='uint8'), np.arange(256, dtype='uint8'))
    rgb = np.stack((base, 255 - base, np.bitwise_xor(base, 93)), axis=-1)
    paint = np.stack((255 - base, np.bitwise_xor(base, 151), base), axis=-1)
    assert np.array_equal(floating_blend(rgb, aa, paint), data.blend(rgb, aa, paint))
    data.frozen()
    result = {'status': 'passed', 'native_crops_verified': 582, 'groups_replayed': len(groups),
        'rgb_conditions_independently_composited': len(groups) * 5, 'label_bit_planes_independently_derived': packed_planes,
        'reference_loader_conditions_checked': loader_checks, 'layer_seed_replay_hashes_checked': len(groups) * 4,
        'geometry_replay_scope': 'Seed replay uses frozen generator; composition/visibility/native mapping use independent implementations. No claim of independently authored morphology generator.',
        'visible_label_edge_cases': edge_cases(), 'rgb_alpha_rounding_cases': 256 * 256 * 3,
        'source_content_hash_isolation': True, 'heldout_family_absent_from_training': True,
        'layout_pair_morphology_strength_preserved': True, 'outside_injection_pixels_unchanged': True,
        'unique_rgb_inputs_by_role': {k: len(v) for k, v in unique.items()},
        'training_updates': 0, 'model_inference_calls': 0, 'regression54_pixels_read': False,
        'seconds': time.perf_counter() - start, 'verifier_sha256': sha(Path(__file__)),
        'hashes': {n: sha(OUT / n) for n in ('protocol.json', 'groups.json', 'train_manifest.json', 'development_manifest.json', 'sampling.json', 'generation_summary.json')}}
    write(OUT / 'verification.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'rgb_conditions_independently_composited', 'label_bit_planes_independently_derived', 'seconds')}), flush=True)


if __name__ == '__main__':
    verify()
