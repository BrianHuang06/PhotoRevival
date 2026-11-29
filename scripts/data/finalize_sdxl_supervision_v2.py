"""Materialize the user-relaxed reference pool. No training/detector inference.

Run as a module from repository root. Every published source has a recorded
visual decision; old releases and the development split remain read-only.
"""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import html
import json
import shutil

import cv2
import numpy as np

from scripts.data.prepare_sdxl_supervision_20261110 import (
    ROOT, OUT as OLD, read, write, sha, image, binary, phash,
)
from scripts.data.finalize_sdxl_supervision_20261110 import trusted_mask, save_mask

OUT = ROOT / 'artifacts/data/sdxl_supervision_v2_20261110'
DEST = Path('D:/PhotoRevivalData/datasets/sdxl_supervision_v2_20261110')
V1 = Path('D:/PhotoRevivalData/datasets/sdxl_supervision_v1_20261110')
POLICY = 'user_relaxed_near_clean_20261110'
ASSETS = ('input', 'target', 'automatic', 'alpha_support', 'trusted_reference',
          'uncertain', 'effective_damage', 'repair', 'protect',
          'full_coverage_condition', 'full_coverage_repair', 'full_coverage_protect')


def decisions():
    remaining = read(OUT / 'review_remaining.json')
    pages = read(OUT / 'review_pages.json')
    assert len(remaining) == 535
    for r in remaining:
        assert r['id'] in pages[r['page'] - 1]['ids'], r['id']
    sources = read(OUT / 'sources.json')
    ids = {r['id'] for r in sources}
    previous = [r for r in read(OLD / 'review_decisions.json') if r['id'] in ids]
    assert len(previous) == 36
    # Re-reviewed all six original 512px sheets under the latest user criterion.
    overrides = {
        557: (None, [[40,325,180,355]], 'Exclude visible horizontal scratch left of portrait.'),
        293: ([[24,24,488,260]], [], 'Visible rings/speckles in lower water; retain upper scene.'),
        675: (None, [[230,150,320,270]], 'Exclude visible pencil loop in sky.'),
        313: (None, [[315,0,350,65]], 'Exclude small but obvious yellow tear at top.'),
        613: (None, [[400,0,512,110]], 'Exclude obvious dark obstruction in upper right sky.'),
        464: (None, [[24,24,190,150]], 'Exclude clustered scratches on upper left backdrop.'),
        645: ([[24,24,488,185],[310,185,488,350]], [], 'Extensive peeling in lower tree: use upper and right architecture only.'),
    }
    for r in previous:
        n = int(r['id'].split('_')[-1])
        rect, exc, note = overrides.get(n, (None, [], 'Accepted under relaxed criterion; minor dust, grain and fine traces allowed.'))
        r.update(status='accepted', trusted_rectangles=rect or [[24,24,488,488]],
                 excluded_rectangles=exc, notes=note, acceptance_policy=POLICY,
                 review_method='assistant_visual_recheck512', reviewer='Codex',
                 review_scale='512 working target; not pristine ground truth', date='2026-11-10')
    result = sorted(remaining + previous, key=lambda r: r['id'])
    assert len(result) == len({r['id'] for r in result}) == 571
    assert {r['id'] for r in result} == ids
    write(OUT / 'review_decisions.json', result)
    return result


def grouping(sources, validation):
    """Conservative visual-hash grouping for weighting, not proof of independence."""
    hashes = [phash(image(s['target'])) for s in sources]
    pixel_hashes = [hashlib.sha256(image(s['target']).tobytes()).hexdigest() for s in sources]
    parent = list(range(len(sources)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = []
    for i, a in enumerate(sources):
        for j in range(i):
            d = int(np.count_nonzero(hashes[i] != hashes[j]))
            if d <= 8 or a['content_group'] == sources[j]['content_group'] or pixel_hashes[i] == pixel_hashes[j]:
                parent[root(i)] = root(j)
                pairs.append(dict(left=a['id'], right=sources[j]['id'], phash_distance=d))
    groups = defaultdict(list)
    for i, s in enumerate(sources):
        groups[root(i)].append(s['id'])
    lookup = {id_: min(members) for members in groups.values() for id_ in members}
    seen = set(); conflicts = []
    for v in validation:
        if v['source'] in seen:
            continue
        seen.add(v['source']); vh = phash(image(v['target']))
        vp = hashlib.sha256(image(v['target']).tobytes()).hexdigest()
        for i, s in enumerate(sources):
            d = int(np.count_nonzero(vh != hashes[i]))
            if d <= 8 or vp == pixel_hashes[i] or s['source'] == v['source'] or s['content_group'] == v['content_group']:
                conflicts.append(dict(train=s['id'], validation=v['source'], phash_distance=d))
    audit = dict(training_sources=len(sources), validation_sources=len(seen),
                 sampling_groups=len(groups), train_near_duplicate_pairs=pairs,
                 cross_split_candidates=conflicts, threshold=8,
                 caveat='Working-image pHash is a screening heuristic; groups are not independent scene counts.',
                 earlier_original_and_crop_audit=str(OLD/'overlap_audit.json'))
    write(OUT / 'grouping_audit.json', audit)
    assert not conflicts, 'Cross-split candidates require review before publishing'
    return lookup, audit


def role_masks(inp, clean, automatic, alpha, trust):
    delta = np.max(np.abs(inp.astype(np.int16) - clean.astype(np.int16)), axis=2)
    assert not np.any((delta > 0) & ~alpha), 'Changes outside synthesis support'
    effective = (delta > 2) & alpha & trust
    full = (cv2.dilate(alpha.astype(np.uint8), np.ones((5,5),np.uint8)) > 0) & trust
    return dict(effective_damage=effective, repair=automatic & effective,
                protect=automatic & ~alpha & trust, full_coverage_condition=full,
                full_coverage_repair=full & effective,
                full_coverage_protect=full & ~alpha & trust)


def copy_asset(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copyfile(src, dest)
    assert sha(src) == sha(dest), (src, dest)
    return str(dest)


def build():
    if DEST.exists():
        raise FileExistsError('Version exists; never overwrite a published release')
    reviews = decisions(); lookup = {r['id']: r for r in reviews}
    sources = read(OUT / 'sources.json')
    val = read(V1 / 'validation.json')
    group, group_audit = grouping(sources, val)
    old_overlap = read(OLD / 'overlap_audit.json')
    assert not old_overlap['matches']
    DEST.mkdir(parents=True)
    cases = defaultdict(list)
    for r in read(OLD / 'supervision_inventory.json'):
        cases[r['dataset_id']].append(r)
    train = []; source_rows = []
    for s in sources:
        id_ = s['id']; d = lookup[id_]; trust = trusted_mask(d)
        source_rows.append(dict(**s, split='train', status=d['status'], review=d,
                                sampling_group=group[id_], trusted_pixels=int(trust.sum())))
        if not trust.any():
            continue
        folder = DEST / 'train' / id_
        target = copy_asset(s['target'], folder / 'target.png')
        t = save_mask(folder/'trusted_reference.png', trust)
        u = save_mask(folder/'uncertain.png', ~trust)
        clean = image(target)
        assert len(cases[id_]) == 4
        for case in cases[id_]:
            sub = folder / case['id']
            row = dict(id=case['id'], dataset_id=id_, source=s['source'],
                       content_group=s['content_group'], sampling_group=group[id_],
                       split='train', kind=case['kind'], level=case['level'], damage_type=case['damage_type'],
                       input=copy_asset(case['input'], sub/'input.png'), target=target,
                       automatic=copy_asset(case['automatic'], sub/'automatic.png'),
                       alpha_support=copy_asset(case['damage'], sub/'alpha_support.png'),
                       trusted_reference=t, uncertain=u, target_semantics=POLICY,
                       review_status=d['review_method'])
            masks = role_masks(image(row['input']), clean, binary(row['automatic']), binary(row['alpha_support']), trust)
            for key, mask in masks.items():
                row[key] = save_mask(sub/(key+'.png'), mask)
                row[key+'_pixels'] = int(mask.sum())
            row['automatic_role'] = ('repair_and_protect' if masks['repair'].any()
                                     else 'protect_only' if masks['protect'].any() else 'no_supervision')
            row['hashes'] = {k:sha(row[k]) for k in ASSETS}
            train.append(row)
        if len(source_rows) % 50 == 0:
            print('Materialized',len(source_rows),'sources',flush=True)
    # Copy validation bytes with unchanged masks, seeds and roles. No new selection.
    validation = []
    for original in val:
        row = dict(original); row['hashes'] = dict(original['hashes'])
        for key, expected in original['hashes'].items():
            src = Path(original[key]); assert sha(src) == expected
            row[key] = copy_asset(src, DEST / src.relative_to(V1))
        validation.append(row)
    entries = []
    for row in train:
        for condition in ('automatic', 'full_coverage'):
            if condition == 'full_coverage' and row['kind'] == 'identity':
                continue
            repair = 'repair' if condition == 'automatic' else 'full_coverage_repair'
            protect = 'protect' if condition == 'automatic' else 'full_coverage_protect'
            if row[repair+'_pixels'] + row[protect+'_pixels'] == 0:
                continue
            entries.append(dict(id=row['id']+'__'+condition, row_id=row['id'], source=row['source'],
                sampling_group=row['sampling_group'], condition=condition,
                condition_mask=row['automatic'] if condition == 'automatic' else row['full_coverage_condition'],
                repair_mask=row[repair], protect_mask=row[protect],
                role='normal_only' if row['kind']=='identity' else 'repair' if row[repair+'_pixels'] else 'protect_only'))
    # Equal group mass WITHIN each condition/role pool. Mixing pools needs an explicit recipe.
    weights = Counter((e['condition'],e['role'],e['sampling_group']) for e in entries)
    for e in entries:
        e['within_pool_group_weight'] = 1.0 / weights[e['condition'],e['role'],e['sampling_group']]
    for name, data in [('train',train), ('validation',validation), ('manifest',train+validation),
                       ('sources',source_rows), ('training_conditions',entries), ('review_decisions',reviews)]:
        write(DEST/(name+'.json'),data)
    for name in ('validation_reservation.json','test_reserve.json','overlap_audit.json'):
        copy_asset(OLD/name, DEST/name)
    copy_asset(OUT/'grouping_audit.json',DEST/'grouping_audit.json')
    counts = dict(reviewed_sources=571, accepted_sources=sum(s['status']=='accepted' for s in source_rows),
        quarantined_sources=sum(s['status']!='accepted' for s in source_rows), train_rows=len(train),
        identity_rows=sum(r['kind']=='identity' for r in train), degraded_rows=sum(r['kind']!='identity' for r in train),
        automatic_roles=dict(Counter(r['automatic_role'] for r in train)),
        full_coverage_repair_rows=sum(r['full_coverage_repair_pixels']>0 for r in train),
        automatic_no_hit_rescued=sum(r['repair_pixels']==0 and r['full_coverage_repair_pixels']>0 for r in train),
        condition_entries=len(entries), condition_pools=dict(Counter(e['condition']+':'+e['role'] for e in entries)),
        validation_sources=len({r['source'] for r in validation}), validation_rows=len(validation),
        test_reserve=len(read(OLD/'test_reserve.json')), accepted_sampling_groups=len({r['sampling_group'] for r in train}))
    protocol = dict(schema='sdxl_effective_supervision_v2', counts=counts, acceptance_policy=POLICY,
        criterion='Ordinary viewing without conspicuous damage; minor grain/dust/fine traces allowed. Obvious local defects excluded.',
        review_scope='535 working targets displayed at384; 36 rechecked at512. Assistant visual triage, not human gold.',
        method='fixed hard010 detector -> original SDXL Inpainting + LoRA',
        method_lock_sha256=sha(ROOT/'configs/research_method_lock.json'),
        validation_policy='Unchanged 29-source development set / 116 cases from v1. Source-macro aggregation. Not historically blind.',
        reserved_sources_policy='61 remain reserved; historical use was already found, so no virgin-test claim.',
        mask_contract='All roles exclude uncertain reference. Effective damage requires RGB delta>2/255 AND alpha support. Weak alpha pixels are neither repair nor protect. Full coverage is an oracle training condition, never detector output.',
        integration='Use role-aware loader and masked objectives. Legacy trainer does not consume these roles; this release is not wired into a training run.',
        sampling='Sample condition/role pool, then sampling group, then source/case. Within-pool weights give equal group mass; mix ratios deliberately unset.',
        training_started=False, detector_rerun=False, production_changed=False,
        next_training_precision='CUDA BF16 autocast; FP32 master parameters, optimizer states, reductions and VAE encoding',
        manifest_sha256=sha(DEST/'manifest.json'), review_sha256=sha(DEST/'review_decisions.json'),
        conditions_sha256=sha(DEST/'training_conditions.json'),
        validation_v1_manifest_sha256=sha(V1/'validation.json'),
        implementation_sha256={str(Path(__file__).relative_to(ROOT)):sha(__file__)})
    write(DEST/'protocol.json',protocol); write(OUT/'release_summary.json',protocol)
    cards=[]
    for s in source_rows:
        target = DEST/'train'/s['id']/'target.png' if s['status']=='accepted' else Path(s['target'])
        mask = DEST/'train'/s['id']/'trusted_reference.png'
        cards.append('<article data-status="'+s['status']+'"><h3>'+s['id']+' — '+s['status']+'</h3><img loading="lazy" src="'+target.as_uri()+'">'+
                     ('<img loading="lazy" src="'+mask.as_uri()+'">' if mask.exists() else '')+'<p>'+html.escape(s['review']['notes'])+'</p></article>')
    (DEST/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SDXL监督数据v2</title><style>body{font:16px sans-serif;margin:30px auto;max-width:1100px}article{border-bottom:1px solid #ccc;padding:20px}img{width:45%;margin:1%}</style><h1>SDXL＋LoRA：宽松近干净参考集</h1><p>左：目标参考图；右：白色参与监督，黑色排除。允许细微老化；不是无瑕疵真值。验证集保持v1不变。</p><button onclick="document.querySelectorAll(\'article\').forEach(x=>x.hidden=false)">全部</button> <button onclick="document.querySelectorAll(\'article\').forEach(x=>x.hidden=x.dataset.status!==\'quarantine\')">排除图片</button>'+''.join(cards),encoding='utf-8')
    print(json.dumps(counts,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    build()
