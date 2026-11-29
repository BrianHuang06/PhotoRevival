"""Build a versioned supervision package from explicit assistant visual decisions.

No restoration inference or training. Only fixed detector inference creates automatic
masks; labels come from injected changes and separately reviewed reference regions.
"""
from pathlib import Path
import sys,json,csv,hashlib,html
from collections import Counter
import numpy as np
import cv2
from PIL import Image,ImageDraw
from scripts.data.prepare_sdxl_supervision_20261110 import (ROOT,OUT,RELEASE,read,write,sha,image,binary,regions,phash,csvread,csvwrite)
DEST=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_v1_20261110')


def trusted_mask(decision):
    m=np.zeros((512,512),bool)
    for x0,y0,x1,y1 in decision.get('trusted_rectangles',[]):
        assert 0<=x0<x1<=512 and 0<=y0<y1<=512
        m[y0:y1,x0:x1]=True
    for x0,y0,x1,y1 in decision.get('excluded_rectangles',[]): m[y0:y1,x0:x1]=False
    if decision['status']!='accepted': m[:]=False
    return m


def save_mask(path,mask):
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)*255).save(path)
    return str(path)


def check_overlap():
    """Full/crop pHash plus source/group/file/pixel matches. Reserve images not opened."""
    selected=read(OUT/'validation_reservation.json')
    all_rows=csvread(ROOT/'data/work/markedimages_v1/manifest.csv')
    others=[r for r in all_rows if r['split']!='test']
    candidate_hashes={r['id']:(phash(image(r['original'])),phash(image(r['target']))) for r in selected}
    matches=[]; details=[]
    from scripts.data.generate_restoration_pairs import fit_target
    for i,r in enumerate(others):
        path=ROOT/'MarkedImages'/r['export_path']; a=image(path)
        original_hash=sha(path); pixel_hash=hashlib.sha256(a.tobytes()).hexdigest()
        crop,_=fit_target(Image.fromarray(a),512,'crop')
        hashes=(phash(a),phash(np.asarray(crop)))
        details.append(dict(id=r['dataset_id'],source=r['source_id'],content_group=r['content_group'],split=r['split'],
                            original_sha256=original_hash,pixel_sha256=pixel_hash))
        for s in selected:
            distance=min(int(np.count_nonzero(x!=y)) for x in hashes for y in candidate_hashes[s['id']])
            reasons=[]
            if r['source_id']==s['source']: reasons.append('source')
            if r['content_group']==s['content_group']: reasons.append('content_group')
            if original_hash==s['original_sha256']: reasons.append('file_hash')
            if distance<=8: reasons.append('phash_candidate')
            if reasons: matches.append(dict(validation_id=s['id'],other_id=r['dataset_id'],other_split=r['split'],reasons=reasons,distance=distance))
        if (i+1)%300==0: print('Overlap checked',i+1,'/',len(others),flush=True)
    # Also ensure development sources are mutually distinct.
    for i,a in enumerate(selected):
        for b in selected[i+1:]:
            distance=min(int(np.count_nonzero(x!=y)) for x in candidate_hashes[a['id']] for y in candidate_hashes[b['id']])
            if a['source']==b['source'] or a['content_group']==b['content_group'] or distance<=8:
                matches.append(dict(validation_id=b['id'],other_id=a['id'],other_split='development_validation',reasons=['internal_near_duplicate'],distance=distance))
    write(OUT/'overlap_audit.json',dict(compared_non_test_originals=len(others),candidate_sources=len(selected),
        matches=matches,quarantined_ids=sorted({r['validation_id'] for r in matches}),
        policy='Conservatively quarantine all pHash<=8 candidates. pHash is not a proof that all near duplicates are absent.',
        remaining_test_images_opened=False))
    write(OUT/'overlap_reference_inventory.json',details)
    print('Overlap candidates',len(matches),flush=True)


def synthesize(clean,trust,kind,seed):
    rng=np.random.default_rng(seed);alpha=Image.new('L',(512,512));d=ImageDraw.Draw(alpha)
    if kind!='identity':
        width={'bright_thin':2,'dark_thin':3,'white_loss':18}[kind]
        for _ in range(3 if kind!='white_loss' else 2):
            x=int(rng.integers(48,464));y=int(rng.integers(24,150))
            pts=[(int(np.clip(x+rng.integers(-25,26),0,511)),int(min(490,y+k*85))) for k in range(5)]
            d.line(pts,fill=255 if kind=='white_loss' else 220,width=width)
    alpha=np.asarray(alpha).copy();alpha[~trust]=0
    tone=20 if kind=='dark_thin' else 245
    damaged=np.rint(clean*(1-alpha[...,None]/255)+tone*(alpha[...,None]/255)).astype(np.uint8)
    effective=np.max(np.abs(damaged.astype(np.int16)-clean.astype(np.int16)),axis=2)>2
    return damaged,alpha>0,effective


def build():
    if DEST.exists(): raise FileExistsError('Use a new version; destination already exists')
    overlap=read(OUT/'overlap_audit.json');bad=set(overlap['quarantined_ids'])
    decisions=read(OUT/'review_decisions.json'); lookup={r['id']:r for r in decisions}
    train_candidates=read(OUT/'training_review_candidates.json');val_candidates=read(OUT/'validation_reservation.json')
    assert {r['id'] for r in train_candidates+val_candidates}<=set(lookup)
    DEST.mkdir(parents=True)
    from photo_revival.training.method_lock import check_method_lock
    from types import SimpleNamespace
    lock=read(ROOT/'configs/research_method_lock.json')
    method=check_method_lock(SimpleNamespace(base_model=lock['base_model']))
    from photo_revival.native_zoo_detection import NativeZooScratchDetector
    detector=NativeZooScratchDetector(ROOT/lock['detector_config'],'cuda')
    inventory=read(OUT/'supervision_inventory.json');newrows=[];source_rows=[]
    train_ids={r['id'] for r in train_candidates}
    for candidate in train_candidates+val_candidates:
        id_=candidate['id'];decision=lookup[id_];split='train' if id_ in train_ids else 'validation'
        trust=trusted_mask(decision)
        if split=='validation' and id_ in bad: trust[:]=False
        source_row=dict(id=id_,source=candidate['source'],content_group=candidate['content_group'],split=split,
            review=decision,status='accepted' if trust.any() else 'quarantine',overlap_quarantine=id_ in bad,
            target_sha256=sha(candidate['target']))
        source_rows.append(source_row)
        if not trust.any(): continue
        folder=DEST/split/id_;folder.mkdir(parents=True)
        target=folder/'target.png';Image.fromarray(image(candidate['target'])).save(target)
        trust_path=save_mask(folder/'trusted_reference.png',trust)
        unknown_path=save_mask(folder/'uncertain.png',~trust)
        cases=[]
        if split=='train':
            for row in inventory:
                if row['dataset_id']!=id_:continue
                cases.append(dict(id=row['id'],kind=row['kind'],input=row['input'],damage=row['damage'],automatic=row['automatic'],damage_type=row['damage_type']))
        else:
            clean=image(target)
            for kind in ('identity','bright_thin','dark_thin','white_loss'):
                seed=int(hashlib.sha256((id_+':'+kind+':20261110').encode()).hexdigest()[:8],16)
                inp,alpha,effective=synthesize(clean,trust,kind,seed)
                case_dir=folder/kind;case_dir.mkdir()
                inp_path=case_dir/'input.png';Image.fromarray(inp).save(inp_path)
                damage_path=save_mask(case_dir/'alpha_support.png',alpha)
                automatic=detector.detect(inp)>0
                auto_path=save_mask(case_dir/'automatic.png',automatic)
                cases.append(dict(id=id_+'_'+kind,kind=kind,input=str(inp_path),damage=damage_path,automatic=auto_path,damage_type=kind,seed=seed))
        for case in cases:
            case_dir=folder/case['id'];case_dir.mkdir(exist_ok=True)
            inp=image(case['input']);clean=image(target);a=binary(case['automatic']);d=binary(case['damage'])
            delta=np.max(np.abs(inp.astype(np.int16)-clean.astype(np.int16)),axis=2)
            effective=(delta>2)&d
            repair,protect,_=regions(a,d,trust)
            repair &= effective
            assert not np.any((delta>0)&~d),'unexpected outside-support changes'
            full=cv2.dilate(d.astype(np.uint8),np.ones((5,5),np.uint8))>0
            full &= trust
            out=dict(id=case['id'],source=candidate['source'],content_group=candidate['content_group'],split=split,
                kind=case['kind'],damage_type=case['damage_type'],seed=case.get('seed'),
                input=case['input'],target=str(target),automatic=case['automatic'],alpha_support=case['damage'],
                trusted_reference=trust_path,uncertain=unknown_path,
                repair=save_mask(case_dir/'repair.png',repair),protect=save_mask(case_dir/'protect.png',protect),
                effective_damage=save_mask(case_dir/'effective_damage.png',effective & trust),
                full_coverage_condition=save_mask(case_dir/'full_coverage_condition.png',full),
                repair_pixels=int(repair.sum()),protect_pixels=int(protect.sum()),
                missed_effective_pixels=int((effective & trust & ~a).sum()),
                automatic_role='repair_and_protect' if repair.any() else ('protect_only' if protect.any() else 'no_supervision'),
                review_status='assistant_visual_working512',
                target_semantics='reviewed reference content; not guaranteed pristine truth',
                training_authorized=False)
            out['hashes']={k:sha(out[k]) for k in ('input','target','automatic','alpha_support','trusted_reference','uncertain','repair','protect','effective_damage','full_coverage_condition')}
            newrows.append(out)
        print('Prepared',split,id_,len(cases),flush=True)
    train={r['source'] for r in newrows if r['split']=='train'};val={r['source'] for r in newrows if r['split']=='validation'}
    assert train.isdisjoint(val)
    assert {r['content_group'] for r in newrows if r['split']=='train'}.isdisjoint({r['content_group'] for r in newrows if r['split']=='validation'})
    write(DEST/'manifest.json',newrows);write(DEST/'sources.json',source_rows)
    for split in ('train','validation'):
        values=[r for r in newrows if r['split']==split];write(DEST/f'{split}.json',values)
        csvwrite(DEST/f'{split}.csv',[{k:v for k,v in r.items() if k!='hashes'} for r in values])
    counts={split:dict(rows=sum(r['split']==split for r in newrows),sources=len({r['source'] for r in newrows if r['split']==split}),
        roles=dict(Counter(r['automatic_role'] for r in newrows if r['split']==split))) for split in ('train','validation')}
    summary=dict(schema='sdxl_effective_supervision_v1',method=method,counts=counts,
        original_training_sources_audited=571,working_targets_visually_reviewed=len(decisions),
        remaining_training_sources_weak_only=571-len(train),validation_candidates=len(val_candidates),test_reserve=len(read(OUT/'test_reserve.json')),
        source_overlap=0,content_group_overlap=0,training_started=False,restoration_inference_run=False,
        detector_inference_only=True,precision='No new training. Fixed detector uses its historical FP32 inference implementation.',
        quality_scope='Small reviewed development release, not blind test or human gold. Unreviewed training sources remain a weak-reference pool and are not silently trusted.',
        generator_scope='New thin bright/dark lines and white gaps are controlled stress probes, not a representative real-damage distribution.',
        mask_contract='Binary masks at512. automatic is actual fixed detector output. full_coverage_condition is synthetic oracle training/diagnostic support, never an automatic result. repair/protect exclude uncertain; alpha-support pixels with <=2 change are neither effective repair nor normal protection.',
        integration='Role-aware data package. Legacy trainer manifest loader must NOT silently ignore the trusted/uncertain masks. A new authorized training recipe must explicitly consume these masks.',
        validation_policy='Aggregate within source then equally across sources; report repair, selected normal, all effective damage, boundary and per-kind results separately. Existing model results require training-source overlap disclosure.',
        manifest_sha256=sha(DEST/'manifest.json'),review_sha256=sha(OUT/'review_decisions.json'),overlap_sha256=sha(OUT/'overlap_audit.json'),
        implementation_sha256={p.name:sha(p) for p in (Path(__file__),ROOT/'scripts/data/prepare_sdxl_supervision_20261110.py')})
    write(DEST/'protocol.json',summary);write(OUT/'release_summary.json',summary)
    # Local review page, not a published site.
    cards=[]
    for s in source_rows:
        if s['status']!='accepted':continue
        directory=DEST/s['split']/s['id']
        cards.append(f'<article><h3>{s["split"]}: {s["id"]}</h3><img src="{(directory/"target.png").as_uri()}"><img src="{(directory/"trusted_reference.png").as_uri()}"><p>{html.escape(s["review"]["notes"])}</p></article>')
    (DEST/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SDXL supervision v1</title><style>body{font:16px sans-serif;max-width:1100px;margin:30px auto}article{border-bottom:1px solid #ccc;padding:20px}img{width:45%;height:auto;margin:1%}</style><h1>SDXL＋LoRA：有效监督与开发验证集</h1><p>左：512参考图；右：可参与监督的参考区域（白色）。黑色区域不作为正常保护或修补真值。assistant_visual，不是人工金标准。</p>'+''.join(cards),encoding='utf-8')
    print(json.dumps(counts),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='overlap': check_overlap()
    elif sys.argv[1]=='build': build()
    else: raise ValueError('Choose overlap or build')
