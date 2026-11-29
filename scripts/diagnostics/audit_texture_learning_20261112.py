"""Audit executed donor exposure; prepare a coverage plan, never start training."""
from pathlib import Path
from collections import Counter
import hashlib, html, json, math
from PIL import Image, ImageOps
from scripts.data.generate_restoration_pairs import DEFAULT_TEXTURE_DIR, list_texture_paths

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/data/texture_learning_20261112'
DATA = Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111')
RUN = ROOT / 'artifacts/evaluations/sdxl_train1024_20261111'
LOG = Path('D:/PhotoRevivalData/experiments/sdxl_train1024_20261111/mixed/steps.jsonl')

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def write(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def original_box(meta):
    w,h=meta['original_size'];angle=meta['rotation_degrees']
    l,t,r,b=meta['crop_box_after_rotation']
    rw=h if angle in (90,270) else w
    if meta['horizontal_flip']:l,r=rw-r,rw-l
    if angle==90:box=(w-b,l,w-t,r)
    elif angle==180:box=(w-r,h-b,w-l,h-t)
    elif angle==270:box=(t,h-r,b,h-l)
    else:box=(l,t,r,b)
    assert 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h
    return box

def union_area(boxes):
    xx=sorted({x for b in boxes for x in (b[0],b[2])});area=0
    for x1,x2 in zip(xx,xx[1:]):
        intervals=sorted((b[1],b[3]) for b in boxes if b[0]<=x1 and b[2]>=x2)
        length=0;end=-1
        for a,b in intervals:
            length+=max(0,b-max(a,end));end=max(end,b)
        area+=(x2-x1)*length
    return area

def tiles(w,h):
    side=min(w,h)
    def starts(n):
        count=math.ceil((n-side)/(side*.75))+1
        return [round(i*(n-side)/(count-1)) if count>1 else 0 for i in range(count)]
    return [[x,y,x+side,y+side] for y in starts(h) for x in starts(w)]

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'thumbnails').mkdir(exist_ok=True)
    rows=read(DATA/'train.json');byid={r['id']:r for r in rows}
    schedule=read(RUN/'schedule.json');logs=[json.loads(s) for s in LOG.read_text().splitlines() if s.strip()]
    assert len(logs)==len(schedule)==2272
    for s,l in zip(schedule,logs):assert s['entry_id']==l['id'] and l['sample']==s['index']+1
    sources=sorted({r['dataset_id'] for r in rows});dev=read(Path('D:/PhotoRevivalData/datasets/sdxl_texture_validation_1024_20261111/validation.json'))
    devsources=sorted({r['dataset_id'] for r in dev})
    assert set(sources).isdisjoint(devsources)
    used={};devcounts=Counter(r['degradation'].get('texture',{}).get('filename') for r in dev if r['kind']!='identity')
    for s,l in zip(schedule,logs):
        r=byid[s['row_id']]
        if r['kind']!='degraded':continue
        used.setdefault(r['degradation']['texture']['filename'],[]).append((r,s,l))
    audits=[];planned=[];cards=[];counter=0
    for index,path in enumerate(list_texture_paths(DEFAULT_TEXTURE_DIR)):
        with Image.open(path) as im:
            w,h=im.size
            thumb=ImageOps.contain(im.convert('RGB'),(300,240));thumb.save(OUT/'thumbnails'/(path.stem+'.jpg'),quality=85)
        rr=used.get(path.name,[]);digest=sha(path)
        assert all(r['degradation']['texture']['sha256']==digest for r,_,_ in rr)
        boxes=[original_box(r['degradation']['texture']) for r,_,_ in rr]
        repair=[l for _,_,l in rr if l['repair_area']>0]
        audit=dict(texture=path.name,sha256=digest,original_size=[w,h],executed_pairs=len(rr),
            nonempty_repair_exposures=len(repair),protect_only_exposures=len(rr)-len(repair),
            unique_photo_sources=len({r['source'] for r,_,_ in rr}),levels=dict(Counter(r['level'] for r,_,_ in rr)),
            condition_counts=dict(Counter(s['condition'] for _,s,_ in rr)),
            crop_union_fraction=union_area(boxes)/(w*h),
            crop_union_is_upper_bound_not_supervised_pixel_coverage=True,
            repair_latent_weight_sum=sum(l['repair_area'] for l in repair),
            current_texture_dev_cases=devcounts[path.name])
        audits.append(audit)
        crops=tiles(w,h);assert union_area(crops)==w*h
        views=[dict(mode='full_aspect_preserved',box=[0,0,w,h])]+[dict(mode='overlapping_square',box=b) for b in crops if b!=[0,0,w,h]]
        donor_plan=dict(texture=path.name,texture_sha256=digest,original_path=str(path),donor_weight=1/250,views=[],status='planned_not_rendered')
        for vi,view in enumerate(views):
            variants=[]
            for tone in ('light','dark'):
                train_source=sources[counter%len(sources)];dev_source=devsources[counter%len(devsources)];counter+=1
                variants.append(dict(tone=tone,train_photo_id=train_source,dev_photo_id=dev_source,
                    seed=1200000+counter,dev_seed=2200000+counter,conditional_weight=1/(len(views)*2)))
            donor_plan['views'].append(dict(**view,variants=variants))
        planned.append(donor_plan)
        cards.append(f'<article><img loading="lazy" src="thumbnails/{path.stem}.jpg"><h3>{html.escape(path.name)}</h3><p>训练出现 {len(rr)} 次；有效修补监督 {len(repair)} 次</p><p>原素材裁样并集 {audit["crop_union_fraction"]:.1%}（只是可见范围上界）</p><p>现有纹理验证 {devcounts[path.name]} 例；新计划 {len(views)} 个视图 × 明暗两种</p></article>')
    summary=dict(materials=len(audits),executed_materials=sum(a['executed_pairs']>0 for a in audits),
        materials_with_nonempty_repair=sum(a['nonempty_repair_exposures']>0 for a in audits),
        missing_materials=[a['texture'] for a in audits if not a['executed_pairs']],
        no_repair_materials=[a['texture'] for a in audits if not a['nonempty_repair_exposures']],
        one_or_two_exposures=sum(0<a['executed_pairs']<=2 for a in audits),
        crop_union_below_half=sum(a['crop_union_fraction']<.5 for a in audits),
        crop_union_median=sorted(a['crop_union_fraction'] for a in audits)[len(audits)//2-1:len(audits)//2+1],
        current_texture_validation_materials=sum(a['current_texture_dev_cases']>0 for a in audits),
        planned_views=sum(len(p['views']) for p in planned),planned_train_pairs=counter,planned_dev_pairs=counter,
        training_started=False,planned_assets_rendered=False)
    provenance={str(p):sha(p) for p in [DATA/'train.json',RUN/'schedule.json',LOG,Path(__file__).resolve()]}
    write(OUT/'coverage_audit.json',dict(summary=summary,materials=audits,provenance=provenance))
    write(OUT/'coverage_plan.json',dict(status='draft_data_plan_not_training_protocol',method='original SDXL Inpainting + LoRA; 1024; BF16; fixed hard010',
        render_contract='Normalize continuous donor intensity globally once per donor; preserve aspect and original geometry; no percentile coverage quota or tie-break points. Render at1024. Save exact alpha plus actual-change>=24 repair mask without dilation; exclude untrusted reference. Empty repair pairs must be replaced and reported, never counted as learned.',
        coverage_contract='Every donor has full view plus overlapping tiles covering its entire source rectangle. This guarantees planned geometric exposure, not supervision of every pixel or learned capability. Resampling and trust exclusions must be audited after rendering.',
        sampling_contract='Equal total weight per donor, divided over its views and light/dark variants. Weight is a proposal, not an executed sampler. Supplemental automatic and identity conditions require a separate bounded training protocol.',
        evaluation_contract='Every donor evaluated on source-disjoint development photos using the same renderer/mask policy. This is known-material/new-photo evaluation, not unseen-material generalization. Compare input/current checkpoint/new checkpoint per donor; count degradation and inspect structure, not only averages. Retain real-photo fixed-detector regression.',
        summary=summary,materials=planned,provenance=provenance))
    (OUT/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>划痕素材学习覆盖审计</title><style>body{font:16px/1.6 sans-serif;margin:24px;background:#f5f5f5}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}article{background:white;padding:12px}img{height:240px;max-width:100%;object-fit:contain}p{margin:6px 0}</style><h1>250份划痕素材：训练覆盖与下一版数据计划</h1><p>这是已有训练的审计和新数据计划；未生成新训练配对，也未启动训练。出现过、有监督、学会修复是不同的状态。</p><p><a href="coverage_audit.json">逐素材审计</a> · <a href="coverage_plan.json">全素材采样计划</a></p><main>'+''.join(cards)+'</main></html>',encoding='utf-8')
    write(OUT/'verification.json',dict(passed=True,executed_schedule_matches_logs=True,original_hashes_match_training=True,planned_materials=len(planned),every_material_has_full_geometric_coverage=True,source_split_disjoint=True,training_started=False))
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
