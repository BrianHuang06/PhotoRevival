"""Frozen geometry-only spot subset from existing synthetic masks; no inference."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import shutil

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
OUT = ROOT/'artifacts/evaluations/spot_detection_subset_20261027'
PARENT = ROOT/'artifacts/evaluations/telea_residual_pilot_20261018/protocol.json'
AUDIT = ROOT/'artifacts/evaluations/segformer_data_ablation_20261024/training_audit/frozen_audit.json'
RULE = {'visible_difference': 3, 'connectivity': 8, 'point_max_area': 256,
        'point_max_span': 32, 'point_max_bbox_aspect': 3., 'point_min_bbox_fill': .2,
        'area_bins': [9, 64, 256], 'density_radius': 32, 'dense_min_neighbors_including_self': 3,
        'minimum_train_case_components': 20, 'minimum_train_case_pixels': 100,
        'label': 'Geometric point-like visible injected components, not human point-damage taxonomy.'}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def digest(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def image(p,mask=False):
    import numpy as np
    from PIL import Image
    with Image.open(p) as im:return np.array(im.convert('L' if mask else 'RGB'))


def split_components(x,c,support,native_ignore=None):
    import cv2
    import numpy as np
    from scipy.spatial import cKDTree
    diff=x.astype(np.int16)-c.astype(np.int16)
    visible=support & (np.max(abs(diff),axis=2)>=RULE['visible_difference'])
    n,labels,stats,centers=cv2.connectedComponentsWithStats(visible.astype(np.uint8),connectivity=8)
    components=[];keep=[];families=Counter();family_pixels=Counter()
    for k in range(1,n):
        left,top,w,h,area=map(int,stats[k]);aspect=max(w,h)/min(w,h);fill=area/(w*h)
        point=area<=RULE['point_max_area'] and max(w,h)<=RULE['point_max_span'] and aspect<=RULE['point_max_bbox_aspect'] and fill>=RULE['point_min_bbox_fill']
        family='point_like' if point else 'larger_compact' if area>256 and aspect<=3 and fill>=.3 else 'elongated_or_complex'
        families[family]+=1;family_pixels[family]+=area
        if point:
            region=labels[top:top+h,left:left+w]==k
            signed=diff[top:top+h,left:left+w][region].mean()
            components.append({'label':k,'bbox':[left,top,w,h],'area':area,
                'area_bin':'1-9' if area<=9 else '10-64' if area<=64 else '65-256',
                'polarity':'bright' if signed>0 else 'dark' if signed<0 else 'mixed',
                'peak_contrast':int(np.max(abs(diff[top:top+h,left:left+w][region]))),
                'center':centers[k].tolist()});keep.append(k)
    selected=np.isin(labels,keep)
    if components:
        tree=cKDTree([r['center'] for r in components])
        for r,neighbors in zip(components,tree.query_ball_point([r['center'] for r in components],RULE['density_radius'])):
            r['density']='dense' if len(neighbors)>=RULE['dense_min_neighbors_including_self'] else 'sparse'
    native=np.zeros(support.shape,bool) if native_ignore is None else native_ignore
    ignore=(support & ~selected) | (native & ~selected)
    assert not np.any(selected & ignore)
    return selected,ignore,labels,components,{'component_counts':dict(families),'pixel_counts':dict(family_pixels),
        'target_pixels':int(selected.sum()),'ignore_pixels':int(ignore.sum()),'valid_negative_pixels':int((~ignore & ~selected).sum()),
        'area_counts':dict(Counter(r['area_bin'] for r in components)),
        'density_counts':dict(Counter(r['density'] for r in components)),
        'polarity_counts':dict(Counter(r['polarity'] for r in components))}


def native_masks():
    return {r['source_id']:r for r in read(AUDIT)['decisions']}


def arrays(row):
    import numpy as np
    x,c=image(ROOT/row['degraded_path']),image(ROOT/row['clean_path'])
    support=image(ROOT/row['mask_path'],True)>0
    native=image(ROOT/row['native_ignore']['path'],True)>0 if row.get('native_ignore') else np.zeros(support.shape,bool)
    target,ignore,labels,components,counts=split_components(x,c,support,native)
    return x,c,support,native,target,ignore,labels,components,counts


def prepare():
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists()
    parent=read(PARENT);existing=read(ROOT/'artifacts/evaluations/segformer_data_ablation_20261024/protocol.json')
    role_protocol=read(ROOT/'artifacts/evaluations/segformer_geometry_matched_rendering_20261025/protocol.json')
    sources={k:sorted({r['source_id'] for r in rows}) for k,rows in [('train',role_protocol['train']),('selection',role_protocol['evaluation']['development']),('regression',role_protocol['evaluation']['confirmation'])]}
    old_train={r['source_id']:r for r in existing['train']};ignores=native_masks()
    rows=[];refs={rel(PARENT):sha(PARENT),rel(AUDIT):sha(AUDIT)}
    for original in parent['samples']:
        row=dict(original)
        assert row['source_id'] in sources['train' if row['group']=='train' else 'selection']
        row['native_ignore']=None
        if row['source_id'] in old_train:
            assert row['clean_sha256']==old_train[row['source_id']]['clean_sha256'],'Ignore coordinates require identical old512 input'
        if row['source_id'] in ignores:
            ig=ignores[row['source_id']]
            assert sha(ig['ignore_path'])==ig['ignore_sha256']
            row['native_ignore']={'path':rel(ig['ignore_path']),'sha256':ig['ignore_sha256']}
            refs[rel(ig['ignore_path'])]=ig['ignore_sha256']
        for key in ('clean','degraded','mask'):
            path=ROOT/row[key+'_path'];assert sha(path)==row[key+'_sha256'];refs[rel(path)]=sha(path)
        x,c,support,native,target,ignore,labels,components,counts=arrays(row)
        assert x.shape==c.shape==(512,512,3) and support.shape==(512,512)
        assert not np.any(np.any(x!=c,axis=2) & ~support)
        row['counts']=counts;row['target_sha256']=digest(target);row['ignore_sha256']=digest(ignore)
        row['component_signature']=hashlib.sha256(json.dumps(components,sort_keys=True).encode()).hexdigest()
        rows.append(row)
    eligible=[]
    for sid in sorted({r['source_id'] for r in rows if r['group']=='train'}):
        group=[r for r in rows if r['source_id']==sid]
        if len(group)==3 and all(r['counts']['component_counts'].get('point_like',0)>=20 and r['counts']['target_pixels']>=100 for r in group):eligible.append(sid)
    assert len(eligible)>=4
    ranked=sorted(eligible,key=lambda sid:hashlib.sha256(('spot-smallfit-v1:'+sid).encode()).hexdigest())
    selected=ranked[:4];train=[r for r in rows if r['source_id'] in selected];heldout=[r for r in rows if r['group']=='dev']
    assert len(train)==12 and len(heldout)==36
    assert all(r['counts']['target_pixels']>0 for r in heldout)
    plan={'schema':'scratch-experiment-plan-v1','stage':'diagnostic',
        'question':'Do existing synthetic inputs contain a reproducible geometric point-like subset for a four-source fit and twelve-source holdout check?',
        'decision_if_supported':'Freeze geometry subset and two matched small training runs separately.',
        'decision_if_rejected':'Stop preparation; do not invent labels or silently select a different task.',
        'hypothesis_evidence':['artifacts/evaluations/segformer_a_pipeline_check_20261027/interpretation.json'],
        'pipeline':'detect_then_repair','new_real_annotations':False,'historical54_role':'regression_only',
        'teacher_is_ground_truth':False,'source_lineage_check':'Original existing512 release bytes and source roles verified; reused training-ignore masks require exact same decoded coordinate source hash.',
        'label_semantics':RULE,'sources':sources,'sources_verified_against_manifest':True,
        'resources':{'estimated_new_bytes':4000000,'max_new_bytes':12000000,'minimum_free_bytes':5000000000,'cache_retention':'JSON summary and six previews; recreate target/ignore on demand, no floating scores or new image dataset.'},
        'overwrite_historical_outputs':False,'stop_conditions':['Invalid source role/hash/geometry or fewer than four eligible training sources: stop.'],
        'runs':[],'run_count':0,'total_updates':0,'cache_inputs':[rel(PARENT),rel(AUDIT)]}
    errors=check(plan);assert not errors,errors
    write(OUT/'plan.json',plan);write(OUT/'all_source_inventory.json',rows)
    protocol={'rule':RULE,'train_sources':selected,'heldout_sources':sources['selection'],
        'selection':'First four eligible train sources by sha256(spot-smallfit-v1:+source_id); eligibility all three levels>=20 components and>=100 point pixels. No model predictions used.',
        'train':train,'heldout':heldout,'source_roles':sources,
        'shared_texture_limit':'Existing texture library may be shared across sources. Holdout is source-disjoint for this training only, repeatedly used in earlier development, not unseen-texture or real-photo generalization.',
        'geometry_limit':'Geometric point-like classification may include small broken-line fragments; not human damage taxonomy. Larger and elongated visible damage, invisible support and known native uncertainty are ignored.',
        'runner_sha256':sha(__file__),'reference_files':refs}
    write(OUT/'protocol.json',protocol);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n')
    preview=[];font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    chosen=[next(r for r in train if r['source_id']==sid and r['level']=='heavy') for sid in selected]
    chosen += [next(r for r in heldout if r['source_id']==sid and r['level']=='medium') for sid in sources['selection'][:2]]
    for i,row in enumerate(chosen):
        x,c,support,native,y,ignore,*_=arrays(row)
        overlay=x.copy();overlay[ignore]=np.rint(.4*overlay[ignore]+.6*np.array([235,150,20])).astype(np.uint8)
        overlay[y]=np.rint(.35*overlay[y]+.65*np.array([255,35,60])).astype(np.uint8)
        board=Image.new('RGB',(1536,555),'#f2f4f7');draw=ImageDraw.Draw(board)
        for j,(label,arr) in enumerate([('现有输入：'+row['source_id'],x),('红：点状正例；橙：忽略；其余未注入背景',overlay),('合成前参考',c)]):
            draw.text((j*512+5,6),label,font=font,fill='#152034');board.paste(Image.fromarray(arr),(j*512,40))
        path=OUT/'previews'/f'{i+1:02d}.png';path.parent.mkdir(exist_ok=True);board.save(path)
        preview.append({'id':row['id'],'role':'fit' if row['group']=='train' else 'holdout','path':rel(path),'sha256':sha(path)})
    write(OUT/'previews.json',preview)
    summary={'status':'prepared','eligible_train_sources':len(eligible),'selected_train_sources':selected,
        'fit_images':12,'holdout_images':36,'fit_point_pixels':sum(r['counts']['target_pixels'] for r in train),
        'holdout_point_pixels':sum(r['counts']['target_pixels'] for r in heldout),
        'fit_components':sum(r['counts']['component_counts']['point_like'] for r in train),
        'holdout_components':sum(r['counts']['component_counts']['point_like'] for r in heldout),
        'training_updates':0,'model_inference':0,'new_real_labels':0,'free_bytes':shutil.disk_usage(ROOT).free}
    write(OUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':prepare()
