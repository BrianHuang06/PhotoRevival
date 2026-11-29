"""Local whole-texture overlays for a bounded repair-first matched pilot."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import random
import sys
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
from scripts.training import pilot_native_point_coverage as base
from scripts.diagnostics.experiment_preflight import check

ROOT=base.ROOT
OUT=ROOT/'artifacts/datasets/native_local_abrasion_native_20261029'
MATERIAL_PROTOCOL=ROOT/'data/work/clean_texture_scratch_v4_unfiltered_random/protocol.json'
read,write,sha,digest=base.read,base.write,base.sha,base.digest


@lru_cache(maxsize=1)
def materials(): return read(MATERIAL_PROTOCOL)['texture_pool']


@lru_cache(maxsize=24)
def texture(index):
    with Image.open(materials()[index]['path']) as im:
        im.draft('RGB',(1024,1024))
        im=ImageOps.exif_transpose(im).convert('RGB')
        # Whole material retained; only its working resolution is reduced.
        im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        return np.array(im)


def texture_specs(key, layout):
    seed=base.data.seed('local-abrasion20261029:'+key)
    rng=random.Random(seed);count=rng.choice([2,3]);indices=rng.sample(range(len(materials())),count)
    center=(rng.randint(128,384),rng.randint(128,384));rows=[]
    for index in indices:
        w,h=rng.randint(80,192),rng.randint(80,192)
        if layout=='overlap':
            x=int(np.clip(center[0]+rng.randint(-32,32)-w//2,8,504-w));y=int(np.clip(center[1]+rng.randint(-32,32)-h//2,8,504-h))
        else: x,y=rng.randint(8,504-w),rng.randint(8,504-h)
        rows.append(dict(index=index,name=materials()[index]['name'],box=[x,y,x+w,y+h],turn=rng.randrange(4),flip=rng.choice([False,True])))
    return rows


def overlays(clean, specs, strength):
    output=clean.copy();support=np.zeros(clean.shape[:2],bool)
    for spec in specs:
        x,y,r,b=spec['box'];w,h=r-x,b-y
        tex=Image.fromarray(texture(spec['index'])).rotate(90*spec['turn'],expand=True)
        if spec['flip']:tex=ImageOps.mirror(tex)
        seed=base.data.seed('native-texture-crop:'+spec['name']+str(spec['box'])+str(spec['turn']))
        rng=random.Random(seed)
        xx=rng.randrange(max(1,tex.width-w+1)); yy=rng.randrange(max(1,tex.height-h+1))
        assert tex.width>=w and tex.height>=h
        color=np.array(tex.crop((xx,yy,xx+w,yy+h)))
        gray=cv2.cvtColor(color,cv2.COLOR_RGB2GRAY)
        values=255-gray if float(np.median(gray))>127 else gray
        # Spatial placement feather, not a content threshold or texture filter.
        yy,xx=np.mgrid[:h,:w]
        edge=np.minimum.reduce([xx+1,w-xx,yy+1,h-yy]).astype(np.float32)
        feather=np.sin(np.minimum(edge/12,1)*np.pi/2)**2
        alpha=np.rint(values.astype(np.float64)*(240/255)*strength*feather).clip(0,255).astype(np.uint8)
        output[y:b,x:r]=base.data.blend(output[y:b,x:r],alpha,color)
        support[y:b,x:r]|=alpha>0
    return output,support


def render(job):
    clean,native=base.data.background(job['crop_id'])
    if not job.get('use_abrasion'):
        x,_,visible,anchor=base.arrays(job)
        return x,clean,visible,anchor,dict(support=~anchor&~native,native=native)
    specs=job['textures']; strength=job['strength']
    linealpha,linepaint,_=base.data.old.line_layer({'line_seed':job['line_seed']})
    if job['condition']=='line_then_spot':
        line=base.data.blend(clean,linealpha,linepaint);x,support=overlays(line,specs,strength);support|=linealpha>0
    else:
        x,support=overlays(clean,specs,strength)
        if job['condition']=='spot_then_line':
            x=base.data.blend(x,linealpha,linepaint);support|=linealpha>0
    visible=(np.max(np.abs(x.astype(np.int16)-clean.astype(np.int16)),axis=2)>=3)&support&~native
    anchor=~(support|native)
    assert np.array_equal(x[anchor],clean[anchor]) and not np.any(visible&anchor)
    return x,clean,visible,anchor,dict(support=support,native=native)


def board(images,labels,path,width=270):
    canvas=Image.new('RGB',(width*len(images),width+36),'#faf9f6');d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    for i,(im,label) in enumerate(zip(images,labels)):
        canvas.paste(Image.fromarray(im).resize((width-8,width-8)),(i*width+4,32));d.text((i*width+4,5),label,font=font,fill='#222')
    canvas.save(path)


def prepare():
    assert not OUT.exists()
    p=base.frozen(); oldaudit=read(ROOT/'data/work/clean_texture_scratch_v4_unfiltered_random/audit.json')
    assert len(materials())==250 and len({m['sha256'] for m in materials()})==250
    for m in materials(): assert sha(m['path'])==m['sha256']
    jobs=[];n=0
    for job in p['jobs']['expanded']:
        new=dict(job)
        if job['condition'] not in ('control','line_only'):
            if n%2==0:
                layout='overlap' if (n//2)%2 else 'spread'
                new.update(use_abrasion=True,texture_layout=layout,strength=[.4,.7,1.][(n//2)%3],
                    textures=texture_specs('train:'+job['id'],layout))
            n+=1
        jobs.append(new)
    assert len(jobs)==1280 and sum(j.get('use_abrasion',False) for j in jobs)==320
    crops={c['source_id']:c for c in base.data.crops().values() if c['role']=='development' and c['kind']=='center'}
    evaluation=[]
    for sid in sorted(p['source_roles']['selection']):
        for draw,layout in enumerate(['spread','overlap']):
            for strength in [.4,.7,1.]:
                key=f'{sid}_{layout}_{strength}'
                evaluation.append(dict(id=key,source_id=sid,crop_id=crops[sid]['id'],role='development',use_abrasion=True,
                    condition='spot_only' if draw==0 else 'line_then_spot',line_seed=base.data.seed(sid+':line'),
                    texture_layout=layout,strength=strength,textures=texture_specs('development:'+sid+':'+layout,layout)))
    assert len(evaluation)==72
    plan=read(ROOT/'artifacts/evaluations/local_abrasion_repair_probe_20261029/plan.json')
    plan.update(question='Does localized whole-texture exposure add missing dense/overlapping wear without near-full-image corruption, and is fixed Telea meaningful on its known visible support?',
        necessity='The point recipe lacks this appearance; old v4 has about70% mean changed pixels and failed over-selection. Inspect localized whole-material RGB overlays before training.',
        decision_if_supported='Freeze one equal-budget data-recipe comparison; reuse verified original control.',
        decision_if_rejected='Do not train an unsupported recipe; record missing realism or unsuitable repair assumption.',
        hypothesis_evidence=['artifacts/evaluations/real_left_damage_diagnostic_20261029_verified/findings.json','data/work/clean_texture_scratch_v4_unfiltered_random/audit.json'],
        sources=p['source_roles'],sources_verified_against_manifest=True,actual_evaluated_sources=p['source_roles']['selection'],
        source_lineage_check='Same570/12native crops and native uncertainty as point pilot; whole user texture RGB retained. No new real pixels used for supervision.',
        label_semantics='Known visible injected RGB delta>=3 positives; support minus visible ignored; original uncertain areas ignored; outside support only weak reference, never real clean truth.',
        cache_inputs=[base.rel(MATERIAL_PROTOCOL),base.rel(base.OUT/'protocol.json')],
        stop_conditions=['320new train conditions and72development conditions, fixed two-three textures and placements; no cherry-picking/rejection or extra procedural noise.','No training in this stage; stop on failed hashes/geometry or resource cap.'],
        resources=dict(estimated_new_bytes=15000000,max_new_bytes=30000000,minimum_free_bytes=5000000000,cache_retention='Manifests, scalar audit, eight boards only; streaming generated data, no full RGB dataset copy.'),
        output_directory=base.rel(OUT))
    errors=check(plan);assert not errors,errors
    OUT.mkdir();write(OUT/'plan.json',plan);write(OUT/'preflight.json',dict(status='passed'))
    refs={base.rel(Path(__file__)):sha(Path(__file__)),base.rel(MATERIAL_PROTOCOL):sha(MATERIAL_PROTOCOL),base.rel(base.OUT/'protocol.json'):sha(base.OUT/'protocol.json')}
    write(OUT/'protocol.json',dict(jobs=jobs,evaluation=evaluation,materials=materials(),references=refs,
        raw_material_policy='Uniform sample2or3of250 without content rejection. RGB materials randomly cropped at working-native1024 scale into80-192pixel localized patches (no shrinking into patches),12px cosine edge attenuation, original-color composition. This is a new localized recipe, not a rewrite of v4.',
        rendering_hypothesis='Local native-scale texture patches vs prior small primitives; the full-texture shrink draft lost thin detail and was not trained; not asserted to reproduce real damage perfectly.',
        weak_reference_policy=plan['label_semantics'],source_roles=p['source_roles'],train_replacements=320,
        support_rule='Union of applied nonzero alpha and any retained line support; exact unchanged outside support.',
        previous_v4_coverage={k:v for k,v in oldaudit.items() if 'coverage' in k}))
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'))
    rows=[];cv2.setNumThreads(1)
    for split,group in [('train',[j for j in jobs if j.get('use_abrasion')]),('development',evaluation)]:
        for i,j in enumerate(group):
            x,c,y,anchor,m=render(j)
            row=dict(id=j['id'],source_id=j['source_id'],split=split,visible_fraction=float(y.mean()),support_fraction=float(m['support'].mean()),
                input_sha256=digest(x),target_sha256=digest(y),anchor_sha256=digest(anchor))
            if split=='development':
                restored=cv2.inpaint(x,y.astype(np.uint8)*255,3,cv2.INPAINT_TELEA)
                row.update(input_mse=float(np.mean((x.astype(np.float64)-c)**2)),oracle_visible_mask_mse=float(np.mean((restored.astype(np.float64)-c)**2)))
            rows.append(row)
            if i in [0,80,160,240] and split=='train':
                oldjob=p['jobs']['expanded'][j['step']-1];oldx=base.arrays(oldjob)[0]
                board([c,oldx,x],['原有底图','原碎斑/细线配方','局部纹理磨损配方'],OUT/f'preview_train_{i}.png')
            if split=='development' and i in [0,18,36,54]:
                board([c,x,restored],['合成前弱参考','新增磨损输入','已知可见范围 + Telea'],OUT/f'preview_dev_{i}.png')
            if (i+1)%80==0:print(split,i+1,'verified',flush=True)
    write(OUT/'audit_rows.json',rows)
    summary={s:{key:dict(mean=float(np.mean([r[key] for r in rows if r['split']==s])),min=min(r[key] for r in rows if r['split']==s),max=max(r[key] for r in rows if r['split']==s)) for key in ['visible_fraction','support_fraction']} for s in ['train','development']}
    per={sid:{key:float(np.mean([r[key] for r in rows if r['split']=='development' and r['source_id']==sid])) for key in ['input_mse','oracle_visible_mask_mse']} for sid in p['source_roles']['selection']}
    summary['oracle_by_source']=per;summary['oracle_improving_sources']=sum(v['oracle_visible_mask_mse']<v['input_mse'] for v in per.values())
    summary['input_source_macro_mse']=float(np.mean([v['input_mse'] for v in per.values()]));summary['oracle_source_macro_mse']=float(np.mean([v['oracle_visible_mask_mse'] for v in per.values()]))
    write(OUT/'audit.json',dict(status='pixel_checks_passed_visual_review_pending',summary=summary,conditions_verified=len(rows),training_updates=0,
        limitation='Oracle is not an error bound; source-macro synthetic results do not establish real repair quality. Shared250texture pool across splits; background sources disjoint, not unseen textures.'))
    assert sum(f.stat().st_size for f in OUT.iterdir())<30000000
    print(json.dumps(summary),flush=True)


if __name__=='__main__':prepare()
