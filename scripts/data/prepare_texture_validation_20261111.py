"""User-material development inputs; no procedural scratches or model selection."""
from pathlib import Path
import hashlib, json, shutil, html, time
import numpy as np
import cv2
import torch
from PIL import Image, ImageOps, ImageDraw
from scripts.data.generate_restoration_pairs import DEFAULT_TEXTURE_DIR
from photo_revival.training.supervision_lora_trainer import read, write, sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector

ROOT=Path(__file__).resolve().parents[2]
OLD=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_validation_v2_20261111')
DEST=Path('D:/PhotoRevivalData/datasets/sdxl_texture_validation_1024_20261111')
OUT=ROOT/'artifacts/data/texture_validation_20261111'
FAMILIES={'fine_texture':['001.jpg','181.jpg'], 'surface_wear':['021.jpg','101.jpg','201.jpg'], 'edge_wear':['081.jpg','141.jpg','221.jpg']}

def synthesize(clean,trust,texture,seed,kind):
    rng=np.random.default_rng(seed)
    with Image.open(texture) as im: donor=ImageOps.exif_transpose(im).convert('L')
    original_size=donor.size;rotation=int(rng.choice([0,90,180,270]));flip=bool(rng.integers(2))
    donor=donor.rotate(rotation,expand=True)
    if flip:donor=ImageOps.mirror(donor)
    # Crop most of the donor, preserving its irregular connected shapes and aspect ratio.
    side=round(min(donor.size)*float(rng.uniform(.85,1.0)))
    x=int(rng.integers(donor.width-side+1));y=int(rng.integers(donor.height-side+1))
    box=[x,y,x+side,y+side];donor=donor.crop(box).resize((1024,1024),Image.Resampling.LANCZOS)
    values=np.asarray(donor,dtype=np.float64);inverted=bool(np.median(values)>127)
    if inverted:values=255-values
    floor=float(np.median(values)+3);ceiling=float(np.percentile(values,99.8))
    if ceiling-floor<5:raise ValueError('Insufficient donor contrast: '+str(texture))
    opacity={'fine_texture':.65,'surface_wear':.72,'edge_wear':.88}[kind]
    alpha=np.rint(np.clip((values-floor)/(ceiling-floor),0,1)*255*opacity).astype(np.uint8)
    alpha[~trust]=0
    colors=[(238,232,216),(32,28,24),(190,171,140)]
    color=colors[int(rng.integers(len(colors)))];a=alpha.astype(np.float64)[...,None]/255
    result=np.rint(clean.astype(np.float64)*(1-a)+np.array(color,dtype=np.float64)*a).astype(np.uint8)
    return result,alpha,np.asarray(donor),dict(texture=dict(original_path=str(texture),filename=texture.name,sha256=sha(texture)),
        original_size=original_size,rotation=rotation,horizontal_flip=flip,crop_box_after_rotation=box,
        polarity_inverted=inverted,background_floor=floor,normalization_ceiling=ceiling,max_opacity=opacity,color_rgb=color,
        seed=seed,blend='float64 continuous donor intensity alpha; no drawn geometry, no exact coverage quota')

def main():
    assert not DEST.exists(),'Do not overwrite a release'
    DEST.mkdir(parents=True);OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    originals={r['dataset_id']:r for r in read(OLD/'validation.json') if r['kind']=='identity'}
    plan=[]
    for sid,r in sorted(originals.items()):
        for kind in ['identity',*FAMILIES]:
            seed=int(hashlib.sha256((sid+kind+'user_texture_v1').encode()).hexdigest()[:8],16)
            files=FAMILIES.get(kind,[])
            plan.append(dict(dataset_id=sid,kind=kind,seed=seed,texture=files[seed%len(files)] if files else None))
    protocol=dict(date='2026-11-11',authorization='User requests own materials for synthetic damaged inputs',
        implementation_sha256=sha(__file__),old_manifest_sha256=sha(OLD/'validation.json'),plan=plan,
        textures={n:sha(DEFAULT_TEXTURE_DIR/n) for names in FAMILIES.values() for n in names},
        resolution=1024,source_split_unchanged=True,training_changed=False,inference_run=False,
        semantics='Synthetic texture-composited development data, not real paired damage or blind test; donor files may also occur in training.',
        selection='8 donor files visually inspected before generation; no model output used to select inputs',
        procedure='same29 references; identity plus3 donor morphology families; continuous intensity alpha, float64 blending')
    write(DEST/'protocol.json',protocol)
    lock=read(ROOT/'configs/research_method_lock.json');detector=NativeZooScratchDetector(ROOT/lock['detector_config'],'cuda')
    rows=[];start=time.monotonic()
    for i,item in enumerate(plan):
        sid=item['dataset_id'];kind=item['kind'];old=originals[sid];folder=DEST/'validation'/sid;folder.mkdir(parents=True,exist_ok=True)
        cid=sid+'_'+kind;sub=folder/cid;sub.mkdir()
        r={k:old[k] for k in ['source','content_group','review_status','target_semantics','geometry']}
        r.update(id=cid,dataset_id=sid,split='validation',kind=kind,seed=item['seed'],resolution=1024,training_authorized=False)
        for key in ['target','trusted_reference','uncertain']:
            path=folder/(key+'.png')
            if not path.exists():shutil.copyfile(old[key],path)
            assert sha(path)==old['hashes'][key];r[key]=str(path)
        clean=np.asarray(Image.open(r['target']).convert('RGB'));trust=np.asarray(Image.open(r['trusted_reference']))>0
        if kind=='identity':inp=clean.copy();alpha=np.zeros((1024,1024),np.uint8);meta=dict(kind='identity',color_rgb=[0,0,0])
        else:
            inp,alpha,donor,meta=synthesize(clean,trust,DEFAULT_TEXTURE_DIR/item['texture'],item['seed'],kind)
            r['sampled_texture']=str(sub/'sampled_texture.png');Image.fromarray(donor).save(r['sampled_texture'])
        support=alpha>0;det=detector.detect_with_details(inp);auto=det.mask>0
        assert det.metadata['threshold']==.1 and not det.metadata['uses_annotations']
        effective=(np.max(np.abs(inp.astype(np.int16)-clean.astype(np.int16)),axis=2)>2)&support&trust
        full=(cv2.dilate(support.astype(np.uint8),np.ones((9,9),np.uint8))>0)&trust
        masks=dict(automatic=auto,alpha_support=support,effective_damage=effective,repair=auto&effective,
            protect=auto&~support&trust,full_coverage_condition=full,full_coverage_repair=full&effective,full_coverage_protect=full&~support&trust)
        for key,array in [('input',inp),('alpha',alpha)]:
            r[key]=str(sub/(key+'.png'));Image.fromarray(array).save(r[key])
        for key,m in masks.items():
            r[key]=str(sub/(key+'.png'));Image.fromarray(m.astype(np.uint8)*255).save(r[key]);r[key+'_pixels']=int(m.sum())
        r['degradation']=meta;r['detector']=det.metadata
        r['automatic_role']='repair_and_protect' if r['repair_pixels'] else 'protect_only' if r['protect_pixels'] else 'no_supervision'
        assets=['input','target','alpha','trusted_reference','uncertain',*masks]+(['sampled_texture'] if kind!='identity' else [])
        r['hashes']={key:sha(r[key]) for key in assets};write(sub/'record.json',r);rows.append(r)
        if (i+1)%16==0:print('Prepared',i+1,'/116',round(time.monotonic()-start),'s',flush=True)
    train=read(Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111/train.json'))
    assert {r['source'] for r in rows}.isdisjoint({r['source'] for r in train})
    assert {r['content_group'] for r in rows}.isdisjoint({r['content_group'] for r in train})
    for r in rows:
        for key,h in r['hashes'].items():assert sha(r[key])==h
        actual=np.asarray(Image.open(r['input']));clean=np.asarray(Image.open(r['target']),dtype=np.float64)
        a=np.asarray(Image.open(r['alpha']),dtype=np.float64)[...,None];color=np.array(r['degradation']['color_rgb'],dtype=np.float64)
        expected=np.rint((clean*(255-a)+color*a)/255).astype(np.uint8)
        assert np.array_equal(actual,expected)
        assert np.array_equal(actual[a[...,0]==0],clean.astype(np.uint8)[a[...,0]==0])
        if r['kind']!='identity':assert r['effective_damage_pixels']>0
    write(DEST/'validation.json',rows)
    verification=dict(passed=True,rows=len(rows),sources=len(originals),texture_cases=87,identity_cases=29,
        independent_recomposition_exact=True,source_and_content_group_overlap=0,outside_alpha_changes=0,
        manifest_sha256=sha(DEST/'validation.json'),protocol_sha256=sha(DEST/'protocol.json'),
        effective_coverage_quantiles=np.quantile([r['effective_damage_pixels']/1024**2 for r in rows if r['kind']!='identity'],[0,.5,1]).tolist())
    write(DEST/'verification.json',verification)
    cards=[]
    for r in rows:
        fields=[('target','近干净参考')]+([('sampled_texture','原素材裁样'),('alpha','实际融合透明度')] if r['kind']!='identity' else [])+[('input','新合成输入')]
        figures=''.join('<figure><a href="'+Path(r[k]).as_uri()+'"><img loading="lazy" src="'+Path(r[k]).as_uri()+'"></a><figcaption>'+label+'</figcaption></figure>' for k,label in fields)
        donor=r['degradation'].get('texture',{}).get('filename','无添加')
        cards.append('<article><h3>'+r['id']+' · '+donor+'</h3><div>'+figures+'</div></article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>原素材合成验证输入</title><style>body{font:16px/1.7 sans-serif;margin:24px;background:#f6f7f8}article{background:white;padding:16px;margin:20px 0}article div{display:flex;gap:10px}figure{flex:1;margin:0;min-width:0}img{width:100%}</style><h1>用原素材重建的1024验证输入</h1><p>29个参考来源，87组原纹理合成＋29组原样保护。没有程序画线；每张附素材裁样和实际透明度。保持原开发来源划分。素材可能与训练共享，因此不是盲测，也不等于真实破损配对。</p><p>本页只有数据输入，尚未在这套输入上重跑模型；旧规则划痕分数不能移用。</p>'+''.join(cards),encoding='utf-8')
    for sid in list(originals)[:2]:
        rr=[r for r in rows if r['dataset_id']==sid and r['kind']!='identity'];canvas=Image.new('RGB',(1536,3*552),'white');draw=ImageDraw.Draw(canvas)
        for j,r in enumerate(rr):
            for k,key in enumerate(['target','sampled_texture','input']):
                im=Image.open(r[key]).convert('RGB').resize((504,504));canvas.paste(im,(k*512,j*552))
                draw.text((k*512+4,j*552+512),key+' '+r['kind']+' '+r['degradation']['texture']['filename'],fill='black')
        canvas.save(OUT/(sid+'_preview.jpg'),quality=96)
    print(json.dumps(verification),flush=True)

if __name__=='__main__':main()
