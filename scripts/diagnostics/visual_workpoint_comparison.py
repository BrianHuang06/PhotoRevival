"""Frozen paired output inspection of .80/.95, including historical real photos."""
import json, hashlib, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scripts.diagnostics import native_point_workpoints as e
from scripts.diagnostics.experiment_preflight import check
OUT=e.ROOT/'artifacts/evaluations/native_point_visual_comparison_20261029'
read,write,sha=e.read,e.write,e.sha

def font(size=17):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)

def save(a,p):
    p.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(a).save(p)

def roi(a,b,size=160):
    h,w=a.shape[:2];size=min(size,h,w)
    candidates=[(x,y) for y in range(0,h-size+1,max(1,size//2)) for x in range(0,w-size+1,max(1,size//2))]
    x,y=max(candidates,key=lambda p:np.abs(a[p[1]:p[1]+size,p[0]:p[0]+size].astype('int16')-b[p[1]:p[1]+size,p[0]:p[0]+size]).sum())
    return [x,y,x+size,y+size]

def board(images,labels,title,box,path):
    width=320;cols=len(images);canvas=Image.new('RGB',(cols*width,730),'#faf9f6');d=ImageDraw.Draw(canvas)
    d.text((12,8),title,fill='#222',font=font(17))
    for i,(a,label) in enumerate(zip(images,labels)):
        d.text((i*width+12,40),label,fill='#222',font=font(18))
        im=Image.fromarray(a);thumb=ImageOps.contain(im,(312,312));xx=i*width+(width-thumb.width)//2;yy=72+(312-thumb.height)//2
        canvas.paste(thumb,(xx,yy))
        scale=thumb.width/im.width
        d.rectangle((xx+box[0]*scale,yy+box[1]*scale,xx+box[2]*scale,yy+box[3]*scale),outline='#dc482d',width=2)
        d.text((i*width+12,396),'同位置局部（最近邻放大）',fill='#555',font=font(15))
        crop=im.crop(box).resize((312,312),Image.Resampling.NEAREST);canvas.paste(crop,(i*width+4,424))
    canvas.save(path)

def freeze():
    assert not OUT.exists();p=e.frozen();rows=p['rows'];chosen=[]
    sources=sorted({r['source_id'] for r in rows})
    for i,sid in enumerate(sources):
        for held in [False,True]:
            family='soft_pit' if held else ['ragged_chip','granular_flake'][i%2]
            density=['sparse','dense'][(i+int(held))%2]
            candidates=[r for r in rows if r['source_id']==sid and r['kind']=='native_v2' and r['family']==family and r['density']==density and r['condition'] in ('line_then_spot','spot_then_line')]
            chosen.append(min(candidates,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest()))
    cohort=read(e.ROOT/'artifacts/evaluations/segformer_original_pixel_crops_20261024/real_review/cohort.json')['rows']
    real=[r for r in cohort if r['id'] in ['damaged_obvious_000197','damaged_obvious_000759','damaged_obvious_000803']]
    assert len(real)==3 and len(chosen)==24
    for r in real:assert sha(r['path'])==r['sha256']
    plan=dict(p['plan']);plan.update(question='Which of .80/.95 looks better in fixed synthetic pairs and three historical real portraits?',
        decision_if_supported='Retain repair-quality preference with scene-specific failures; no default replacement.',
        decision_if_rejected='Record ambiguity or real transfer failure; no new thresholds or training.',
        necessity='User requests actual outputs after repair-first reanalysis; scalar ranking cannot establish visible residuals or false edits.',
        cache_inputs=[str((e.OUT/'records.jsonl').relative_to(e.ROOT))],
        stop_conditions=['Only24synthetic plus3real inputs, two thresholds, same Telea3; no new grid or training.'],
        resources=dict(estimated_new_bytes=60000000,max_new_bytes=120000000,minimum_free_bytes=5000000000,cache_retention='PNG outputs and limited boards; no score maps, weights or full experiment rerun.'),
        output_directory=str(OUT.relative_to(e.ROOT)))
    errors=check(plan);assert not errors,errors
    protocol=dict(synthetic=chosen,real=real,thresholds=[.8,.95],checkpoint=p['models']['expanded'],
        input_selection='Every12source: one matched family and one held-out appearance; alternate densities/families by sorted source, hash-select layout/order before rendering. Real portraits are fixed historical examples.',
        view_selection='Full images plus highest output-disagreement160px crop. Crop selection uses outputs only and is diagnostic, not representative; full images also inspected.',
        real_inference='Original pixels,512 tiles,384stride,Hann blending from existing NativeZoo adapter; no resizing before inference.',
        review='Assistant nonblind visual comparison; references only for synthetic. Three real photos are historical qualitative checks, not pixel gold or blind test.',
        script_sha256=sha(__file__),records_sha256=sha(e.OUT/'records.jsonl'))
    write(OUT/'plan.json',plan);write(OUT/'protocol.json',protocol);write(OUT/'preflight.json',dict(status='passed',errors=errors))
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'))
    print('Frozen24synthetic +3real paired outputs',flush=True)

def run():
    import cv2,torch
    from photo_revival import detector_zoo_models as models
    from photo_revival.native_zoo_detection import NativeZooScratchDetector
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    assert sha(__file__)==p['script_sha256'];assert sha(e.OUT/'records.jsonl')==p['records_sha256']
    e.frozen();e.old.exp.configure();model=e.old.exp.load_model(p['checkpoint']['checkpoint'])
    previous={(r['id'],r['threshold']):r for r in (json.loads(s) for s in (e.OUT/'records.jsonl').read_text().splitlines()) if r['arm']=='expanded'}
    entries=[];calls=0
    for i,row in enumerate(p['synthetic']):
        x,clean,m=e.old.load(row)
        with torch.inference_mode():scores=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
        calls+=1;results=[];key=f'syn_{i+1:02d}';folder=OUT/key;folder.mkdir()
        save(x,folder/'input.png');save(clean,folder/'reference.png')
        for t in p['thresholds']:
            mask=(scores>=t).astype('uint8')*255;restored=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
            stats=e.old.metrics.measure(x,clean,m,mask)
            for field in stats:assert stats[field]==previous[row['id'],t][field],(row['id'],t,field)
            save(restored,folder/f'restored_{t}.png');save(mask,folder/f'mask_{t}.png');results.append(restored)
        box=roi(*results);title=f'{key} | {row["source_id"]} | {row["family"]} / {row["density"]}'
        board([x,clean,*results],['受损输入','合成前参考','阈值 0.80','阈值 0.95'],title,box,folder/'comparison.png')
        entries.append(dict(key=key,kind='synthetic',row=row,crop=box,title=title))
        print(key,'verified',flush=True)
    del model;torch.cuda.empty_cache()
    detector=NativeZooScratchDetector(e.old.OUT/'expanded_research_detector.json',device='cuda')
    for row in p['real']:
        assert sha(row['path'])==row['sha256'];x=np.asarray(ImageOps.exif_transpose(Image.open(row['path'])).convert('RGB'))
        result=detector.detect_with_details(x);scores=result.score if hasattr(result,'score') else result.scores
        calls+=len(result.metadata['tiles']);key=row['id'];folder=OUT/key;folder.mkdir();save(x,folder/'input.png');outputs=[]
        for t in p['thresholds']:
            mask=(scores>=t).astype('uint8')*255;out=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
            assert np.array_equal(out[mask==0],x[mask==0]);save(out,folder/f'restored_{t}.png');save(mask,folder/f'mask_{t}.png');outputs.append(out)
        box=roi(*outputs);title=f'{key} | 真实照片，无干净参考'
        board([x,*outputs],['原始照片','阈值 0.80','阈值 0.95'],title,box,folder/'comparison.png')
        entries.append(dict(key=key,kind='real',row=row,crop=box,title=title,metadata=result.metadata))
        print(key,'done',flush=True)
    write(OUT/'entries.json',entries)
    write(OUT/'verification.json',dict(status='passed',synthetic_outputs_replayed_exactly=48,real_outputs=6,
        model_calls=calls,training_updates=0,mask_outside_unchanged=True))
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>0.8 / 0.95 实际修复对比</title><style>body{font:16px/1.6 system-ui;max-width:1320px;margin:32px auto;background:#f8f7f4;color:#263342}section{background:white;padding:20px;margin:22px 0}img{max-width:100%;height:auto}a{margin-right:12px}h1{font-size:28px}</style><h1>0.80 与 0.95：同图、同权重、同修复</h1><p>24组合成样本覆盖全部12来源，另含3张历史真实照片。顶部整图，下方是两输出差异最大的局部；局部非随机抽样，须结合整图看。合成前参考可能仍有原生瑕疵。真实图没有干净参考，不能计算真实修复准确率。</p>'
    for v in entries:
        key=v['key'];page+=f'<section id="{key}"><h2>{v["title"]}</h2><img loading="lazy" src="{key}/comparison.png"><p><a href="{key}/input.png">输入原尺寸</a><a href="{key}/restored_0.8.png">0.80原尺寸</a><a href="{key}/restored_0.95.png">0.95原尺寸</a></p></section>'
    (OUT/'index.html').write_text(page+'</html>',encoding='utf8')
    print('Completed',calls,'model calls',flush=True)

if __name__=='__main__':
    import sys
    {'freeze':freeze,'run':run}[sys.argv[1]]()
