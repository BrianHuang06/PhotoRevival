"""Bounded, non-generative post-restoration luminance trial; no model changes."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/evaluations/annotated_real_repairs_20261118'
OUT = ROOT / 'artifacts/evaluations/degray_trial_20261118'
ARMS = ('new_auto', 'red_only')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')

def enhance(rgb, mask, strength):
    if strength == 0:
        return rgb.copy(), {}
    # Float Lab keeps chroma independent of the luminance adjustment.
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lum = lab[..., 0] * 2.55
    h, w = lum.shape
    valid = np.ones((h, w), bool)
    by, bx = max(1, h // 50), max(1, w // 50)
    valid[:by] = valid[-by:] = False
    valid[:, :bx] = valid[:, -bx:] = False
    valid &= ~mask
    # Mask excludes known damage only; it is not a clean-background oracle.
    samples = lum[valid] if valid.sum() > 100 else lum.ravel()
    lo, hi = np.percentile(samples, [1, 99])
    gain = min(1.20, max(1., 245. / max(float(hi-lo), 1.)))
    midpoint = (hi + lo) / 2
    tone_delta = np.clip((lum-midpoint)*(gain-1), -12, 12)
    l8 = np.rint(lum).clip(0,255).astype(np.uint8)
    local = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8)).apply(l8).astype(np.float32)
    # Apply a smooth adjustment field, not sharpening or synthetic detail.
    delta = cv2.GaussianBlur(np.clip(local-lum, -16,16), (0,0), 2.0)
    delta = np.clip(tone_delta + .65*delta, -18, 18)
    protect = np.minimum(np.minimum(lum/24, (255-lum)/24), 1).clip(0,1)
    lab[..., 0] = np.clip(lum + strength*protect*delta, 0,255) / 2.55
    out = np.rint(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)*255).clip(0,255).astype(np.uint8)
    if np.array_equal(rgb[...,0],rgb[...,1]) and np.array_equal(rgb[...,1],rgb[...,2]):
        out[:] = out[...,0,None]
    return out, dict(percentile1=float(lo), percentile99=float(hi), gain=float(gain), statistics_pixels=int(valid.sum()))

def board(images, path, box=None):
    side = 320 if box is None else 256
    canvas = Image.new('RGB', (side*3,side+28), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    for j, (label,a) in enumerate(zip(('Repair only','Light (0.35)','Medium (0.70)'), images)):
        im=Image.fromarray(a)
        if box is not None:
            im=im.crop(box)
        im.thumbnail((side,side),Image.Resampling.LANCZOS)
        canvas.paste(im,(j*side+(side-im.width)//2,(side-im.height)//2))
        draw.text((j*side+8,side+7),label,fill='black')
    canvas.save(path)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((BASE/'protocol.json').read_text(encoding='utf8'))
    selection=json.loads((BASE/'visual_selection.json').read_text(encoding='utf8'))
    write(OUT/'protocol.json',dict(source_protocol_sha256=sha(BASE/'protocol.json'),script_sha256=sha(__file__),
        cases=38,arms=list(ARMS),strengths={'off':0,'light':.35,'medium':.70},
        method='Float Lab luminance, capped percentile contrast, weak clipped CLAHE delta smoothed sigma2, shadow/highlight attenuation; no sharpening',
        local_contrast=dict(clipLimit=1.5,tileGridSize=[8,8]),max_preblend_luminance_delta=18,
        note='Perceptual degray trial, not physical haze inversion. No clean real GT. Global postprocess intentionally changes pixels outside scratch masks. Frozen repair outputs, no training or promotion.'))
    stats=[]; cards=[]; review=[]
    for case in protocol['cases']:
        cid=case['id']
        for arm in ARMS:
            src=BASE/'outputs'/cid/(arm+'.png')
            source_hash=sha(src)
            rgb=np.array(Image.open(src).convert('RGB'))
            mask=np.array(Image.open(BASE/'outputs'/cid/'red_only_mask.png').convert('L'))>0
            d=OUT/'outputs'/cid/arm; d.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,d/'off.png')
            assert np.array_equal(enhance(rgb,mask,0)[0],rgb)
            images=[rgb]
            for name,strength in [('light',.35),('medium',.70)]:
                a,meta=enhance(rgb,mask,strength); images.append(a)
                dest=d/(name+'.png'); Image.fromarray(a).save(dest)
                assert np.array_equal(np.array(Image.open(dest)),a) and a.shape==rgb.shape
                delta=np.abs(a.astype(float)-rgb.astype(float))
                oldgray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                newgray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
                stats.append(dict(id=cid,role=case['role'],arm=arm,strength=name,source_sha256=source_hash,output_sha256=sha(dest),
                    mean_abs_rgb_change=float(delta.mean()),max_rgb_change=float(delta.max()),
                    new_luma_zero_pixels=int(((newgray==0)&(oldgray>0)).sum()),new_luma_255_pixels=int(((newgray==255)&(oldgray<255)).sum()),
                    changed_pixels=int(np.any(a!=rgb,axis=2).sum()),size=list(Image.open(dest).size),**meta))
            assert sha(src)==source_hash and sha(d/'off.png')==source_hash
            vd=OUT/'comparisons';vd.mkdir(exist_ok=True)
            whole=vd/f'{cid}_{arm}_whole.png';board(images,whole)
            # Center detail for faces/structure plus the prior output-independent labeled crop.
            h,w=rgb.shape[:2]; x=max(0,(w-256)//2); y=max(0,(h-256)//2)
            boxes=[('center',[x,y,min(x+256,w),min(y+256,h)])]
            chosen=next((r for r in selection if r['photo']==cid and r['box'] is not None),None)
            if chosen: boxes.append(('damage',chosen['box']))
            detail=[]
            for kind,box in boxes:
                p=vd/f'{cid}_{arm}_{kind}.png'; board(images,p,box);detail.append(p)
            review.append(dict(id=cid,arm=arm,whole=str(whole),details=[str(p) for p in detail]))
            pics=''.join(f'<details><summary>原生局部 {p.stem.split("_")[-1]}</summary><img loading="lazy" src="comparisons/{p.name}"></details>' for p in detail)
            links=' · '.join(f'<a href="outputs/{cid}/{arm}/{n}.png" download>{t}</a>' for n,t in [('off','仅修复'),('light','轻度'),('medium','中度')])
            cards.append(f'<article data-arm="{arm}" id="{cid}_{arm}"><h2>{cid} · {"自动修复" if arm=="new_auto" else "红色标注修复"}</h2><p>{links}</p><img loading="lazy" src="comparisons/{whole.name}">{pics}</article>')
        print('DONE',cid,flush=True)
    write(OUT/'metrics.json',stats);write(OUT/'visual_selection.json',review)
    # Compact contact sheets retain every photo; detailed review uses original boards.
    for arm in ARMS:
        rr=[r for r in review if r['arm']==arm]
        for start in range(0,len(rr),4):
            rows=rr[start:start+4];sheet=Image.new('RGB',(960,376*len(rows)),'white');draw=ImageDraw.Draw(sheet)
            for j,r in enumerate(rows):
                draw.text((5,j*376+3),r['id']+' '+arm,fill='black');sheet.paste(Image.open(r['whole']),(0,j*376+24))
            sheet.save(OUT/f'review_{arm}_{start//4:02}.jpg',quality=94)
    page='''<!doctype html><meta charset="utf-8"><title>修复后去灰对比</title><style>body{font:16px system-ui;background:#eceef0;color:#222;max-width:1040px;margin:auto;padding:24px}article{background:white;padding:20px;margin:20px 0;border-radius:10px}img{width:100%;height:auto}p{line-height:1.7}select{padding:8px;font:inherit}article[hidden]{display:none}</style><h1>38 张真实照片 · 修复后去灰试验</h1><p>每行从左到右：仅修复 → 轻度去灰 → 中度去灰。两种修复底图分别比较，SDXL＋LoRA、CFG=1、1024 的原有推理结果保持不变。此步骤全图调整亮度，不增加生成细节，也不去除剩余划痕。无干净真值，不能据此声称修复准确率提高。</p><p>点击文字下载原尺寸 PNG，展开局部查看细节。红色标注为空的 12 张，“仅修复”底图就是原图。</p><label>修复底图：<select id="arm"><option value="red_only">按红色标注修复</option><option value="new_auto">新检测器自动修复</option><option value="">全部</option></select></label>'''+''.join(cards)+'''<script>const s=document.querySelector('#arm');function show(){document.querySelectorAll('article').forEach(a=>a.hidden=!!s.value&&a.dataset.arm!==s.value)}s.onchange=show;show()</script>'''
    (OUT/'index.html').write_text(page,encoding='utf8')
    assert len(stats)==152 and len(review)==76
    write(OUT/'verification.json',dict(passed=True,photos=38,base_outputs=76,new_outputs=152,off_exact_identity=True,native_dimensions=True,frozen_inputs_unchanged=True,training=False,production_changed=False,visually_reviewed=False))
    with zipfile.ZipFile(OUT/'degray_photos.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for name in ('outputs','comparisons'):
            for p in sorted((OUT/name).rglob('*.png')):z.write(p,p.relative_to(OUT).as_posix())
        for name in ('index.html','protocol.json','metrics.json','verification.json'):z.write(OUT/name,name)
    with zipfile.ZipFile(OUT/'degray_photos.zip') as z:assert z.testzip() is None
    print('COMPLETE',len(stats),flush=True)

if __name__=='__main__':main()
