"""Reviewed normal ROIs with traceable synthetic-only labels, never repair masks.

0 normal, 1 newly injected visible scratch, 255 unreviewed/ambiguous/ignored.
Pixel coordinates below are source-image normal-region screening, not annotations
of the historical restoration test images. All surrounding pixels stay ignored.
"""
from pathlib import Path
import sys,json,hashlib,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.training.train_single_multiscale_20261103 import read,write,sha
from scripts.training.train_artefact_real import fingerprints
OUT=ROOT/'artifacts/datasets/targeted_normal_pairs_20261103'
DATA=ROOT/'data/datasets/03_Synthetic_Dataset/Train_GT_Clean'
# Rectangles were reviewed on the original full images before generating pairs.
REGIONS=[
 (99,'白色发饰',(220,15,305,108)),(99,'衣领与领结',(60,115,126,176)),(99,'手指与白袖口',(115,162,303,217)),
 (4,'衣领',(138,335,295,461)),(4,'头发高光',(90,61,307,151)),
 (5,'白衣领',(327,168,445,249)),(5,'手指与白布',(40,569,109,672)),
 (63,'吸管与手指',(149,133,252,290)),(63,'吸管与手指',(430,143,519,279)),
 (78,'手指与白袖口',(92,274,259,391)),(78,'头发高光',(55,25,285,140)),
 (13,'细长亮色物体与手指',(249,309,370,413)),(13,'手指与脸部高光',(445,329,520,445)),
 (47,'牙齿与嘴部高光',(282,267,445,362)),(47,'头发高光',(45,89,191,284)),
 (64,'白色发箍',(258,0,346,47)),(64,'白衣领及衣边',(240,79,378,155)),
 (72,'衣服褶皱',(229,274,450,491)),(72,'手指',(233,515,354,570)),
 (102,'白色肩带及勋章',(617,335,827,532)),(102,'手指与袖口',(590,594,722,692)),(102,'首饰与皮肤高光',(330,596,478,689)),
]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'manifest.json').exists(),'Immutable dataset already built'
    previous=read(ROOT/'artifacts/evaluations/expanded_normals_20261103/protocol.json')
    tests=[(r['id'],{'image':r['path']}) for r in previous['comparison']]+[(r['review_id'],r) for r in previous['validation']]
    tests += [('normal_'+k,{'image':r['path']}) for k,r in previous['heldout_normal_sources'].items()]
    tf=[(name,fingerprints(row)) for name,row in tests];sources={};regions=[];samples=[]
    for n in sorted({r[0] for r in REGIONS}):
        path=DATA/f'lrp_img{n}.jpg';f=fingerprints({'image':str(path)})
        near=[name for name,h in tf if min((a^b).bit_count() for a in f for b in h)<=10]
        assert not near,(n,near)
        sources[n]=dict(id=n,path=str(path),sha256=sha(path),split='development' if n in [4,63] else 'train',test_near_matches=near)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    for idx,(n,kind,box) in enumerate(REGIONS):
        rid=f'T{idx+1:02d}';folder=OUT/rid;folder.mkdir(exist_ok=True)
        with Image.open(sources[n]['path']) as im:a=np.array(ImageOps.exif_transpose(im).convert('RGB'))
        h,w=a.shape[:2];x1,y1,x2,y2=box
        assert 0<=x1<x2<=w and 0<=y1<y2<=h
        left=int(np.clip((x1+x2)//2-256,0,max(0,w-512)));top=int(np.clip((y1+y2)//2-256,0,max(0,h-512)))
        patch=a[top:min(top+512,h),left:min(left+512,w)]
        patch=np.pad(patch,((0,512-patch.shape[0]),(0,512-patch.shape[1]),(0,0)),mode='reflect')
        roi=np.zeros((512,512),np.uint8);rx1,ry1,rx2,ry2=x1-left,y1-top,x2-left,y2-top
        roi[ry1:ry2,rx1:rx2]=1
        normal=np.full((512,512),255,np.uint8);normal[roi>0]=0
        Image.fromarray(patch).save(folder/'clean.png');Image.fromarray(normal).save(folder/'normal_labels.png')
        base=dict(region=rid,source_id=n,split=sources[n]['split'],category=kind,clean=f'{rid}/clean.png',roi_labels=f'{rid}/normal_labels.png')
        samples.append(dict(**base,id=rid+'_clean',image=base['clean'],labels=base['roi_labels'],kind='normal_control'))
        previews=[]
        for v in range(8):
            rng=np.random.default_rng(202611030000+idx*100+v);alpha=np.zeros((512,512),np.uint8);paint=np.zeros_like(alpha)
            for j in range(3):
                cx=rng.uniform(rx1+3,rx2-3);cy=rng.uniform(ry1+3,ry2-3);angle=rng.uniform(0,np.pi)
                length=rng.uniform(.5,1.2)*max(rx2-rx1,ry2-ry1);t=np.linspace(-.5,.5,31)
                xy=np.stack([cx+t*length*np.cos(angle),cy+t*length*np.sin(angle)+np.sin((t+.5)*np.pi)*rng.uniform(-5,5)],axis=1)
                layer=np.zeros_like(alpha);cv2.polylines(layer,[np.rint(xy).astype(np.int32)],False,int(rng.choice([100,170,240])),1+v%3)
                layer[roi==0]=0;selected=layer>0;alpha[selected]=layer[selected]
                paint[selected]=int(rng.integers(225,256) if v%2==0 else rng.integers(0,31))
            aa=alpha.astype(np.uint32)[...,None]
            damaged=(((255-aa)*patch.astype(np.uint32)+aa*paint.astype(np.uint32)[...,None]+127)//255).astype(np.uint8)
            visible=(np.max(np.abs(damaged.astype(np.int16)-patch.astype(np.int16)),axis=2)>=3)&(alpha>0)
            labels=normal.copy();labels[(alpha>0)&~visible]=255;labels[visible]=1
            assert visible.sum()>10 and not np.any(damaged[roi==0]!=patch[roi==0])
            assert np.array_equal(damaged[labels==0],patch[labels==0])
            Image.fromarray(damaged).save(folder/f'line_{v}.png');Image.fromarray(labels).save(folder/f'labels_{v}.png')
            np.savez_compressed(folder/f'layer_{v}.npz',alpha=alpha,paint=paint)
            samples.append(dict(**base,id=f'{rid}_line{v}',image=f'{rid}/line_{v}.png',labels=f'{rid}/labels_{v}.png',layer=f'{rid}/layer_{v}.npz',kind='synthetic_scratch',polarity='bright' if v%2==0 else 'dark',scratch_pixels=int(visible.sum())))
            if v in [0,1]:previews.append((damaged,labels))
        # Region-only enlargement is explicitly a training sample preview, not a restoration output.
        canvas=Image.new('RGB',(4*300,350),'#f7f5ee');d=ImageDraw.Draw(canvas)
        inputs=[patch,previews[0][0],previews[1][0],patch.copy()]
        inputs[-1][previews[1][1]==1]=[255,35,25]
        for j,(arr,label) in enumerate(zip(inputs,['正常原始结构','仅加亮划痕','仅加暗划痕','红色：新增划痕标签'])):
            crop=Image.fromarray(arr[ry1:ry2,rx1:rx2]);crop=ImageOps.contain(crop,(286,286))
            canvas.paste(crop,(j*300+(300-crop.width)//2,45+(286-crop.height)//2));d.text((j*300+5,8),label,font=font,fill='#24332e')
        canvas.save(folder/'preview.jpg',quality=95)
        regions.append(dict(**base,source_box=list(box),context_origin=[left,top],native_resolution=True,normal_pixels=int(roi.sum()),normal_review='Assistant visual ROI screening: no obvious damage in selected region; not independent dense gold. Outside ROI ignored.',preview=f'{rid}/preview.jpg'))
    for s in samples:
        s['image_sha256']=sha(OUT/s['image']);s['labels_sha256']=sha(OUT/s['labels'])
    protocol=dict(sources=list(sources.values()),regions=regions,label_map={'0':'reviewed normal','1':'new visible synthetic scratch','255':'ignored'},source_split='Whole source: IDs 4,63 development; remaining sources train. Never split crops from same source.',
        overlap_check='No pHash full/inset/mirrored Hamming <=10 matches against fixed historical/validation/held-normal cases; heuristic is not proof of full independence.',
        limitations=['Sources are existing local photos, not newly collected independent photos. Some were used in previous experiments; development split is held out only for a future run on this new dataset.',
          'Only 10 source photos; 176 variants do not equal 176 independent photos. Bright accessory and cigarette-specific diversity remains limited; straws and small bright objects are proxies.',
          'Synthetic lines are controlled training probes, not realistic full coverage of peeling or abrasion.',
          'Region review may miss subtle pre-existing damage; unreviewed surroundings are ignored, not negative.'],
        training_recommendation='Use 1:1 normal control / synthetic sample within targeted replay; keep real-damage training and existing independent validation. Normalize loss over valid pixels only. Never treat 255 as normal.',
        test_photo_used=False,model_training_performed=False,default_changed=False,runner_sha256=sha(__file__))
    write(OUT/'protocol.json',protocol);write(OUT/'manifest.json',dict(samples=samples))
    counts=dict(source_photos=len(sources),regions=len(regions),normal_controls=len(regions),synthetic_pairs=len(samples)-len(regions),total_inputs=len(samples),splits=dict(collections.Counter(s['split'] for s in samples)),default_changed=False)
    write(OUT/'summary.json',counts)
    cards=''.join(f'<article><h2>{r["region"]} · {r["category"]} · {r["split"]}</h2><p>来源 lrp_img{r["source_id"]}.jpg；审核区域 {r["source_box"]}，周围不参与正常监督。</p><a href="{r["preview"]}"><img src="{r["preview"]}" loading="lazy"></a></article>' for r in regions)
    (OUT/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>定向正常结构配对训练数据</title><style>body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;padding:18px;margin:20px 0}img{width:100%}a{color:#176954}</style><h1>发饰、手指、白衣领：定向配对样本</h1><p>10张现有来源照片、22个审核区域、22个正常对照、176个合成划痕版本。不是新增176张真实破损照片，也不是修复结果。</p><p>每个样本保留原尺寸512上下文；这里只放大展示被监督的训练区域。标签0正常、1新增可见划痕、255忽略。已有发饰、皮肤和衣领不因颜色发白而被标成破损；只标记程序实际增加的划痕。</p><p>按整张来源照片划分训练/开发集；开发集对历史模型不是盲测。原有69张测试照片未加入。本轮仅构建数据，未训练或更改默认方案。</p>'+cards+'</html>',encoding='utf-8')
    print(counts)

if __name__=='__main__':main()
