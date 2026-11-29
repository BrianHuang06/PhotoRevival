"""Matched detection-only comparison on the requested heavy portrait cases."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch
from PIL import Image,ImageOps
from photo_revival.current_restoration import CONFIG
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.evaluation.evaluate_artefact_current import board
B=ROOT/'artifacts/evaluations';SOURCE=B/'author_detection_expanded_20261103';OLD=B/'author_eomt_originals_20261103';OUT=B/'heavy_detector_comparison_20261103'
TARGET=[1,2,3,4,5,6,7,9,13]
IDS=['D001','D002','D003','D004','D005','D006','D007','D008','D033','D022','D023','D068','D021','D071','D038','D079']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def overlay(a,mask):
    v=a.copy();v[mask]=np.rint(.45*a[mask]+.55*np.array([245,45,30])).astype(np.uint8);return v
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    rows=read(SOURCE/'protocol.json')['items'];rows=[next(x for x in rows if x['id']==rid) for rid in IDS]
    p=dict(items=rows,current_config=str(CONFIG),current_config_sha256=sha(CONFIG),current_checkpoint_sha256=read(CONFIG)['checkpoint_sha256'],author_classes=TARGET,author_source=str(SOURCE),author_model=read(SOURCE/'protocol.json')['model'],selection='Eight reinstated heavy portraits plus four early heavy portraits and four diverse previous controls, fixed before current-detector outputs.',restoration=False,training=False,runner_sha256=sha(__file__),limits=['Current detector is retained hard010, not the unpromoted ARTeFACT finetune.','Author comparison uses all nine repair-target classes, not only Scratch.','No ground truth: coverage and overlap are descriptive, not accuracy/recall.','Compares native512 tiled current pipeline with author default whole-image downscaled512.'])
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    oldp=read(OLD/'protocol.json');assert oldp['baseline_config_sha256']==p['current_config_sha256'];cache={r['sha256']:OLD/'images'/r['id'] for r in oldp['items']}
    detector=NativeZooScratchDetector(CONFIG,'cuda');records=[];cards=[]
    for i,row in enumerate(rows):
        f=OUT/'images'/row['id'];f.mkdir(parents=True,exist_ok=True);assert sha(row['path'])==row['sha256']
        with Image.open(row['path']) as im:a=np.array(ImageOps.exif_transpose(im).convert('RGB'))
        if row['sha256'] in cache:
            cp=cache[row['sha256']];assert sha(cp/'baseline_mask.png')==read(cp/'baseline.json')['mask_sha256'];own=np.array(Image.open(cp/'baseline_mask.png'))>0
        else:own=detector.detect(a)>0
        sf=SOURCE/'images'/row['id'];assert sha(sf/'classes.png')==read(sf/'record.json')['classes_sha256'];classes=np.array(Image.open(sf/'classes.png'));author=np.isin(classes,TARGET)
        assert own.shape==author.shape==a.shape[:2]
        Image.fromarray(own.astype(np.uint8)*255).save(f/'current_mask.png');Image.fromarray(author.astype(np.uint8)*255).save(f/'author_mask.png')
        board([a,overlay(a,own),overlay(a,author)],['原图','我们当前检测器 0.1','作者模型：相同修复类别'],f/'comparison.jpg')
        Image.fromarray(overlay(a,own)).save(f/'current_overlay.jpg',quality=95);Image.fromarray(overlay(a,author)).save(f/'author_overlay.jpg',quality=95)
        record=dict(id=row['id'],aliases=row['aliases'],current_fraction=float(own.mean()),author_fraction=float(author.mean()),intersection_pixels=int((own&author).sum()),current_only_pixels=int((own&~author).sum()),author_only_pixels=int((author&~own).sum()),current_mask_sha256=sha(f/'current_mask.png'),author_mask_sha256=sha(f/'author_mask.png'),cached=row['sha256'] in cache)
        write(f/'record.json',record);records.append(record);print(i+1,row['id'],row['aliases'],'current',round(own.mean()*100,2),'author',round(author.mean()*100,2),flush=True)
        rid=row['id'];cards.append(f'<article><h2>{rid} / {" / ".join(row["aliases"])}</h2><p>标记范围：我们 {own.mean():.2%}；作者 {author.mean():.2%}。不是准确率或检出率。</p><a href="images/{rid}/comparison.jpg"><img src="images/{rid}/comparison.jpg" loading="lazy"></a><p><a href="images/{rid}/current_overlay.jpg">我们标记大图</a> · <a href="images/{rid}/author_overlay.jpg">作者标记大图</a></p></article>')
    write(OUT/'records.json',records)
    (OUT/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>重度肖像：我们的检测器与作者模型</title><style>body{font:17px/1.65 system-ui;background:#f4f2ec;color:#24332e;margin:24px}article{background:white;padding:20px;margin:24px 0}img{width:100%;height:auto}a{color:#176954}</style><h1>16 张整图直接检测对照</h1><p>左：原图；中：我们当前 hard010 检测器；右：作者模型的九类修复目标（含划痕、折痕、裂缝、剥落、缺失等）。两边相同红色和透明度；不修复、不增强、不调阈值。</p><p>作者右列不只显示 Scratch，也包括 Fold、Peel 等，避免因类别不同造成不公平比较。其 Staining 等非修复类别不在右列中；完整分类仍可在上一轮页面查看。</p><p>我们的推理使用原尺寸重叠分块，作者使用默认整图最长边512。本轮比较实际方案，不证明哪个模型结构更强。没有可靠像素标注，不能把标记多当成准确。</p>'+''.join(cards)+'</html>',encoding='utf-8')
    write(OUT/'completion.json',dict(photos=16,restoration=False,training=False,default_changed=False,visual_review='pending'))
if __name__=='__main__':main()
