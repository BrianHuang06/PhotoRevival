"""Detection-only review of historical photos, including previously excluded portraits."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,json,hashlib,time,html,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
B=ROOT/'artifacts/evaluations'
PREVIOUS=B/'author_eomt_originals_20261103'
OUT=B/'author_detection_expanded_20261103'
TARGET=[1,2,3,4,5,6,7,9,13]
COLORS={1:[0,185,220],2:[225,45,210],3:[225,190,20],4:[245,45,30],5:[0,145,100],6:[160,105,45],7:[255,150,0],9:[55,100,255],13:[125,75,220]}
NAMES={1:'缺失',2:'剥落',3:'灰尘',4:'划痕',5:'毛发',6:'污物',7:'折痕',9:'裂缝',13:'穿孔'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rgb(path):
    with Image.open(path) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))
def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    broad={r['id']:r for r in read(B/'broad_mild500_20261102/records.json')}
    heavy=read(B/'severe_cases16_20261103/review.json')['cases']
    extras=read(B/'other_heavy_damage7_20261103/review.json')['selected']
    entries=[]
    # Explicitly reinstated, previously excluded dense-wear portraits first.
    restored=['P154','P048','E034','P101','N052','N025','P015','P226']
    ordered=restored+[r['id'] for r in heavy]+[r['id'] for r in extras]
    notes={r['id']:r['title'] for r in heavy+extras}
    for rid in dict.fromkeys(ordered):
        r=broad[rid];entries.append(dict(id=rid,path=r['source'],sha256=r['source_sha256'],kind=r['kind'],groups=['historical_heavy'],title=notes.get(rid,'此前重度破损肖像'),reinstated=rid in restored,source_manifest='broad_mild500_20261102/records.json'))
    for r in read(B/'auto_real50_20261029/protocol.json')['items']:
        entries.append(dict(id=r['review_id'],path=str(ROOT/'MarkedImages'/r['export_path']),sha256=r['export_sha256'],kind=r['content_type'],groups=['original_R50'],title='',reinstated=False,source_manifest='auto_real50_20261029/protocol.json'))
    for r in read(PREVIOUS/'protocol.json')['items']:
        entries.append(dict(**r,groups=['previous_24'],title='',reinstated=False))
    unique={};items=[]
    for r in entries:
        assert Path(r['path']).is_file() and sha(r['path'])==r['sha256']
        if r['sha256'] in unique:
            old=unique[r['sha256']];old['aliases']=sorted(set(old['aliases']+[r['id']]));old['groups']=sorted(set(old['groups']+r['groups']));continue
        r['aliases']=[r['id']];r['id']='D'+str(len(items)+1).zfill(3)
        with Image.open(r['path']) as im:r['size']=list(im.size)
        unique[r['sha256']]=r;items.append(r)
    protocol=dict(items=items,count=len(items),model=read(PREVIOUS/'download_complete.json'),runner_sha256=sha(__file__),shared_inference_sha256=sha(ROOT/'scripts/evaluation/infer_author_eomt.py'),display=dict(scratch_only=[4],related_damage=TARGET,colors=COLORS,opacity=.55),inference='Same pinned float32 author EoMT-DINOv3 and 512 longest-edge processor, unpad then resize semantic scores and argmax; no threshold tuning, morphology or assistant masks.',cache_policy='Reuse prior class maps only for exact source hash and identical pinned model/inference implementation, with file hash verification.',restoration=False,training=False,default_changed=False,limits=['Automatic predicted labels, not verified ground truth.','No accuracy/recall estimate without reliable labels.','Dense wear may be predicted as Peel or Material loss instead of Scratch; show both scratch-only and related classes.','All photos previously viewed, author training exposure unknown; not a blind benchmark.','Native original content is shown, but inference uses author default downscaled 512 input.'])
    write(OUT/'protocol.json',protocol)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    for start in range(0,len(items),24):
        subset=items[start:start+24];canvas=Image.new('RGB',(240*6,275*((len(subset)+5)//6)),'#f7f5ee');d=ImageDraw.Draw(canvas)
        for i,r in enumerate(subset):
            im=ImageOps.contain(Image.fromarray(rgb(r['path'])),(230,240));x=i%6*240;y=i//6*275
            canvas.paste(im,(x+(240-im.width)//2,y+30+(240-im.height)//2));d.text((x+4,y+3),r['id']+' / '+','.join(r['aliases']),font=font,fill='#24332e')
        canvas.save(OUT/f'inputs_{start//24+1}.jpg',quality=92)
    print('PREPARED',len(items),'unique photos;',sum('historical_heavy' in r['groups'] for r in items),'historically heavy;',sum(r['reinstated'] for r in items),'explicitly reinstated',flush=True)
def detect():
    p=read(OUT/'protocol.json');assert sha(__file__)==p['runner_sha256']
    assert sha(ROOT/'scripts/evaluation/infer_author_eomt.py')==p['shared_inference_sha256']
    # Import the already-verified inference helper; its main is never invoked.
    from scripts.evaluation.infer_author_eomt import semantic_scores
    import torch,transformers
    from transformers import AutoImageProcessor,AutoModelForUniversalSegmentation
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    modelpath=Path(p['model']['path'])
    for name,expected in p['model']['sha256'].items():assert sha(modelpath/name)==expected
    assert read(PREVIOUS/'geometry_verification.json')['passed']
    processor=AutoImageProcessor.from_pretrained(modelpath,local_files_only=True)
    model,loading=AutoModelForUniversalSegmentation.from_pretrained(modelpath,local_files_only=True,output_loading_info=True)
    assert not any(loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys'])
    model=model.to('cuda').float().eval().requires_grad_(False)
    previous=read(PREVIOUS/'protocol.json');assert previous['author_runner_sha256']==p['shared_inference_sha256']
    cache={r['sha256']:PREVIOUS/'images'/r['id'] for r in previous['items']}
    write(OUT/'runtime.json',dict(transformers=transformers.__version__,torch=torch.__version__,dtype='float32',processor=processor.to_dict(),class_labels=model.config.id2label,model_revision=p['model']['revision'],padding_geometry_verified=str(PREVIOUS/'geometry_verification.json')))
    for i,row in enumerate(p['items']):
        f=OUT/'images'/row['id'];f.mkdir(parents=True,exist_ok=True)
        if (f/'record.json').exists():continue
        start=time.monotonic();assert sha(row['path'])==row['sha256'];a=rgb(row['path']);cached=cache.get(row['sha256'])
        if cached:
            assert sha(cached/'author_classes.png')==read(cached/'author_detection.json')['classes_sha256']
            pred=np.array(Image.open(cached/'author_classes.png'))
        else:
            inputs=processor(images=Image.fromarray(a),return_tensors='pt').to('cuda')
            with torch.inference_mode():
                outputs=model(**inputs);scores=semantic_scores(outputs)
                pred=processor.unpad_image(scores,[a.shape[:2]],processor.size)[0].argmax(0).cpu().numpy().astype(np.uint8)
            del inputs,outputs,scores
        assert pred.shape==a.shape[:2] and pred.max()<=16
        Image.fromarray(pred).save(f/'classes.png');Image.fromarray((pred==4).astype(np.uint8)*255).save(f/'scratch_mask.png')
        counts=np.bincount(pred.ravel(),minlength=17).tolist()
        write(f/'record.json',dict(id=row['id'],aliases=row['aliases'],source_sha256=row['sha256'],size=[a.shape[1],a.shape[0]],class_pixels=counts,scratch_fraction=counts[4]/pred.size,related_damage_fraction=sum(counts[c] for c in TARGET)/pred.size,cached_from=str(cached) if cached else None,classes_sha256=sha(f/'classes.png'),scratch_mask_sha256=sha(f/'scratch_mask.png'),seconds=time.monotonic()-start))
        print('DETECT',i+1,'/',len(p['items']),row['id'],','.join(row['aliases']),'scratch',round(counts[4]/pred.size*100,2),'%',flush=True)
def overlay(a,pred,ids):
    v=a.copy()
    for c in ids:
        m=pred==c;v[m]=np.rint(.45*a[m]+.55*np.array(COLORS[c])).astype(np.uint8)
    return v
def board(arrays,labels,path):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
    thumbs=[ImageOps.contain(Image.fromarray(a),(550,760)) for a in arrays];h=max(x.height for x in thumbs)
    canvas=Image.new('RGB',(570*len(arrays),h+56),'#f8f7f2');d=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(zip(thumbs,labels)):
        d.text((570*i+10,12),label,font=font,fill='#24332e');canvas.paste(im,(570*i+(570-im.width)//2,48+(h-im.height)//2))
    canvas.save(path,quality=94)
def report():
    p=read(OUT/'protocol.json');cards=[];records=[]
    for row in p['items']:
        rid=row['id'];f=OUT/'images'/rid;a=rgb(row['path']);pred=np.array(Image.open(f/'classes.png'));r=read(f/'record.json');records.append(r)
        scratch=overlay(a,pred,[4]);damage=overlay(a,pred,TARGET)
        Image.fromarray(a).save(f/'original.jpg',quality=95);Image.fromarray(scratch).save(f/'scratch_overlay.jpg',quality=95);Image.fromarray(damage).save(f/'damage_overlay.jpg',quality=95)
        board([a,scratch,damage],['原图','划痕类别（红色）','相关破损（按类别着色）'],f/'comparison.jpg')
        board([a,scratch],['原图','划痕类别（红色）'],f/'scratch_comparison.jpg')
        board([a,damage],['原图','相关破损（按类别着色）'],f/'damage_comparison.jpg')
        tag='此前重度案例' if 'historical_heavy' in row['groups'] else ('早期肖像/混合样本' if 'original_R50' in row['groups'] else '上一轮对照')
        names=' / '.join(row['aliases']);title=html.escape(row.get('title',''))
        distribution='；'.join(f'{NAMES[c]} {r["class_pixels"][c]/(r["size"][0]*r["size"][1]):.2%}' for c in TARGET if r['class_pixels'][c]) or '未选中这些类别'
        cards.append(f'<article id="{rid}" data-heavy="{int("historical_heavy" in row["groups"])}" data-portrait="{int("portrait" in row["kind"])}" data-query="{rid} {names} {title}"><h2>{rid} · {names} {title}</h2><p>{tag} · 原图 {r["size"][0]} × {r["size"][1]} · 红色划痕覆盖 {r["scratch_fraction"]:.2%}</p><a class="board-link" href="images/{rid}/comparison.jpg"><img class="board" data-folder="images/{rid}" src="images/{rid}/comparison.jpg" loading="lazy" alt="{rid} 原图与自动检测整图对比"></a><p><a href="images/{rid}/original.jpg">原图大图</a> · <a href="images/{rid}/scratch_overlay.jpg">红色划痕大图</a> · <a href="images/{rid}/damage_overlay.jpg">相关破损大图</a> · <a href="images/{rid}/scratch_mask.png">划痕黑白掩膜</a></p><details><summary>各类别覆盖范围</summary><p>{distribution}</p><p>范围大小不是准确率，未标出也不等于没有破损。</p></details></article>')
    legend=' '.join(f'<span style="display:inline-block;margin-right:16px"><b style="color:rgb{tuple(COLORS[c])}">■</b> {NAMES[c]}</span>' for c in TARGET)
    header=f'<h1>作者检测器：{len(records)} 张原有照片自动标记</h1><p>包含此前排除的密集划伤、厚白斑、剥落和边缘磨损人物肖像。本轮只检测，不修复、不增强、不训练，也没有人工补画。</p><p>三列依次是原图、<strong>仅模型判为 Scratch 的划痕（红色）</strong>、相关破损分类图。折痕、裂缝或剥落可能被分到其他类别，不能把它们一律算作划痕；同时展示以便区分类别混淆和真正漏检。</p><p>{legend}</p><p>保持上一轮作者模型和坐标对齐修正；默认缩放至 512 再推理，展示回原图尺寸。预测是候选标记，不是可靠人工标签或修复成功率。</p><p><a href="reviewed.html">先看重点案例与观察</a></p><div class="controls"><label>范围 <select id="filter"><option value="all">全部照片</option><option value="heavy">此前重度案例</option><option value="portrait">人物肖像/合照</option></select></label> <label>显示 <select id="mode"><option value="comparison">三列对比</option><option value="scratch_comparison">原图＋仅划痕</option><option value="damage_comparison">原图＋相关破损</option></select></label> <label>找编号 <input id="search" placeholder="如 R01、P154、D001"></label> <span id="count"></span></div>'
    style='<style>body{font:17px/1.65 system-ui;background:#f4f2ec;color:#24332e;margin:24px}article{background:white;padding:20px;margin:24px 0}img{display:block;width:100%;height:auto}a{color:#176954}p{max-width:1250px}.controls{position:sticky;top:0;padding:12px;background:#f4f2ecf5;border:1px solid #ddd;z-index:1}input,select{font:inherit;padding:5px;max-width:220px}article[hidden]{display:none}</style>'
    js='''<script>const cards=[...document.querySelectorAll('article')];function update(){let n=0;const f=document.querySelector('#filter').value,q=document.querySelector('#search').value.toLowerCase();cards.forEach(c=>{c.hidden=!((f==='all'||c.dataset[f]==='1')&&c.dataset.query.toLowerCase().includes(q));if(!c.hidden)n++});document.querySelector('#count').textContent=n+' 张'}document.querySelector('#filter').addEventListener('change',update);document.querySelector('#search').addEventListener('input',update);document.querySelector('#mode').addEventListener('change',e=>{cards.forEach(c=>{const im=c.querySelector('img'),src=im.dataset.folder+'/'+e.target.value+'.jpg';im.src=src;c.querySelector('.board-link').href=src})});update();</script>'''
    (OUT/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>扩大检测样本：重度肖像与划痕</title>'+style+header+''.join(cards)+js+'</html>',encoding='utf-8')
    write(OUT/'records.json',records);write(OUT/'completion.json',dict(photos=len(records),cached=sum(r['cached_from'] is not None for r in records),new_inference=sum(r['cached_from'] is None for r in records),restoration=False,training=False,visual_review='pending'))
    print('REPORT',len(records),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','detect','report']);args=ap.parse_args();globals()[args.stage]()
