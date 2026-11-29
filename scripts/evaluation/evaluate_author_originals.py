"""Same A repair for old detector and author EoMT, using historical full photos."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,json,time,hashlib,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image,ImageOps
from photo_revival.current_restoration import CurrentRestorationPipeline,CONFIG,HEAD,mild
from scripts.evaluation.evaluate_artefact_current import board
from scripts.evaluation.prepare_author_originals import fps
OUT=ROOT/'artifacts/evaluations/author_eomt_originals_20261103'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare():
    rows=[r for r in read(OUT/'candidates.json') if r['id'] not in ['Q027','P226','E001','Q098','Q012']]
    r=next(r for r in read(ROOT/'artifacts/evaluations/auto_real50_20261029/protocol.json')['items'] if r['review_id']=='R19')
    source=ROOT/'MarkedImages'/r['export_path'];assert sha(source)==r['export_sha256']
    f=fps(source);similar=[]
    for a in read(ROOT/'data/datasets/artefact/photo_inventory.json')['photos']:
        if min((x^y).bit_count() for x in f for y in fps(ROOT/a['image']))<=10:similar.append(a['review_id'])
    with Image.open(source) as im:size=list(im.size)
    rows.insert(1,dict(id='R19',path=str(source),sha256=sha(source),kind='architecture',size=size,artefact_similar=similar,source_manifest='auto_real50_20261029/protocol.json'))
    assert len(rows)==24 and len({r['sha256'] for r in rows})==24 and not any(r['artefact_similar'] for r in rows)
    for r in rows:
        r['kind']={'Q048':'group_portrait','Q092':'outdoor_scene','Q086':'group_portrait'}.get(r['id'],r['kind'])
    p=dict(items=rows,author_model=read(OUT/'model_source.json'),baseline_config=str(CONFIG),baseline_config_sha256=sha(CONFIG),baseline_checkpoint_sha256=read(CONFIG)['checkpoint_sha256'],A_checkpoint=str(HEAD),A_sha256=sha(HEAD),repair_class_ids=[1,2,3,4,5,6,7,9,13],excluded_repair_class_ids=[0,8,10,11,12,14,15,16],author_inference='Official AutoImageProcessor + AutoModelForUniversalSegmentation + semantic postprocess to original size; argmax class membership; no tuned threshold, morphology, hand masks or TTA',baseline_inference='Retained hard010 native512 stride384 Hann',repair='Same CurrentRestorationPipeline.repair at native resolution for both masks',enhancement='Primary comparison none; secondary same mild enhancement on both',training=False,default_changed=False,selection='Historical R02 and R19, three local BOPBTL scratch examples, varied previously reviewed Q and broad-gallery photos; selected before model outputs. Exclude dense worn plate portrait P226 and non-photo-subject diagnostic Q027/E001, reduce repetitive mild controls Q012/Q098.',limits=['No reliable pixel ground truth for this selection; mask coverage is not accuracy or success.', 'No exact or full/inset/mirrored pHash<=10 matches against the 130 ARTeFACT photos; this heuristic does not prove no same-source or author-training overlap.', 'Old photos have historical exposure to our pipeline; not a blind benchmark.', 'Author default preprocessing may downscale photos; this compares actual pipelines, not equal-resolution backbone capacity.'],runner_sha256=sha(__file__),author_runner_sha256=sha(ROOT/'scripts/evaluation/infer_author_eomt.py'))
    write(OUT/'protocol.json',p);print('FROZEN 24 originals',flush=True)
def rgb(row):
    assert sha(row['path'])==row['sha256']
    with Image.open(row['path']) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))
def overlay(a,m):
    v=a.copy();s=m>0;v[s]=np.rint(a[s]*.4+np.array([255,35,20])*.6).astype(np.uint8);return v
def run(stage):
    p=read(OUT/'protocol.json');assert sha(__file__)==p['runner_sha256'];assert sha(CONFIG)==p['baseline_config_sha256'];assert sha(HEAD)==p['A_sha256']
    pipeline=CurrentRestorationPipeline()
    for i,row in enumerate(p['items']):
        folder=OUT/'images'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/(stage+'.json')).exists():continue
        start=time.monotonic();a=rgb(row)
        if stage=='baseline':mask=pipeline.detector.detect(a)
        else:
            dr=read(folder/'author_detection.json');assert sha(folder/'author_mask.png')==dr['mask_sha256'];mask=np.array(Image.open(folder/'author_mask.png'))
        repaired,_=pipeline.repair(a,mask);changed=np.any(repaired!=a,axis=2)
        assert repaired.shape==a.shape and not changed[mask==0].any()
        Image.fromarray(repaired).save(folder/(stage+'_A.png'))
        if stage=='baseline':Image.fromarray(mask).save(folder/'baseline_mask.png');Image.fromarray(a).save(folder/'original.png')
        write(folder/(stage+'.json'),dict(seconds=time.monotonic()-start,mask_fraction=float((mask>0).mean()),changed_pixels=int(changed.sum()),outside_mask_changed=0,mask_sha256=sha(folder/(stage+'_mask.png')),repair_sha256=sha(folder/(stage+'_A.png')),size=[a.shape[1],a.shape[0]]))
        print(stage.upper(),i+1,'/',len(p['items']),row['id'],round(time.monotonic()-start,1),'s',flush=True)
def report():
    p=read(OUT/'protocol.json');records=[];cards=[]
    for row in p['items']:
        rid=row['id'];f=OUT/'images'/rid;a=rgb(row);old=np.array(Image.open(f/'baseline_A.png'));new=np.array(Image.open(f/'author_A.png'));om=np.array(Image.open(f/'baseline_mask.png'));nm=np.array(Image.open(f/'author_mask.png'))
        board([a,old,new],['原图','当前检测器 + A','作者新检测器 + A'],f/'comparison.jpg')
        board([a,overlay(a,om),overlay(a,nm)],['原图','当前自动修复范围','作者自动修复范围'],f/'detection.jpg')
        board([a,mild(old),mild(new)],['原图','当前 + A + 温和增强','作者 + A + 温和增强'],f/'enhanced.jpg')
        pred=np.array(Image.open(f/'author_classes.png'))
        colors=np.array([[0,0,0],[28,230,255],[255,52,255],[255,74,70],[0,137,65],[0,111,166],[163,0,89],[255,165,0],[122,73,0],[0,0,166],[99,255,172],[0,77,67],[143,176,255],[153,125,135],[128,150,147],[246,255,27],[90,0,7]])
        v=a.copy();s=pred>0;v[s]=np.rint(a[s]*.4+colors[pred[s]]*.6).astype(np.uint8);Image.fromarray(v).save(f/'author_all_classes.jpg',quality=94)
        record=dict(id=rid,kind=row['kind'],source=row['path'],baseline=read(f/'baseline.json'),author=read(f/'author.json'),author_detection=read(f/'author_detection.json'));records.append(record)
        links=' · '.join(f'<a href="images/{rid}/{file}">{label}</a>' for file,label in [('original.png','原图'),('baseline_A.png','当前原尺寸结果'),('author_A.png','作者原尺寸结果'),('enhanced.jpg','两边加同样温和增强'),('author_all_classes.jpg','作者全部类别')])
        cards.append(f'<article id="{rid}"><h2>{rid}</h2><p>当前自动修复范围 {record["baseline"]["mask_fraction"]:.2%}；作者 {record["author"]["mask_fraction"]:.2%}。范围大小不是效果评分。</p><p>{links}</p><a href="images/{rid}/comparison.jpg"><img src="images/{rid}/comparison.jpg" loading="lazy"></a><details><summary>查看自动检测对照</summary><img src="images/{rid}/detection.jpg" loading="lazy"></details></article>')
    write(OUT/'records.json',records)
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>作者检测器与当前方案：24 张原有照片</title><style>body{font:17px/1.65 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;padding:20px;margin:24px 0}img{width:100%;height:auto}a{color:#176954}p{max-width:1200px}</style><h1>作者新检测器＋A：原有照片整图对照</h1><p>左：原图；中：当前检测器＋A；右：作者 EoMT-DINOv3＋相同 A。主图未加增强，每张均提供原尺寸结果。无人工掩膜、无训练、默认方案未替换。</p><p>使用作者默认图像预处理和类别预测；划痕、折痕、缺失、剥落、灰尘、毛发、污物、裂缝、穿孔进入修复。文字、印章、贴纸、污渍、烧灼、漏光、背景均不进入修复。类别识别错误仍可能导致误修。</p><p>未发现与 ARTeFACT 照片的文件或近似重复，但无法保证作者未用过同源照片。没有可靠像素标注，不能计算准确率或修复成功率。</p><p><a href="reviewed.html">查看已人工核看的结果与结论</a></p>'+''.join(cards)+'</html>'
    (OUT/'index.html').write_text(page,encoding='utf-8')
    write(OUT/'completion.json',dict(photos=len(records),default_changed=False,training=False,visual_review='pending'))
    print('REPORT COMPLETE',len(records),flush=True)
def main():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','baseline','author','report']);args=ap.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='report':report()
    else:run(args.stage)
if __name__=='__main__':main()
