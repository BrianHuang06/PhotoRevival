"""Native whole-photo, automatic-mask evaluation of the frozen retained scheme."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['HF_HUB_OFFLINE'] = '1'
from pathlib import Path
import sys, json, time, hashlib, html, argparse, collections
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
import cv2, torch
from PIL import Image, ImageOps, ImageDraw, ImageFont
from photo_revival.current_restoration import CurrentRestorationPipeline, CONFIG, HEAD, mild
from scripts.diagnostics.extract_artefact_photos import CLASSES

DATA=ROOT/'data/datasets/artefact'
OUT=ROOT/'artifacts/evaluations/artefact_current_20261103'
Image.MAX_IMAGE_PIXELS=250_000_000
FONT=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def ratio(a,b):return float(a/b) if b else None
def pct(x):return '—' if x is None else f'{x*100:.1f}%'

def board(arrays,labels,path):
    thumbs=[ImageOps.contain(Image.fromarray(a),(550,760)) for a in arrays]
    height=max(im.height for im in thumbs)
    canvas=Image.new('RGB',(570*len(arrays),height+56),'#f8f7f2');draw=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(zip(thumbs,labels)):
        draw.text((570*i+10,12),label,font=FONT,fill='#24332e')
        canvas.paste(im,(570*i+(570-im.width)//2,48+(height-im.height)//2))
    canvas.save(path,quality=94)

def evaluate(row,pipeline):
    folder=OUT/'images'/row['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'record.json').exists():return read(folder/'record.json')
    started=time.monotonic()
    assert sha(ROOT/row['image'])==row['image_sha256']
    assert sha(ROOT/row['annotation'])==row['annotation_sha256']
    with Image.open(ROOT/row['image']) as im:original=im.convert('RGB')
    # No ground-truth mask enters restoration. Read annotations only after inference.
    result=pipeline.run(original,mild_enhancement=False)
    a=np.array(original); repaired=np.array(result['final']);mask=np.array(result['scratch_mask'])
    assert repaired.shape==a.shape
    assert np.array_equal(repaired[mask==0],a[mask==0])
    with Image.open(ROOT/row['annotation']) as im:gt=np.array(im)
    assert gt.shape==mask.shape
    selected=mask>0; damaged=(gt>0)&(gt<16); clean=gt==0
    all_counts=np.bincount(gt.ravel(),minlength=256)
    selected_counts=np.bincount(gt[selected].ravel(),minlength=256)
    changed=np.any(repaired!=a,axis=2)
    changed_counts=np.bincount(gt[changed].ravel(),minlength=256)
    tp=int(selected_counts[1:16].sum());fp=int(selected_counts[0]);positive=int(all_counts[1:16].sum())
    precision=ratio(tp,tp+fp);recall=ratio(tp,positive)
    enhanced=mild(repaired)
    result['final'].save(folder/'own_A.png')
    Image.fromarray(enhanced).save(folder/'mild.png')
    result['scratch_mask'].save(folder/'mask.png')
    board([a,repaired,enhanced],['原图','当前模型修复','当前模型 + 温和增强'],folder/'comparison.jpg')
    truth=a.copy();truth[damaged]=np.rint(a[damaged]*.4+np.array([50,205,95])*.6).astype(np.uint8)
    predicted=a.copy();predicted[selected]=np.rint(a[selected]*.4+np.array([255,45,25])*.6).astype(np.uint8)
    board([a,truth,predicted],['原图','作者破损标注（绿色）','模型自动检测（红色）'],folder/'detection.jpg')
    record=dict(id=row['id'],material=row['material'],image=row['image'],annotation=row['annotation'],
        image_sha256=row['image_sha256'],annotation_sha256=row['annotation_sha256'],size=list(original.size),
        damaged_pixels=positive,clean_pixels=int(all_counts[0]),tp=tp,fp=fp,fn=positive-tp,
        precision=precision,recall=recall,f1=ratio(2*tp,2*tp+fp+positive-tp),
        clean_false_positive_rate=ratio(fp,int(all_counts[0])),
        changed_clean_pixels=int(changed_counts[0]),clean_changed_rate=ratio(int(changed_counts[0]),int(all_counts[0])),
        outside_predicted_mask_changed_pixels=int(np.count_nonzero(changed & ~selected)),
        classes={str(i):dict(name=CLASSES[i],pixels=int(all_counts[i]),detected=int(selected_counts[i]),recall=ratio(int(selected_counts[i]),int(all_counts[i]))) for i in range(1,16)},
        ignored_background_pixels=int(all_counts[255]),predicted_background_pixels=int(selected_counts[255]),
        seconds=round(time.monotonic()-started,2),native_resolution=True,manual_masks=False,training=False,
        hashes={name:sha(folder/name) for name in ['own_A.png','mild.png','mask.png','comparison.jpg','detection.jpg']})
    write(folder/'record.json',record)
    print(f'DONE {row["id"]} {original.size} recall={pct(recall)} precision={pct(precision)} clean changed={pct(record["clean_changed_rate"])} {record["seconds"]}s',flush=True)
    return record

def report():
    inventory=read(DATA/'photo_inventory.json');photos=inventory['photos']
    records=[]
    for row in photos:
        r=read(OUT/'images'/row['id']/'record.json');r['review_id']=row['review_id'];records.append(r)
    tp=sum(r['tp'] for r in records);fp=sum(r['fp'] for r in records);fn=sum(r['fn'] for r in records)
    clean=sum(r['clean_pixels'] for r in records);changed=sum(r['changed_clean_pixels'] for r in records)
    by_class={}
    for i in range(1,16):
        positive=sum(r['classes'][str(i)]['pixels'] for r in records)
        detected=sum(r['classes'][str(i)]['detected'] for r in records)
        by_class[str(i)]=dict(name=CLASSES[i],photo_count=sum(r['classes'][str(i)]['pixels']>0 for r in records),pixels=positive,detected=detected,recall=ratio(detected,positive))
    import csv
    index=ROOT/'MarkedImages/indexes/dataset_index.csv'
    known={r['export_sha256'] for r in csv.DictReader(index.open(encoding='utf-8-sig'))}
    summary=dict(photos=len(records),dataset_records=inventory['total_records'],native_resolution=True,
        precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),
        per_image_mean_recall=float(np.mean([r['recall'] for r in records if r['recall'] is not None])),
        clean_false_positive_rate=ratio(fp,clean),clean_changed_rate=ratio(changed,clean),
        exact_file_hash_overlaps_with_local_dataset=[r['review_id'] for r in records if r['image_sha256'] in known],
        classes=by_class,material_counts=inventory['photo_material_counts'],training=False,
        limits=['All Photo records included, no success cherry-picking. This set is now development/evaluation evidence, not an untouched future test.',
                'No clean restored ground truth: segmentation scores do not measure restoration fidelity or success.',
                'Background 255 ignored; labels 1..15 considered damaged, 0 clean. Broad labels include staining and writing outside the narrow scratch detector scope.',
                'Exact byte hashes do not exclude source or transformed-image overlap. No claim of source-independent blind testing.',
                'Clean changed metric refers to A before enhancement; intentional full-image mild enhancement is excluded.'])
    write(OUT/'summary.json',summary);write(OUT/'results.json',records)
    rows=''.join(f'<tr><td>{html.escape(c["name"])}</td><td>{c["photo_count"]}</td><td>{pct(c["recall"])}</td></tr>' for c in by_class.values() if c['pixels'])
    cards=[]
    for row,r in zip(photos,records):
        folder='images/'+r['id'];image_link=os.path.relpath(ROOT/row['image'],OUT).replace('\\','/')
        cards.append(f'''<article data-material="{html.escape(r['material'])}"><h2>{r['review_id']} · {html.escape(r['material'])}</h2>
        <p>{r['size'][0]} × {r['size'][1]} 原尺寸处理 · 破损检出 {pct(r['recall'])} · 检测精确率 {pct(r['precision'])} · 正常区实际改动 {pct(r['clean_changed_rate'])}</p>
        <p>{html.escape(row['damage_description'])}</p><a href="{folder}/comparison.jpg"><img loading="lazy" src="{folder}/comparison.jpg" alt="整图修复对照"></a>
        <details><summary>查看作者标注与自动检测</summary><img loading="lazy" src="{folder}/detection.jpg"></details>
        <p><a href="{image_link}">原尺寸原图</a> · <a href="{folder}/own_A.png">原尺寸修复</a> · <a href="{folder}/mild.png">原尺寸增强</a></p></article>''')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ARTeFACT · 当前模型完整照片测试</title>
    <style>body{{margin:0;background:#f3f2ec;color:#253c36;font:16px/1.65 system-ui}}main{{max-width:1740px;margin:auto;padding:24px}}article,section{{background:white;padding:20px;margin:24px 0;border-radius:12px}}img{{width:100%;height:auto}}a{{color:#126954}}table{{border-collapse:collapse}}td,th{{padding:6px 20px;text-align:left;border-bottom:1px solid #ddd}}.warning{{background:#fff1d7}}button{{margin:6px;padding:8px 18px;cursor:pointer}}summary{{cursor:pointer}}</style><main>
    <h1>ARTeFACT：{len(records)} 张真实照片，当前模型完整流程</h1>
    <p>原图 → 自动检测 0.1 → Telea → 我们的 A 模型 → 可选温和增强。没有训练，没有把作者标注作为修复掩码。全部照片均按原尺寸分块处理，展示整图。</p>
    <section class="warning"><b>这是当前能力测试，不是成功案例集。</b><p>总体破损检出率 {pct(summary['recall'])}；检测精确率 {pct(summary['precision'])}；作者标为正常的像素中 {pct(summary['clean_changed_rate'])} 被未增强修复结果改变。按全体像素汇总，大图影响较大。</p>
    <p>作者提供破损区域标注，没有无损修复真值。因此不能用这些分数声称照片已经修好。绿色标注包含污渍、褪色等大区域，和划痕检测器的能力范围不同；增强后的变清楚也不等于破损消失。</p></section>
    <details><summary>按破损类型查看检出情况</summary><table><tr><th>类型</th><th>涉及照片</th><th>标注像素检出率</th></tr>{rows}</table></details>
    <p><a href="https://huggingface.co/datasets/danielaivanova/damaged-media">作者数据集</a> · <a href="summary.json">完整统计</a></p>
    <nav><button onclick="filter('')">全部</button>{''.join(f'<button onclick="filter(\'{m}\')">{m}</button>' for m in inventory['photo_material_counts'])}</nav>
    {''.join(cards)}<script>function filter(m){{document.querySelectorAll('article').forEach(a=>a.hidden=!!m&&a.dataset.material!==m)}}</script></main></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    for start in range(0,len(photos),12):
        canvas=Image.new('RGB',(1500,4*350),'#f7f5f0');draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(photos[start:start+12]):
            x,y=j%3*500,j//3*350
            preview=ImageOps.contain(Image.open(OUT/'images'/row['id']/'comparison.jpg'),(490,308))
            canvas.paste(preview,(x,y+35));draw.text((x+5,y+5),row['review_id']+' '+row['material'],font=FONT,fill='#24332e')
        canvas.save(OUT/f'overview_{start//12+1:02d}.jpg',quality=93)
    write(OUT/'completion.json',dict(photos=len(records),complete=True,training=False,visual_review='pending',summary='summary.json'))
    print('COMPLETE '+str(len(records))+' photos',flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    protocol=dict(dataset_revision=read(DATA/'repository.json')['sha'],config=str(CONFIG),config_sha256=sha(CONFIG),head=str(HEAD),head_sha256=sha(HEAD),
        runner_sha256=sha(__file__),runtime_sha256=sha(ROOT/'src/photo_revival/current_restoration.py'),threshold=.1,
        selection='Every record with type=Photo, no outcome filtering',resize=False,native_tile=512,stride=384,
        manual_masks=False,training=False,annotation_use='Evaluation only, loaded after automatic repair',background_id=255,
        clean_id=0,damage_ids=list(range(1,16)),restoration_quality_ground_truth=False)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:write(OUT/'protocol.json',protocol)
    pipeline=CurrentRestorationPipeline()
    seen=set()
    while True:
        for part in sorted((DATA/'photo_inventory_parts').glob('*.json')):
            rows=read(part)['photos']
            for row in rows:
                if row['id'] in seen:continue
                evaluate(row,pipeline);seen.add(row['id'])
        if (DATA/'photo_inventory.json').exists() and (DATA/'download_complete.json').exists():
            inventory=read(DATA/'photo_inventory.json')
            if len(seen)==inventory['photo_count']:break
        time.sleep(10)
    report()

if __name__=='__main__':main()
