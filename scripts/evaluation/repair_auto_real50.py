"""Fixed 50-photo detector -> predicted mask -> Telea / LaMa comparison.

No hand annotation files, masks, or prior repairs are read by inference.
"""
from pathlib import Path
import os
import sys
import json
import hashlib
import time
import shutil
from collections import Counter
from html import escape
from html.parser import HTMLParser

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
import cv2
from PIL import Image, ImageOps, ImageDraw, ImageFont

OUT = ROOT / 'artifacts/evaluations/auto_real50_20261029'
PRIOR = ROOT / 'artifacts/evaluations/diverse_real50_20261029'
CONFIG = ROOT / 'artifacts/evaluations/native_point_coverage_pilot_20261027/expanded_research_detector.json'
MODEL = ROOT / 'models/base/lama_review/big-lama.pt'
THRESHOLD = .95

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rgb(path):
    return np.array(Image.open(path).convert('RGB'))

def compose(native, work, mask):
    scaled = np.array(Image.fromarray(work).resize((native.shape[1], native.shape[0]), Image.Resampling.BICUBIC))
    result = native.copy()
    result[mask > 0] = scaled[mask > 0]
    return result

def board(arrays, labels, path, width=340):
    thumbs = [ImageOps.contain(Image.fromarray(a), (width-10, 490)) for a in arrays]
    image = Image.new('RGB', (width*len(arrays), max(a.height for a in thumbs)+34), '#faf9f6')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 15)
    for i, (a, label) in enumerate(zip(thumbs, labels)):
        image.paste(a, (i*width+5, 32))
        draw.text((i*width+5, 5), label, fill='#223c35', font=font)
    image.save(path, quality=93)

def freeze():
    assert not OUT.exists(), 'Preserve prior output directory'
    assert shutil.disk_usage(ROOT).free > 4_000_000_000
    rows = read(PRIOR / 'selected_inputs.json')
    # Only input identity metadata is carried forward. No manual annotations.
    keys = ['review_id','dataset_id','source_id','source_url','provider','export_path','export_sha256','content_type','split']
    items = [{k: r[k] for k in keys} for r in rows]
    assert len(items) == len({r['source_id'] for r in items}) == 50
    assert all(r['split'] != 'test' for r in items)
    for r in items:
        assert sha(ROOT / 'MarkedImages' / r['export_path']) == r['export_sha256']
    config = read(CONFIG)
    assert sha(config['checkpoint']) == config['checkpoint_sha256']
    provenance = read(MODEL.parent / 'provenance.json')
    assert sha(MODEL) == provenance['sha256']
    config['threshold'] = THRESHOLD
    OUT.mkdir(parents=True)
    write(OUT / 'detector.json', config)
    write(OUT / 'protocol.json', {
        'question':'User correction: automatic detector must select repair regions for the same 50 photos.',
        'necessity':'Manual selections do not evaluate the requested end-to-end automatic restoration.',
        'pipeline':'complete native RGB -> existing expanded SegFormer -> score>=0.95 -> repair',
        'threshold':THRESHOLD, 'threshold_reason':'Previously retained conservative research comparator, fixed before outputs; not optimized on these 50.',
        'uses_manual_masks':False, 'manual_postprocessing':False, 'new_real_annotations':False,
        'automatic_mask_postprocessing':'none; no dilation, cleanup, face protection, or manual overrides',
        'selection_manifest_sha256':sha(PRIOR/'selected_inputs.json'), 'items':items,
        'detector_config_sha256':sha(OUT/'detector.json'), 'checkpoint_sha256':config['checkpoint_sha256'],
        'detector_implementation_sha256':sha(ROOT/'src/photo_revival/native_zoo_detection.py'),
        'script_sha256':sha(__file__), 'lama':provenance,
        'detector_geometry':'Native RGB, 512 tiles stride384, Hann blend floor0.05; complete image coverage; FP32 deterministic, TF32 off.',
        'repair_geometry':'Same RGB fit longest side<=1024 Lanczos, same predicted mask nearest resize; Telea radius3; LaMa pad8 reflect RGB/zero mask. Bicubic output back to native; exact native predicted-mask writeback.',
        'thin_mask_limit':'Nearest downscale can lose thin detector selections; native-selected pixels lacking roundtrip work-mask support are counted separately, not called repair accuracy.',
        'detail_geometry':'Before repair: native 384-square window with most predicted mask pixels among stride192 grid, ties first; empty mask uses center.',
        'evaluation':'Nonblind qualitative review, no clean references or real damage ground truth; source set already viewed; no success-rate claims.',
        'resources':{'max_photos':50,'max_lama_calls':50,'max_bytes':1_500_000_000,'minimum_free_bytes':2_000_000_000},
        'training_updates':0,'product_default_changed':False,
        'preflight_scope':'Existing experiment_preflight.py assumes fixed synthetic training/development pools; inapplicable to this user-requested real-photo display run. This protocol checks actual 50 identities, files, models, resources and no-training limits.'})
    print('Frozen 50 inputs, automatic threshold0.95, no manual masks.', flush=True)

def detail_box(mask):
    h, w = mask.shape
    side = min(384, h, w)
    if not np.any(mask):
        x, y = (w-side)//2, (h-side)//2
    else:
        xs = sorted(set(list(range(0,w-side+1,192))+[w-side]))
        ys = sorted(set(list(range(0,h-side+1,192))+[h-side]))
        _, x, y = max(((int(np.count_nonzero(mask[y:y+side,x:x+side])), -x, -y) for y in ys for x in xs))
        x, y = -x, -y
    return [x,y,x+side,y+side]

def run():
    import torch
    from photo_revival.native_zoo_detection import NativeZooScratchDetector
    p = read(OUT/'protocol.json')
    assert sha(__file__) == p['script_sha256']
    assert sha(OUT/'detector.json') == p['detector_config_sha256']
    assert sha(MODEL) == p['lama']['sha256']
    assert sha(ROOT/'src/photo_revival/native_zoo_detection.py') == p['detector_implementation_sha256']
    torch.set_num_threads(4); cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.85,0)
    detector = NativeZooScratchDetector(OUT/'detector.json', device='cuda')
    lama = torch.jit.load(MODEL, map_location='cuda').eval()
    records=[]; start=time.monotonic()
    for i, item in enumerate(p['items']):
        folder=OUT/'images'/item['review_id']; folder.mkdir(parents=True, exist_ok=True)
        if (folder/'record.json').exists():
            record=read(folder/'record.json')
            for name, digest in record['hashes'].items(): assert sha(folder/name)==digest
            records.append(record); continue
        source=ROOT/'MarkedImages'/item['export_path']; assert sha(source)==item['export_sha256']
        native=rgb(source); h,w=native.shape[:2]; ts=time.monotonic()
        result=detector.detect_with_details(native)
        assert not result.metadata['uses_annotations']
        mask=(result.score>=THRESHOLD).astype(np.uint8)*255
        assert np.array_equal(mask,result.mask)
        np.savez_compressed(folder/'response.npz',score=result.score)
        Image.fromarray(mask).save(folder/'mask.png')
        detect_seconds=time.monotonic()-ts
        work=Image.fromarray(native); work.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        a=np.array(work); mw=np.array(Image.fromarray(mask).resize(work.size,Image.Resampling.NEAREST))
        Image.fromarray(a).save(folder/'input_work.png'); Image.fromarray(mw).save(folder/'mask_work.png')
        box=detail_box(mask)
        ts=time.monotonic(); tw=cv2.inpaint(a,mw,3,cv2.INPAINT_TELEA)
        ah,aw=a.shape[:2]; called=bool(np.any(mw))
        if called:
            x=np.pad(a.astype(np.float32)/255,((0,(-ah)%8),(0,(-aw)%8),(0,0)),mode='reflect')
            m=np.pad((mw>0).astype(np.float32),((0,(-ah)%8),(0,(-aw)%8)),mode='constant')
            xt=torch.from_numpy(x.transpose(2,0,1).copy())[None].cuda(); mt=torch.from_numpy(m.copy())[None,None].cuda()
            with torch.inference_mode(): y=lama(xt,mt)
            assert torch.isfinite(y).all()
            lw=np.clip(np.rint(y[0,:,:ah,:aw].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
            del xt,mt,y
        else: lw=a.copy()
        repair_seconds=time.monotonic()-ts
        telea, learned=compose(native,tw,mask),compose(native,lw,mask)
        for name, arr in [('telea',telea),('lama',learned)]:
            assert np.array_equal(arr[mask==0],native[mask==0]); Image.fromarray(arr).save(folder/(name+'.png'))
        Image.fromarray(tw).save(folder/'telea_work.png'); Image.fromarray(lw).save(folder/'lama_raw_work.png')
        overlay=native.copy(); overlay[mask>0]=np.rint(native[mask>0]*.4+np.array([255,35,20])*.6).astype(np.uint8)
        Image.fromarray(overlay).save(folder/'overlay.png')
        arrays=[native,overlay,telea,learned]
        board(arrays,['原图','自动检测 · 0.95','自动选区 → Telea','自动选区 → LaMa'],folder/'comparison.jpg')
        l,t,r,b=box
        board([z[t:b,l:r] for z in arrays],['原图局部','自动选区（红）','Telea','LaMa'],folder/'detail.jpg')
        top,bottom=Image.open(folder/'comparison.jpg'),Image.open(folder/'detail.jpg')
        review=Image.new('RGB',(1360,top.height+bottom.height+28),'#faf9f6')
        ImageDraw.Draw(review).text((8,3),item['review_id'],font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18),fill='#223c35')
        review.paste(top,(0,28));review.paste(bottom,(0,top.height+28));review.save(folder/'review.jpg',quality=92)
        support=np.array(Image.fromarray(mw).resize((w,h),Image.Resampling.NEAREST))>0
        files=['response.npz','mask.png','mask_work.png','input_work.png','telea.png','lama.png','telea_work.png','lama_raw_work.png','overlay.png','comparison.jpg','detail.jpg','review.jpg']
        record={'review_id':item['review_id'],'dataset_id':item['dataset_id'],'source_id':item['source_id'],
                'mask_pixels':int(np.count_nonzero(mask)),'coverage':float((mask>0).mean()),'work_mask_pixels':int(np.count_nonzero(mw)),
                'native_selected_without_roundtrip_work_support':int(np.count_nonzero((mask>0)&~support)),
                'detail_roi':box,'detector_seconds':detect_seconds,'repair_seconds':repair_seconds,'lama_called':called,
                'metadata':result.metadata,'outside_mask_unchanged':True,'hashes':{name:sha(folder/name) for name in files}}
        write(folder/'record.json',record);records.append(record)
        print(f'{i+1}/50 {item["review_id"]} auto {record["coverage"]:.2%}, detect {detect_seconds:.1f}s repair {repair_seconds:.1f}s',flush=True)
        assert shutil.disk_usage(ROOT).free>p['resources']['minimum_free_bytes']
    write(OUT/'results.json',records)
    write(OUT/'run_complete.json',{'photos':50,'repairs':100,'lama_calls':sum(r['lama_called'] for r in records),'detector_tiles':sum(len(r['metadata']['tiles']) for r in records),'seconds':time.monotonic()-start,'uses_annotations':False})

def verify():
    p=read(OUT/'protocol.json');records=read(OUT/'results.json');assert len(records)==50
    for item,record in zip(p['items'],records):
        assert item['review_id']==record['review_id']
        f=OUT/'images'/item['review_id'];source=ROOT/'MarkedImages'/item['export_path']
        assert sha(source)==item['export_sha256']
        for name,digest in record['hashes'].items():assert sha(f/name)==digest
        native=rgb(source);mask=np.array(Image.open(f/'mask.png'));a=rgb(f/'input_work.png');mw=np.array(Image.open(f/'mask_work.png'))
        with np.load(f/'response.npz') as archive:score=archive['score']
        assert score.dtype==np.float32 and np.isfinite(score).all() and score.shape==mask.shape
        assert np.array_equal(mask,(score>=THRESHOLD).astype(np.uint8)*255)
        assert np.array_equal(mw,np.array(Image.fromarray(mask).resize((a.shape[1],a.shape[0]),Image.Resampling.NEAREST)))
        tw=cv2.inpaint(a,mw,3,cv2.INPAINT_TELEA);assert np.array_equal(tw,rgb(f/'telea_work.png'))
        for name,work in [('telea',tw),('lama',rgb(f/'lama_raw_work.png'))]:
            output=rgb(f/(name+'.png'));assert np.array_equal(output,compose(native,work,mask));assert np.array_equal(output[mask==0],native[mask==0])
        coverage=np.zeros(mask.shape,np.uint8)
        for l,t,r,b in record['metadata']['tiles']:coverage[t:b,l:r]=1
        assert coverage.all() and record['metadata']['uses_annotations'] is False
    total=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file());assert total<p['resources']['max_bytes']
    write(OUT/'verification.json',{'status':'passed','photos':50,'saved_repairs_verified':100,'automatic_masks_from_saved_scores':50,'complete_native_detector_coverage':True,'outside_mask_unchanged':True,'source_files_unchanged':True,'telea_exact_replays':50,'lama_saved_work_composition_replays':50,'detector_reinference':False,'lama_reinference':False,'artifact_bytes':total})
    print('Verified 50 automatic masks and 100 repairs.',flush=True)

def report():
    p=read(OUT/'protocol.json');records=read(OUT/'results.json')
    assert read(OUT/'verification.json')['status']=='passed'
    notes=read(OUT/'visual_review.json') if (OUT/'visual_review.json').exists() else {}
    # Prior grouping is display metadata only. Never enters detection/repair.
    groups={r['review_id']:r['annotation']['group'] for r in read(PRIOR/'protocol.json')['items']}
    cards=[]
    for item,rec in zip(p['items'],records):
        rid=item['review_id']; group=groups[rid]; original=Path(os.path.relpath(ROOT/'MarkedImages'/item['export_path'],OUT)).as_posix()
        note=notes.get(rid,'结果已生成；尚未完成逐张目视评价。')
        cards.append(f'''<article id="{rid}" data-group="{group}" data-search="{rid.lower()} {item['dataset_id']}"><h2>{rid} <small>{group}</small></h2><p class="meta">{item['dataset_id']} · 自动选中 {rec['coverage']:.2%} · {rec['mask_pixels']:,} 像素</p><p>{escape(note)}</p><a href="images/{rid}/comparison.jpg"><img loading="lazy" src="images/{rid}/comparison.jpg" alt="{rid} 原图、自动检测、Telea、LaMa"></a><details><summary>查看自动选区最密集处的局部放大</summary><a href="images/{rid}/detail.jpg"><img loading="lazy" src="images/{rid}/detail.jpg" alt="{rid} 局部对比"></a></details><p class="meta"><a href="{original}">原图</a> · <a href="images/{rid}/overlay.png">自动检测覆盖图</a> · <a href="images/{rid}/mask.png">自动掩码</a> · <a href="images/{rid}/telea.png">Telea 原尺寸结果</a> · <a href="images/{rid}/lama.png">LaMa 原尺寸结果</a></p></article>''')
    options=''.join(f'<option>{g}</option>' for g in Counter(groups.values()))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>50 张照片 · 自动检测与修复</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f3ee;color:#243936;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}main{max-width:1400px;margin:auto;padding:32px 20px 70px}h1{font-size:40px;line-height:1.3}h2{margin:0;font-size:24px}small{font-size:16px;font-weight:400;margin-left:15px}a{color:#216853}header{padding:15px 0}.banner{background:#e1ebdf;border-left:4px solid #397755;padding:18px 22px;border-radius:8px}.meta{font-size:13px;color:#68776d}.controls{position:sticky;top:0;background:#f1f3eef5;display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:14px 0;z-index:2}select,input,button{font:inherit;padding:8px 12px;border:1px solid #bdcabb;border-radius:8px;background:white;color:#243936}article{background:white;border:1px solid #dae3d7;border-radius:16px;padding:23px;margin:25px 0;scroll-margin-top:90px}article[hidden]{display:none}img{width:100%;height:auto;display:block;border-radius:6px}details{margin:15px 0}summary{cursor:pointer;color:#216853;padding:7px 0}.summary{background:white;padding:20px;border-radius:14px;margin:20px 0}footer{color:#68776d;font-size:14px;margin-top:30px}@media(max-width:700px){main{padding:16px 10px}h1{font-size:30px}article{padding:12px}.controls{position:static}}
</style><main><header><p class="meta">PHOTOREVIVAL / 自动流程 / 2026.10.29</p><h1>让检测器找破损，再修复</h1><p>同样 50 张照片 · 100 张修复结果 · 原图 → 自动检测 → Telea / LaMa</p><div class="banner"><b>本轮所有修复选区均由检测器输出。</b>没有使用上一轮手工掩码，也没有人工补画、删选区或保护人脸。固定使用 expanded 检测器和阈值 0.95；这个阈值沿用此前保守对照，不代表最优。</div></header>
<div class="summary">__SUMMARY__</div><details><summary>处理方式与结果边界</summary><p>检测器对完整原尺寸照片做 512 像素重叠分块推理，拼接分数后直接按 0.95 二值化，不进行膨胀或手工修正。两种修复器使用同一自动掩码和最长边不超过 1024 的输入；结果回原尺寸后只修改自动选区内像素。细选区缩小时可能损失，相关数量记录在 results.json。红色覆盖范围是检测输出，不是真实破损标注或召回率。</p><p>每张四列为原图、自动检测覆盖图、Telea、LaMa。局部窗口由自动选区最密集处确定，没有手工挑选。没有干净参考图，不能计算真实修复准确率。47张单人肖像、1张合照、1张建筑、1张室内；六类分组仅复用上轮图片分类，未参与检测。</p><p><a href="protocol.json">固定方案</a> · <a href="results.json">逐张检测记录</a> · <a href="verification.json">核验结果</a></p></details>
<div class="controls"><label>破损类型 <select id="group"><option value="">全部类型</option>__OPTIONS__</select></label><input id="search" placeholder="搜索 R14 或数据集编号" aria-label="搜索照片"><button id="reset">重置</button><span id="counter">50 / 50 张</span></div>__CARDS__<footer>原图文件与自动选区外像素已核验未变。未训练新模型，未更改产品默认；上一轮手工试修独立保留。</footer></main><script>
const cards=[...document.querySelectorAll('article')],group=document.getElementById('group'),search=document.getElementById('search');function filter(){let n=0;for(const c of cards){const ok=(!group.value||c.dataset.group===group.value)&&c.dataset.search.includes(search.value.trim().toLowerCase());c.hidden=!ok;if(ok)n++;}document.getElementById('counter').textContent=`${n} / 50 张`;}group.addEventListener('change',filter);search.addEventListener('input',filter);document.getElementById('reset').addEventListener('click',()=>{group.value='';search.value='';filter();});
</script></html>'''
    summary=notes.get('_summary','100 张结果已生成并完成文件与像素核验，正在进行视觉检查。')
    page=page.replace('__SUMMARY__',escape(summary)).replace('__OPTIONS__',options).replace('__CARDS__','\n'.join(cards))
    (OUT/'index.html').write_text(page,encoding='utf-8')
    class Audit(HTMLParser):
        def __init__(self):super().__init__();self.links=[];self.count=0
        def handle_starttag(self,tag,attrs):
            a=dict(attrs);self.count+=tag=='article'
            for key in ['src','href']:
                if a.get(key):self.links.append(a[key])
    audit=Audit();audit.feed(page);assert audit.count==50
    assert all((OUT/link).is_file() for link in audit.links)
    write(OUT/'report_verification.json',{'cards':50,'local_links_verified':len(audit.links),'visual_notes':sum(k.startswith('R') for k in notes),'status':'passed'})

if __name__=='__main__':
    {'freeze':freeze,'run':run,'verify':verify,'report':report}[sys.argv[1]]()
