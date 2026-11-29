"""Apply fixed mild enhancement to all existing own-A outputs; no severity exclusions."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
import cv2
from PIL import Image, ImageOps, ImageDraw, ImageFont
from pilot_global_enhancement import mild, digest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/evaluations'
OUT=BASE/'broad_mild500_20261102'
FONT=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
NAMES={'single_portrait':'人物','group_portrait':'合照','architecture':'建筑','outdoor_scene':'户外','indoor_scene':'室内'}

def board(images,labels,width=440):
    height=min(600,round(images[0].height*width/images[0].width))
    out=Image.new('RGB',(len(images)*(width+10)+10,height+50),'#f7f5ef')
    draw=ImageDraw.Draw(out)
    for j,(im,label) in enumerate(zip(images,labels)):
        thumb=ImageOps.contain(im,(width,height),Image.Resampling.LANCZOS)
        x=10+j*(width+10)
        out.paste(thumb,(x+(width-thumb.width)//2,42+(height-thumb.height)//2))
        draw.text((x,8),label,font=FONT,fill='#24352d')
    return out

def main():
    cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True)
    inputs=[]
    for src,dst in [('expanded_real150_20261102','expanded_real150_own_A_20261102'),('more150_own_A_20261102','more150_own_A_20261102'),('more200_own_A_20261102','more200_own_A_20261102')]:
        inputs += [(r,dst) for r in json.loads((BASE/src/'protocol.json').read_text(encoding='utf-8-sig'))['items']]
    assert len(inputs)==500
    records=[]
    for i,(r,dst) in enumerate(inputs):
        rid=r['review_id'];folder=OUT/rid;folder.mkdir(exist_ok=True)
        src=ROOT/'MarkedImages'/r['export_path'];repair=BASE/dst/rid/'own_A.png'
        sha=[digest(src),digest(repair)]
        original=Image.open(src).convert('RGB');a=Image.open(repair).convert('RGB')
        assert original.size==a.size
        original.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        a=a.resize(original.size,Image.Resampling.LANCZOS)
        arr=np.array(a);enh,params=mild(arr);b=Image.fromarray(enh)
        b.save(folder/'mild.png')
        board([original,a,b],['原图','现有 A 修复','A + 温和增强']).save(folder/'comparison.jpg',quality=94)
        board([original,b],['原图','A + 温和增强'],360).save(folder/'pair.jpg',quality=93)
        change=float(np.mean(np.abs(enh.astype(float)-arr)))
        assert sha==[digest(src),digest(repair)]
        records.append(dict(id=rid,kind=r['content_type'],source=str(src),repair=str(repair),source_sha256=sha[0],repair_sha256=sha[1],params=params,change_not_quality=change,source_class=r.get('dataset_class'),working_size=original.size))
        if (i+1)%50==0:print(f'{i+1}/500',flush=True)
    groups=defaultdict(list)
    for r in records:groups[r['kind']].append(r)
    # Reviewing largest enhancement changes is navigation only, never success ranking.
    candidates=[]
    for kind,rs in groups.items():
        candidates+=sorted(rs,key=lambda r:r['change_not_quality'],reverse=True)[:10]
    for offset in range(0,len(candidates),10):
        sheet=Image.new('RGB',(1000,2800),'#f7f5ef');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(candidates[offset:offset+10]):
            draw.text((12,j*280+4),f'{r["id"]} · {NAMES.get(r["kind"],r["kind"])}',font=FONT,fill='#24352d')
            im=ImageOps.contain(Image.open(OUT/r['id']/'pair.jpg'),(980,245))
            sheet.paste(im,((1000-im.width)//2,j*280+32))
        sheet.save(OUT/f'review_{offset//10+1}.jpg',quality=94)
    (OUT/'records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'review_candidates.json').write_text(json.dumps(candidates,ensure_ascii=False,indent=2),encoding='utf-8')
    buttons='<button data-filter="all">全部500张</button>'+''.join(f'<button data-filter="{k}">{NAMES.get(k,k)} {len(v)}</button>' for k,v in groups.items())
    cards=''.join(f'<article data-kind="{r["kind"]}" id="{r["id"]}"><h2>{r["id"]} · {NAMES.get(r["kind"],r["kind"])}</h2><a href="{r["id"]}/comparison.jpg"><img loading="lazy" src="{r["id"]}/comparison.jpg"></a><a href="{r["id"]}/mild.png">1024尺寸增强结果</a></article>' for r in records)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>500张广范围温和增强</title><style>body{max-width:1500px;margin:auto;padding:20px;background:#f7f5ef;color:#24352d;font:18px/1.7 sans-serif}img{width:100%}article{padding:18px;background:white;margin:24px 0}nav{position:sticky;top:0;background:#f7f5ef;padding:10px;display:flex;gap:10px;flex-wrap:wrap}button{font:inherit;padding:8px}a{color:#176649}[hidden]{display:none}</style><h1>500张：先广范围处理，再按实际效果挑选</h1><p>全部复用既有自动检测和自有A模型修复结果，新增同参数温和增强，不按破损严重程度排除。左原图，中现有A，右A+增强。统一最长边1024，不裁切、不人工补标、没有新训练。500为文件数，不保证500个独立场景；这是结果全集，不是成功榜。</p><p>增强变化幅度只用于安排人工查看，不能代表修得好。明显破损仍在的照片不能因更通透就标作成功。</p><nav>'''+buttons+'</nav>'+cards+'''<script>document.querySelectorAll('button').forEach(b=>b.onclick=()=>document.querySelectorAll('article').forEach(a=>a.hidden=b.dataset.filter!=='all'&&a.dataset.kind!==b.dataset.filter));</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    assert all((OUT/r['id']/'mild.png').is_file() and (OUT/r['id']/'comparison.jpg').is_file() for r in records)
    (OUT/'verification.json').write_text(json.dumps(dict(processed=500,files_verified=True,input_hashes_unchanged=True,severity_exclusions=False,manual_masks=False,new_training=False,new_detector_or_A_inference=False,new_mild_enhancement=True,visual_review='pending',browser_tested=False),indent=2),encoding='utf-8')
    focus_path=ROOT/'docs/restoration_current_focus.json';focus=json.loads(focus_path.read_text(encoding='utf-8'))
    focus.update(user_direction='先广范围修复，再按实际效果挑选展示；严重破损若修得好也可入选。',selection_policy='不按破损程度预先排除，整图改善与正常结构保留优先；局部改善不冒充完整修复。',deferred_examples=[],deferred_types=[],current_gallery=str(OUT/'index.html'),working_example_count=500,working_examples=[r['id'] for r in records])
    focus_path.write_text(json.dumps(focus,ensure_ascii=False,indent=2),encoding='utf-8')
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
