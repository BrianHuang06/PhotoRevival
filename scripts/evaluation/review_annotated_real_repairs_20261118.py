"""Independently verify outputs; build portable real-photo comparison gallery."""
import json,hashlib,argparse,html,zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import uniform_filter
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/annotated_real_repairs_20261118'
ARMS=('old_auto','new_auto','red_only')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb(p):return np.asarray(Image.open(p).convert('RGB'))
def mask(p):return np.asarray(Image.open(p).convert('L'))>0
def crop(m,k=256):
    h,w=m.shape;s=uniform_filter(m.astype('float32'),size=min(k,h,w),mode='constant');y,x=np.unravel_index(s.argmax(),s.shape)
    x=max(0,min(w-k,int(x)-k//2));y=max(0,min(h-k,int(y)-k//2));return [x,y,min(x+k,w),min(y+k,h)]
def overlay(a,m):
    b=a.copy();b[m]=(a[m]*.4+np.array([255,0,0])*.6).astype('uint8');return b
def board(panels,path,box):
    k=256;can=Image.new('RGB',(k*len(panels),k+24),'white');draw=ImageDraw.Draw(can)
    for j,(name,a) in enumerate(panels):
        im=Image.fromarray(a)
        if box:im=im.crop(box)
        else:im.thumbnail((k,k))
        can.paste(im,(j*k,0));draw.text((j*k+3,k+4),name,fill='black')
    can.save(path)
def pages(rr,prefix):
    for i in range(0,len(rr),3):
        rows=rr[i:i+3];can=Image.new('RGB',(1536,len(rows)*304),'white');draw=ImageDraw.Draw(can)
        for j,r in enumerate(rows):draw.text((3,j*304+4),r['id'],fill='black');can.paste(Image.open(r['path']),(0,j*304+24))
        can.save(OUT/f'{prefix}_{i//3:02}.jpg',quality=96)

def verify(partial=False):
    p=read(OUT/'protocol.json');assert sha(ROOT/'scripts/evaluation/repair_annotated_real_photos_20261118.py')==p['script_sha256']
    for path,h in {**p['assets'],**p['shared_hashes']}.items():assert sha(path)==h,path
    assert sha(p['adapter_path'])==p['adapter_sha256']
    records=[];stats=[]
    for c in p['cases']:
        d=OUT/'outputs'/c['id']
        if not (d/'red_only.json').exists():
            assert partial,c['id'];continue
        inp=rgb(c['input']);pos=mask(c['masks']['red_only']);ms={};outs={}
        for arm in ARMS:
            r=read(d/(arm+'.json'));o=rgb(d/(arm+'.png'));m=mask(d/(arm+'_mask.png'))
            assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['input_sha256']==sha(c['input'])
            assert r['mask_sha256']==sha(d/(arm+'_mask.png'))==p['assets'][c['masks'][arm]]
            assert r['output_sha256']==sha(d/(arm+'.png')) and o.shape==inp.shape and np.array_equal(o[~m],inp[~m])
            assert max(r['working_size'])==1024 and r['actual_steps'] in (0,28)
            if r['actual_steps']==0:assert np.array_equal(o,inp)
            if r['reuse']:assert sha(r['reuse']['output'])==r['reuse']['sha256'] and np.array_equal(o,rgb(r['reuse']['output']))
            changed=np.any(o!=inp,axis=2);assert changed.sum()==r['changed_pixels']
            ms[arm]=m;outs[arm]=o
            stats.append(dict(id=c['id'],role=c['role'],arm=arm,selected_pixels=int(m.sum()),changed_pixels=int(changed.sum()),labeled_pixels=int(pos.sum()),labeled_hit=int((m&pos).sum()),labeled_changed=int((changed&pos).sum()),selected_unlabeled=int((m&~pos).sum()),actual_steps=r['actual_steps'],reused=r['reuse'] is not None,mask_only_verified=True))
        assert np.array_equal(rgb(d/'original.png'),inp)
        panels=[('Original',inp),('Red annotation (partial)',overlay(inp,pos)),('New automatic mask',overlay(inp,ms['new_auto'])),('Old automatic repair',outs['old_auto']),('New automatic repair',outs['new_auto']),('Red-mask repair',outs['red_only'])]
        union=ms['old_auto']|ms['new_auto'];choices=[('whole',None),('labeled' if pos.any() else 'automatic',crop(pos if pos.any() else union))]
        missed=pos&~ms['new_auto']
        if missed.any():
            box=crop(missed)
            if box!=choices[-1][1]:choices.append(('missed_labels',box))
        vd=OUT/'comparisons';vd.mkdir(exist_ok=True)
        for kind,box in choices:
            path=vd/f"{c['id']}_{kind}.png";board(panels,path,box)
            records.append(dict(id=c['id']+'_'+kind,photo=c['id'],role=c['role'],kind=kind,box=box,path=str(path),sha256=sha(path)))
    write(OUT/('visual_ready.json' if partial else 'visual_selection.json'),records)
    write(OUT/('partial_stats.json' if partial else 'pixel_checks.json'),stats)
    if not partial:
        assert len(stats)==114
        write(OUT/'independent_verification.json',dict(passed=True,photos=38,outputs=len(stats),fresh_diffusions=sum(not r['reused'] and r['actual_steps']==28 for r in stats),reused=sum(r['reused'] for r in stats),zero_step_outputs=sum(r['actual_steps']==0 for r in stats),outside_masks_unchanged=True,source_resolution_preserved=True,real_ground_truth_available=False))
    seen=read(OUT/'reviewed_boards.json') if (OUT/'reviewed_boards.json').exists() else {}
    pending=[r for r in records if seen.get(r['id'])!=r['sha256']]
    write(OUT/'pending_boards.json',pending);pages(pending,'pending_review')
    print('PREVIEW',dict(photos=len(stats)//3,boards=len(records),pending=len(pending)),flush=True)

def mark():
    seen=read(OUT/'reviewed_boards.json') if (OUT/'reviewed_boards.json').exists() else {}
    for r in read(OUT/'pending_boards.json'):
        assert sha(r['path'])==r['sha256'];seen[r['id']]=r['sha256']
    write(OUT/'reviewed_boards.json',seen);print('REVIEW_RECORDED',len(seen))

def finish():
    p=read(OUT/'protocol.json');v=read(OUT/'independent_verification.json');assert v['passed']
    selection=read(OUT/'visual_selection.json');seen=read(OUT/'reviewed_boards.json');notes=read(OUT/'visual_notes.json');assert notes['complete']
    for r in selection:assert seen[r['id']]==sha(r['path'])==r['sha256']
    for cid in ('D071','D038'):
        d=OUT/'outputs'/cid
        board([(name,rgb(d/(arm+'.png'))) for arm,name in [('original','Original'),('new_auto','New automatic repair'),('red_only','Red-mask repair')]],OUT/'comparisons'/f'example_{cid}.png',None)
    roles={'train':'训练来源','calibration':'保留校准来源','heldout_current_round':'本轮留出来源','existing_real_diagnostic_only':'现有真实诊断来源'}
    cards=[]
    for c in p['cases']:
        cid=c['id'];imgs=[r for r in selection if r['photo']==cid]
        links=' · '.join(f'<a href="outputs/{cid}/{arm}.png" download>{name}</a>' for arm,name in [('original','原图'),('old_auto','旧检测器修复'),('new_auto','新检测器修复'),('red_only','红色标注修复')])
        pics=''.join(f'<details {"open" if r["kind"]=="whole" else ""}><summary>{html.escape(r["kind"])}</summary><a href="comparisons/{Path(r["path"]).name}"><img loading="lazy" src="comparisons/{Path(r["path"]).name}"></a></details>' for r in imgs)
        cards.append(f'<article data-role="{c["role"]}" id="{cid}"><h2>{cid} · {roles[c["role"]]}</h2><p>标注正例 {c["positive_pixels"]:,} 像素 · 原始尺寸 {c["size"][0]} × {c["size"][1]}</p><p>{links}</p>{pics}</article>')
    intro='本批38张真实整图，提供训练前融合检测器自动修复、真实标注续训融合检测器自动修复、严格按红色标注修复三版。同一SDXL+LoRA，CFG=1，长边1024，strength=0.95，28步，seed=42；交付恢复到原始尺寸，并只写回对应掩膜区域。'
    caution='红色标注是部分正例，未标区域不是正常负例；无红色标注的12张，其红色标注修复版保持原图。训练来源只能用于观察拟合，不是独立验证。没有真实干净参考，不能给出修复准确率。'
    labels='每行从左到右：原图／红色标注／新检测器掩膜／旧检测器修复／新检测器修复／按红色标注修复。展开 labeled 或 missed_labels 查看原生像素局部，点击图片查看原尺寸。'
    options='<option value="">全部照片</option>'+''.join(f'<option value="{k}">{v}</option>' for k,v in roles.items())
    control='<label>照片用途：<select onchange="document.querySelectorAll(\'article\').forEach(x=>x.hidden=this.value!==\'\' &amp;&amp; x.dataset.role!==this.value)">'+options+'</select></label>'
    content='<!doctype html><meta charset="utf-8"><title>真实标注照片修复</title><style>body{font:16px system-ui;max-width:1600px;margin:auto;padding:24px;background:#edf0f4;color:#172033}article{background:white;border-radius:10px;padding:20px;margin:20px 0}p{line-height:1.7}img{width:100%;height:auto}select{font:inherit;padding:8px}details{margin:12px 0}article[hidden]{display:none}</style><h1>真实标注照片：三版修复对比</h1><p>'+intro+'</p><p>'+caution+'</p><p>'+labels+'</p><p>'+html.escape(notes['summary'])+'</p>'+control+''.join(cards)
    (OUT/'index.html').write_text(content,encoding='utf8')
    report=['# 真实标注照片修复（2026-11-18）','',intro,'',caution,'',notes['summary'],'','## 视觉复查','']+['- '+x for x in notes['findings']]+['','## 核验','',f"38张、114个修复结果；实际新执行{v['fresh_diffusions']}次，验证复用{v['reused']}个，零步输出{v['zero_step_outputs']}个均与原图完全相同。两例真实照片重复推理精确复现；所有文件、原图尺寸和掩膜外不变检查通过。实际查看{len(selection)}张整图/原生局部对比板。",'', '输出目录：`artifacts/evaluations/annotated_real_repairs_20261118/outputs/`。图册：同目录上级 `index.html`；完整打包 `restored_photos.zip`。没有训练、阈值调整或生产模型替换。','']
    (ROOT/'docs/annotated_real_repairs_20261118.md').write_text('\n'.join(report),encoding='utf8')
    (OUT/'README.txt').write_text(intro+'\n\n'+caution+'\n\n'+labels+'\n\n'+notes['summary'],encoding='utf8')
    with zipfile.ZipFile(OUT/'restored_photos.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for rel in ('outputs','comparisons'):
            for path in sorted((OUT/rel).rglob('*')):
                if path.is_file():z.write(path,str(path.relative_to(OUT)))
        for name in ('index.html','README.txt','pixel_checks.json','visual_notes.json'):z.write(OUT/name,name)
    write(OUT/'completion.json',dict(complete=True,photos=38,outputs=114,visual_boards=len(selection),verification=v,archive_sha256=sha(OUT/'restored_photos.zip'),training=False,production_changed=False))
    print('DELIVERY_COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['partial','verify','mark','finish']);args=ap.parse_args()
    if args.stage in ('partial','verify'):verify(args.stage=='partial')
    elif args.stage=='mark':mark()
    else:finish()
