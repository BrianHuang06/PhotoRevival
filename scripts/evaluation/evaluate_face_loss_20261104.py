"""Held-source paired fidelity tests plus unchanged-detector full-photo regressions."""
from pathlib import Path
import sys,os,collections,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image,ImageOps,ImageDraw,ImageFont
from photo_revival.face_loss_research import *
from photo_revival.telea_residual_pilot import load_head
from photo_revival.current_restoration import CurrentRestorationPipeline,HEAD,CONFIG
def rgb(p):
    with Image.open(p) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))
def metric(a,b,m,power=1):
    if not m.any():return None
    e=np.abs(a.astype(np.float64)-b.astype(np.float64));return float((e[m]**power).mean())
def panel(images,labels,path,width=390):
    thumbs=[]
    for a in images:
        im=Image.fromarray(a);im.thumbnail((width,650));thumbs.append(im)
    h=max(im.height for im in thumbs)+38;sheet=Image.new('RGB',(width*len(images),h),'#f6f5ef');d=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    for i,(im,label) in enumerate(zip(thumbs,labels)):
        d.text((i*width+8,7),label,font=font,fill='#22342f');sheet.paste(im,(i*width+(width-im.width)//2,35))
    sheet.save(path,quality=94)
def average(rows,key):
    groups=collections.defaultdict(list)
    for r in rows:
        if r.get(key) is not None:groups[r['source']].append(r[key])
    values=[float(np.mean(v)) for v in groups.values()]
    return dict(mean=float(np.mean(values)) if values else None,sources=len(values),per_source={s:float(np.mean(v)) for s,v in groups.items()})
def paired():
    rows=[r for r in read(OUT/'manifest.json') if r['split']!='train'];p=read(OUT/'protocol.json')
    teacher=recognition();pipe=CurrentRestorationPipeline('cuda').load()
    heads={'A':pipe.head,'control':load_head(OUT/'control/head.pt','cuda').requires_grad_(False),'face':load_head(OUT/'face/head.pt','cuda').requires_grad_(False)}
    results=[];folder=OUT/'paired';folder.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        assert sha(r['path'])==r['sha256']
        with np.load(r['path']) as z:a={k:z[k] for k in z.files}
        x,y,m,v,d=a['x'],a['y'],a['mask']>0,a['valid']>0,a['damage']>0
        preds={};grid=torch.from_numpy(a['grid'])[None].cuda() if r['face'] else None
        with torch.no_grad():targetfeat=teacher(2*align(tensor(y),grid)-1) if r['face'] else None
        for arm,head in heads.items():
            pipe.head=head;pred,telea=pipe.repair(x,m.astype(np.uint8)*255);preds[arm]=pred
            assert np.array_equal(pred[~m],x[~m]);assert np.array_equal(telea,a['telea'])
            record=dict(id=r['id'],source=r['source'],split=r['split'],kind=r['kind'],face=r['face'],arm=arm,
                normal_mae=metric(pred,y,v*m*~d),damage_mse=metric(pred,y,v*m*d,2),all_damage_mse=metric(pred,y,v*d,2),
                local_normal_mae=metric(pred,y,v*m*~d*(a['local']>0)),local_damage_mse=metric(pred,y,v*m*d*(a['local']>0),2),
                normal_pixels=int((v*m*~d).sum()),damage_pixels=int((v*m*d).sum()),outside_mask_changed=0)
            if r['face']:
                composed=y.copy();composed[v]=pred[v]
                with torch.no_grad():feat=teacher(2*align(tensor(composed),grid)-1);record['identity_cosine_distance']=float(1-(feat*targetfeat).sum())
            # Exact per-channel limit lower bound, not an attainable network solution.
            lower=np.clip(y.astype(np.float64),np.maximum(0,telea.astype(float)-64),np.minimum(255,telea.astype(float)+64))
            record['normal_mae_lower_bound']=metric(lower,y,v*m*~d)
            results.append(record)
        path=folder/(r['id']+'.jpg');panel([y,x,preds['A'],preds['control'],preds['face']],['干净参照','合成破损','现有 A','普通保护训练','加人脸损失'],path,width=330)
        if i%20==0:print('PAIRED',i,len(rows),flush=True)
    write(OUT/'paired_records.json',results)
    metrics=['normal_mae','damage_mse','all_damage_mse','local_normal_mae','local_damage_mse','identity_cosine_distance','normal_mae_lower_bound']
    summary={}
    for split in ['development','confirmation']:
        summary[split]={}
        for scope in ['faces','replay']:
            summary[split][scope]={arm:{k:average([r for r in results if r['split']==split and r['face']==(scope=='faces') and r['arm']==arm],k) for k in metrics} for arm in heads}
    bykind={kind:{arm:average([r for r in results if r['kind']==kind and r['arm']==arm],'damage_mse') for arm in heads} for kind in sorted({r['kind'] for r in results})}
    write(OUT/'paired_summary.json',summary);write(OUT/'damage_types.json',bykind)
    decisions={}
    for split in ['development','confirmation']:
        f=summary[split]['faces'];base=f['A'];ctrl=f['control'];new=f['face']
        ratio=lambda k,a,b:a[k]['mean']/b[k]['mean'] if b[k]['mean'] else None
        decisions[split]=dict(normal_mae_ratio_vs_control=ratio('normal_mae',new,ctrl),normal_mae_ratio_vs_A=ratio('normal_mae',new,base),damage_mse_ratio_vs_control=ratio('damage_mse',new,ctrl),damage_mse_ratio_vs_A=ratio('damage_mse',new,base),local_normal_mae_ratio_vs_control=ratio('local_normal_mae',new,ctrl),local_damage_mse_ratio_vs_A=ratio('local_damage_mse',new,base))
        a=decisions[split];a['face_gate_pass']=a['normal_mae_ratio_vs_control']<=.9 and a['damage_mse_ratio_vs_control']<=1.05 and a['damage_mse_ratio_vs_A']<=1.05
    rep=summary['development']['replay'];decisions['replay_damage_mse_ratio_vs_A']=rep['face']['damage_mse']['mean']/rep['A']['damage_mse']['mean']
    decisions['all_numerical_gates_pass']=all(decisions[s]['face_gate_pass'] for s in ['development','confirmation']) and decisions['replay_damage_mse_ratio_vs_A']<=1.05
    decisions.update(default_changed=False,status='Research pilot; requires visual review; no automatic promotion')
    write(OUT/'decision.json',decisions);print('DECISION',decisions,flush=True)
def historical():
    rows=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/records.json');pipe=CurrentRestorationPipeline('cuda').load()
    heads={'A':pipe.head,'control':load_head(OUT/'control/head.pt','cuda').requires_grad_(False),'face':load_head(OUT/'face/head.pt','cuda').requires_grad_(False)}
    records=[];folder=OUT/'historical';folder.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        dest=folder/r['id'];dest.mkdir(exist_ok=True);a=rgb(r['source']);mp=dest/'mask.png'
        if mp.exists():mask=np.array(Image.open(mp).convert('L'))
        else:mask=pipe.detector.detect(a);Image.fromarray(mask).save(mp)
        outputs={}
        for arm,head in heads.items():
            path=dest/(arm+'.png')
            if path.exists():out=rgb(path)
            else:pipe.head=head;out,_=pipe.repair(a,mask);Image.fromarray(out).save(path)
            assert np.array_equal(out[mask==0],a[mask==0]);outputs[arm]=out
        panel([a,*outputs.values()],['原图','现有 A','普通保护训练','加人脸损失'],dest/'comparison.jpg',width=440)
        boxes=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/detail_boxes.json')
        # Existing display-only ROIs, never used as dense supervision.
        b=boxes.get(r['id']) if isinstance(boxes,dict) else None
        if isinstance(b,list) and len(b)==4:
            h,w=a.shape[:2];x0,y0,x1,y1=np.rint(np.array(b)*[w,h,w,h]).astype(int)
            panel([z[y0:y1,x0:x1] for z in [a,*outputs.values()]],['原图局部','现有 A','普通保护训练','加人脸损失'],dest/'detail.jpg',width=400)
        records.append(dict(id=r['id'],source=r['source'],source_sha256=sha(r['source']),mask_sha256=sha(mp),outside_mask_changed=0,
            outputs={arm:dict(path=str(dest/(arm+'.png')),sha256=sha(dest/(arm+'.png'))) for arm in heads},
            difference_from_A_mae=float(np.abs(outputs['face'].astype(float)-outputs['A'].astype(float))[mask>0].mean()) if mask.any() else 0))
        print('HISTORICAL',i+1,60,r['id'],flush=True)
    write(OUT/'historical_records.json',records)
def gallery():
    rows=read(OUT/'historical_records.json');p=read(OUT/'protocol.json');decision=read(OUT/'decision.json')
    rows.sort(key=lambda r:(not r['id'].startswith('D'),r['id']))
    sections=[]
    for r in rows:
        key=r['id'];base=f'historical/{key}';links=[]
        for arm,label in [('A','现有A原尺寸'),('control','普通保护训练原尺寸'),('face','人脸损失原尺寸')]:links.append(f'<a href="{base}/{arm}.png">{label}</a>')
        detail=f'<details><summary>补充局部</summary><img loading="lazy" src="{base}/detail.jpg"></details>' if (OUT/base/'detail.jpg').exists() else ''
        sections.append(f'<article><h3>{key}</h3><img loading="lazy" src="{base}/comparison.jpg"><p>{" · ".join(links)}</p>{detail}</article>')
    pairs=read(OUT/'manifest.json');pairs=[r for r in pairs if r['split']!='train' and r['face']]
    paired_html=''.join(f'<article><h3>{r["id"]} · {r["split"]}</h3><img loading="lazy" src="paired/{r["id"]}.jpg"></article>' for r in pairs)
    body='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>人脸专用损失对照</title><style>body{background:#f6f5ef;color:#20342f;font:17px system-ui;margin:25px}main{max-width:1900px;margin:auto}article{background:white;padding:12px;margin:24px 0;border-radius:8px}img{width:100%;height:auto}a{color:#166451;margin-right:15px}summary{cursor:pointer}p{line-height:1.7}pre{white-space:pre-wrap}</style><main><h1>现有 A：人脸专用损失对照</h1><p>同一检测器、同一自动掩码、同一 A 架构。四列依次为原图、现有 A、普通保护训练、额外人脸损失。未加温和增强，避免影响对修复的判断。</p><p>57张人脸来源：38训练、9验证、10最终确认。两组各800步、相同采样顺序。训练时使用冻结人脸网络，实际修复只用原来的 A。下面60张历史照片全部未参与本轮训练；它们是反复查看过的回归案例，不是盲测。</p><p><b>结论和数字见本页下方。默认模型未替换。无干净参照的真实照片不能用像素差直接判定修复质量。</b></p><nav><a href="#actual">真实照片全图</a><a href="#paired">有参照的合成划痕</a><a href="decision.json">判定记录</a><a href="paired_summary.json">指标明细</a></nav><h2 id="actual">真实照片完整画面（60张）</h2>'''+''.join(sections)+'<h2>量化结果</h2><pre>'+html.escape(str(decision))+'</pre><h2 id="paired">留出人脸：合成破损对照</h2><p>这里是用于定量核对的512像素训练视野，不是真实破损原片。列：干净参照、合成破损、现有A、普通保护训练、人脸损失。人脸外未知区域不作为干净标注。</p>'+paired_html+'</main></html>'
    (OUT/'index.html').write_text(body,encoding='utf8')
if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1)
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    if mode in ('all','paired'):paired()
    if mode in ('all','historical'):historical()
    if mode in ('all','gallery'):gallery()
