"""Frozen historical full-photo comparison and held-out labelled evaluation."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import sys, argparse, shutil, re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np, torch, cv2
from PIL import Image,ImageOps
from scripts.training.train_single_multiscale_20261103 import OUT,PREVIOUS,TARGET,read,write,sha
from scripts.evaluation.evaluate_artefact_current import board
from photo_revival.current_restoration import CurrentRestorationPipeline,CONFIG,HEAD
from photo_revival.native_zoo_detection import NativeZooScratchDetector
B=ROOT/'artifacts/evaluations'
AUTHOR=B/'author_eomt_originals_20261103'
EXPANDED=B/'author_detection_expanded_20261103'
HEAVY=B/'heavy_detector_comparison_20261103'

def rgb(path):
    with Image.open(path) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))
def mask(path):
    with Image.open(path) as im:return np.array(im)
def overlay(a,m):
    result=a.copy();s=m>0;result[s]=np.rint(.45*a[s]+.55*np.array([245,45,30])).astype(np.uint8);return result
def save(f,name,a,m,repaired):
    assert a.shape==repaired.shape and m.shape==a.shape[:2]
    changed=np.any(a!=repaired,axis=2);assert not changed[m==0].any()
    Image.fromarray(m).save(f/(name+'_mask.png'));Image.fromarray(repaired).save(f/(name+'_A.png'))
    return dict(mask_fraction=float((m>0).mean()),changed_pixels=int(changed.sum()),outside_mask_changed=0,
                mask_sha256=sha(f/(name+'_mask.png')),repair_sha256=sha(f/(name+'_A.png')))

def historical(p):
    baseline=CurrentRestorationPipeline();candidate=NativeZooScratchDetector(OUT/'trained/detector.json','cuda')
    oldp=read(AUTHOR/'protocol.json');assert oldp['baseline_config_sha256']==sha(CONFIG)
    assert oldp['A_sha256']==sha(HEAD)
    cached={r['sha256']:AUTHOR/'images'/r['id'] for r in oldp['items']}
    for i,row in enumerate(p['comparison']):
        f=OUT/'images'/row['id'];f.mkdir(parents=True,exist_ok=True)
        if (f/'record.json').exists():continue
        assert sha(row['path'])==row['sha256'];a=rgb(row['path']);Image.fromarray(a).save(f/'original.png')
        cp=cached.get(row['sha256']);sf=EXPANDED/'images'/row['id']
        assert sha(sf/'classes.png')==read(sf/'record.json')['classes_sha256']
        author=np.isin(mask(sf/'classes.png'),TARGET).astype(np.uint8)*255
        if cp:
            for name in ['baseline','author']:
                r=read(cp/(name+'.json'))
                assert sha(cp/(name+'_A.png'))==r['repair_sha256'];assert sha(cp/(name+'_mask.png'))==r['mask_sha256']
            own=mask(cp/'baseline_mask.png');own_a=rgb(cp/'baseline_A.png');author_a=rgb(cp/'author_A.png')
            assert np.array_equal(author,mask(cp/'author_mask.png'))
        else:
            hf=HEAVY/'images'/row['id']
            if (hf/'current_mask.png').exists():
                assert sha(hf/'current_mask.png')==read(hf/'record.json')['current_mask_sha256'];own=mask(hf/'current_mask.png')
            else:own=baseline.detector.detect(a)
            own_a,_=baseline.repair(a,own);author_a,_=baseline.repair(a,author)
        arms=dict(baseline=save(f,'baseline',a,own,own_a),author=save(f,'author',a,author,author_a))
        score=candidate.detect_with_details(a).score;new_outputs=[];new_masks=[]
        for name,threshold in [('new010',.1),('new050',.5)]:
            m=(score>=threshold).astype(np.uint8)*255;repaired,_=baseline.repair(a,m)
            arms[name]=save(f,name,a,m,repaired);new_outputs.append(repaired);new_masks.append(m)
        board([a,own_a,author_a,new_outputs[0]],['原图','当前检测器 + A','作者检测器 + A','新单模型 0.1 + A'],f/'comparison.jpg')
        board([a,overlay(a,own),overlay(a,author),overlay(a,new_masks[0])],['原图','当前检测 0.1','作者相同九类','新单模型检测 0.1'],f/'detection.jpg')
        board([a,new_outputs[0],new_outputs[1]],['原图','新单模型 0.1 + A','新单模型 0.5 + A'],f/'thresholds.jpg')
        board([a,overlay(a,new_masks[0]),overlay(a,new_masks[1])],['原图','新单模型检测 0.1','新单模型检测 0.5'],f/'threshold_detection.jpg')
        write(f/'record.json',dict(id=row['id'],aliases=row['aliases'],source_sha256=row['sha256'],arms=arms))
        print('HISTORICAL',i+1,'/',len(p['comparison']),row['id'],row['aliases'],flush=True)

def metrics(g,m,repaired,a):
    selected=m>0;target=np.isin(g,TARGET);clean=g==0;changed=np.any(repaired!=a,axis=2)
    return dict(tp=int((selected&target).sum()),fp=int((selected&clean).sum()),fn=int((~selected&target).sum()),
        clean=int(clean.sum()),clean_changed=int((changed&clean).sum()),
        text_selected=int((selected&np.isin(g,[8,11])).sum()),text_pixels=int(np.isin(g,[8,11]).sum()),
        classes={str(c):dict(pixels=int((g==c).sum()),detected=int((selected&(g==c)).sum())) for c in TARGET})

def validation(p):
    baseline=CurrentRestorationPipeline();candidate=NativeZooScratchDetector(OUT/'trained/detector.json','cuda')
    for i,row in enumerate(p['validation']):
        f=OUT/'validation'/row['review_id'];f.mkdir(parents=True,exist_ok=True)
        if (f/'record.json').exists():continue
        assert sha(ROOT/row['image'])==row['image_sha256'];assert sha(ROOT/row['annotation'])==row['annotation_sha256']
        a=rgb(ROOT/row['image']);g=mask(ROOT/row['annotation'])
        old=B/'artefact_current_20261103/images'/row['id'];om=mask(old/'mask.png');oa=rgb(old/'own_A.png')
        assert a.shape==oa.shape and om.shape==g.shape
        score=candidate.detect_with_details(a).score
        result=dict(baseline=metrics(g,om,oa,a));outputs=[a,oa];overlays=[a,overlay(a,om)];arms={}
        for name,threshold in [('new010',.1),('new050',.5)]:
            m=(score>=threshold).astype(np.uint8)*255;repair,_=baseline.repair(a,m)
            arms[name]=save(f,name,a,m,repair);result[name]=metrics(g,m,repair,a)
            outputs.append(repair);overlays.append(overlay(a,m))
        board(outputs,['原图','当前 + A','新单模型 0.1 + A','新单模型 0.5 + A'],f/'comparison.jpg')
        board(overlays,['原图','当前检测','新单模型 0.1','新单模型 0.5'],f/'detection.jpg')
        write(f/'record.json',dict(id=row['review_id'],metrics=result,arms=arms))
        print('VALIDATION',i+1,'/33',row['review_id'],flush=True)
    rows=[read(OUT/'validation'/r['review_id']/'record.json') for r in p['validation']];summary={}
    for name in ['baseline','new010','new050']:
        s={k:sum(r['metrics'][name][k] for r in rows) for k in ['tp','fp','fn','clean','clean_changed','text_selected','text_pixels']}
        s.update(precision=s['tp']/max(1,s['tp']+s['fp']),recall=s['tp']/max(1,s['tp']+s['fn']),f1=2*s['tp']/max(1,2*s['tp']+s['fp']+s['fn']),clean_changed_rate=s['clean_changed']/max(1,s['clean']),clean_fpr=s['fp']/max(1,s['clean']))
        s['classes']={str(c):dict(pixels=sum(r['metrics'][name]['classes'][str(c)]['pixels'] for r in rows),detected=sum(r['metrics'][name]['classes'][str(c)]['detected'] for r in rows)) for c in TARGET}
        summary[name]=s
    previous=read(PREVIOUS/'summary.json')
    assert summary['baseline']==previous['baseline']
    summary['previous_real010']=previous['trained010'];summary['previous_real050']=previous['trained050']
    write(OUT/'summary.json',summary)

def normal_checks(p):
    from scripts.data.build_mixed_damage_diagnostic import line_layer,apply_layer
    models={name:NativeZooScratchDetector(path,'cuda') for name,path in [('baseline',CONFIG),('new',OUT/'trained/detector.json')]}
    records=[]
    for sid,row in p['heldout_normal_sources'].items():
        assert sha(row['crop'])==row['crop_sha256'];a=rgb(row['crop'])
        alpha,paint,_=line_layer({'line_seed':990000+int(sid)});damaged=apply_layer(a,alpha,paint)
        for kind,x in [('clean',a),('lines',damaged)]:
            diff=x.astype(np.int16).mean(2)-a.astype(np.int16).mean(2);dark=diff<=-3;bright=diff>=3
            for name,d in models.items():
                s=d.detect_with_details(x).score
                for threshold in ([.1] if name=='baseline' else [.1,.5]):
                    selected=s>=threshold
                    records.append(dict(source=sid,kind=kind,model=name,threshold=threshold,selected=float(selected.mean()),
                        normal_fpr=float(selected[alpha==0].mean()),dark_recall=float(selected[dark].mean()) if dark.any() else None,
                        bright_recall=float(selected[bright].mean()) if bright.any() else None))
    write(OUT/'normal_regression.json',records)

def report(p):
    summary=read(OUT/'summary.json')
    labels={'baseline':'当前方案 0.1','new010':'新单模型 0.1','new050':'新单模型 0.5','previous_real010':'前一轮直接训练 0.1','previous_real050':'前一轮直接训练 0.5'}
    table=''.join(f'<tr><td>{labels[n]}</td><td>{s["precision"]:.1%}</td><td>{s["recall"]:.1%}</td><td>{s["clean_changed_rate"]:.2%}</td></tr>' for n,s in summary.items())
    css='<style>body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;padding:18px;margin:24px 0}img{width:100%;height:auto}a{color:#176954}td,th{padding:8px 18px;text-align:left}summary{cursor:pointer}nav{position:sticky;top:0;background:#f5f3ed;padding:10px;z-index:1}button,input{font:inherit;padding:6px}article[hidden]{display:none}</style>'
    head='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'+css
    cards=[]
    for row in p['comparison']:
        rid=row['id'];f=OUT/'images'/rid;r=read(f/'record.json');aliases=' / '.join(row['aliases'])
        links=' · '.join(f'<a href="images/{rid}/{name}_A.png">{label}原尺寸</a>' for name,label in [('baseline','当前修复'),('author','作者修复'),('new010','新模型0.1'),('new050','新模型0.5')])
        fractions='；'.join(f'{label} {r["arms"][name]["mask_fraction"]:.2%}' for name,label in [('baseline','当前'),('author','作者'),('new010','新0.1'),('new050','新0.5')])
        cards.append(f'<article data-search="{rid} {aliases}"><h2>{rid} / {aliases}</h2><p>{links}</p><p>自动选区面积：{fractions}。面积不是准确率。</p><h3>整图修复对比</h3><a href="images/{rid}/comparison.jpg"><img src="images/{rid}/comparison.jpg" loading="lazy"></a><h3>对应自动检测</h3><a href="images/{rid}/detection.jpg"><img src="images/{rid}/detection.jpg" loading="lazy"></a><details><summary>查看预设的 0.5 阈值：检测与修复</summary><img src="images/{rid}/thresholds.jpg" loading="lazy"><img src="images/{rid}/threshold_detection.jpg" loading="lazy"></details></article>')
    (OUT/'index.html').write_text(head+'<title>单模型训练：检测与 A 修复</title><h1>36 张原有照片：单模型训练后的检测与修复</h1><p>四列依次为原图、当前方案、作者模型、新单模型0.1。全部使用同一个 A，无人工修复选区、无温和增强。0.5 为训练前预设的补充对照，未针对照片调参。</p><p>训练使用97张真实标注照片，混合原尺寸/半尺寸/整图视野，加破损类型辅助学习、细划痕重放和正常纹理。最终只需一个检测器；辅助分类头不参与部署。当前默认方案未替换。</p><p>这些照片是以前看过的回归案例，并非盲测。作者采用整图最长边512，我们两版均采用原尺寸512分块；不能据此比较模型结构的绝对能力。</p><p><a href="validation.html">33张有标注验证照片与指标</a> · <a href="reviewed.html">重点案例核看结论</a></p><nav>查找编号 <input id="q" placeholder="例如 R02、P154、SC02"><span id="count">36 张</span></nav>'+''.join(cards)+"<script>q.addEventListener('input',()=>{let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=!a.dataset.search.toLowerCase().includes(q.value.trim().toLowerCase());if(!a.hidden)n++});document.getElementById('count').textContent=n+' 张'})</script></html>",encoding='utf-8')
    validation_cards=''.join(f'<article><h2>{r["review_id"]}</h2><a href="validation/{r["review_id"]}/comparison.jpg"><img src="validation/{r["review_id"]}/comparison.jpg" loading="lazy"></a><details><summary>检测对比</summary><img src="validation/{r["review_id"]}/detection.jpg" loading="lazy"></details></article>' for r in p['validation'])
    (OUT/'validation.html').write_text(head+'<title>33张固定验证集</title><h1>33张有标注验证照片</h1><p><a href="index.html">返回原有照片</a></p><p>验证照片未用于本轮训练，但以前已看过，不是盲测。指标只统计同一九类修复目标及明确标注的正常像素；不统计忽略类别。没有干净真值，不能据此算修复成功率。</p><table><tr><th>方案</th><th>精确率</th><th>检出率</th><th>正常像素实际改动</th></tr>'+table+'</table>'+validation_cards+'</html>',encoding='utf-8')
    write(OUT/'completion.json',dict(training_complete=True,historical=36,validation=33,thresholds=[.1,.5],default_changed=False,visual_review='pending'))
    print('REPORT COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['historical','validation','normal','report','all']);stage=ap.parse_args().stage
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    p=read(OUT/'protocol.json');assert sha(CONFIG)==p['initial_config_sha256'];assert sha(HEAD)==p['repair_sha256']
    frozen=dict(runner_sha256=sha(__file__),training_protocol_sha256=sha(OUT/'protocol.json'),candidate_config_sha256=sha(OUT/'trained/detector.json'),baseline_config_sha256=sha(CONFIG),A_sha256=sha(HEAD))
    if (OUT/'evaluation_protocol.json').exists():assert read(OUT/'evaluation_protocol.json')==frozen
    else:write(OUT/'evaluation_protocol.json',frozen)
    for name,fn in [('historical',historical),('validation',validation),('normal',normal_checks),('report',report)]:
        if stage in [name,'all']:fn(p)
