"""Same-image, same-threshold before/after data expansion, with frozen A repair."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,cv2
from scripts.training.train_expanded_normals_20261103 import OUT,OLD,read,write,sha
from scripts.evaluation import evaluate_single_multiscale_20261103 as engine
from scripts.evaluation.evaluate_artefact_current import board
from photo_revival.current_restoration import CONFIG,HEAD

def report(p):
    summary=read(OUT/'summary.json');oldsummary=read(OLD/'summary.json')
    for name in ['010','050']:summary['small'+name]=oldsummary['new'+name]
    write(OUT/'summary.json',summary)
    labels=[('baseline','当前默认0.1'),('small010','扩充前0.1'),('new010','扩充后0.1'),('small050','扩充前0.5'),('new050','扩充后0.5')]
    table=''.join(f'<tr><td>{label}</td><td>{summary[n]["precision"]:.1%}</td><td>{summary[n]["recall"]:.1%}</td><td>{summary[n]["clean_changed_rate"]:.2%}</td></tr>' for n,label in labels)
    cards=[]
    ordered=sorted(p['comparison'],key=lambda r:(r['id']!='D070',p['comparison'].index(r)))
    for row in ordered:
        rid=row['id'];f=OUT/'images'/rid;old=OLD/'images'/rid;a=engine.rgb(f/'original.png')
        oldrecord=read(old/'record.json')
        for name in ['new010','new050']:
            assert sha(old/(name+'_A.png'))==oldrecord['arms'][name]['repair_sha256']
            assert sha(old/(name+'_mask.png'))==oldrecord['arms'][name]['mask_sha256']
        for tag,threshold in [('010','0.1'),('050','0.5')]:
            name='new'+tag
            board([a,engine.rgb(f/'baseline_A.png'),engine.rgb(old/(name+'_A.png')),engine.rgb(f/(name+'_A.png'))],
                  ['原图','当前默认 + A','扩充前 '+threshold+' + A','扩充后 '+threshold+' + A'],f/('comparison'+tag+'.jpg'))
            board([a,engine.overlay(a,engine.mask(f/'baseline_mask.png')),engine.overlay(a,engine.mask(old/(name+'_mask.png'))),engine.overlay(a,engine.mask(f/(name+'_mask.png')))],
                  ['原图','当前默认检测','扩充前检测 '+threshold,'扩充后检测 '+threshold],f/('detection'+tag+'.jpg'))
        aliases=' / '.join(row['aliases'])
        cards.append(f'<article data-search="{rid} {aliases}"><h2>{rid} / {aliases}</h2><p><a href="images/{rid}/original.png">原尺寸原图</a> · <a href="images/{rid}/new010_A.png">扩充后0.1原尺寸</a> · <a href="images/{rid}/new050_A.png">扩充后0.5原尺寸</a></p><h3>阈值0.1：原图 / 当前默认 / 扩充前 / 扩充后</h3><a href="images/{rid}/comparison010.jpg"><img src="images/{rid}/comparison010.jpg" loading="lazy"></a><details open><summary>对应检测</summary><img src="images/{rid}/detection010.jpg" loading="lazy"></details><details><summary>同样阈值0.5的前后检测与修复</summary><img src="images/{rid}/comparison050.jpg" loading="lazy"><img src="images/{rid}/detection050.jpg" loading="lazy"></details></article>')
    head='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>body{font:17px/1.7 system-ui;color:#24332e;background:#f5f3ed;margin:24px}article{background:white;padding:18px;margin:24px 0}img{width:100%;height:auto}a{color:#176954}td,th{padding:8px 18px;text-align:left}nav{position:sticky;top:0;background:#f5f3ed;padding:10px}input{font:inherit;padding:6px}article[hidden]{display:none}</style>'
    mining=read(OUT/'mining.json')
    introduction=f'<p>正常照片由5张扩至{mining["clean_sources"]}张，选取{mining["clean_crops"]}个正常照片裁剪，另从{mining["real_sources"]}张真实训练照片的已有标注中筛出{mining["real_crops"]}个难例裁剪；合成细线样本从160增至640。真实破损训练照片仍为97张，没有把展示照片加进训练。</p><p>与上一轮相同初始化、1800步、损失、模型、33张验证集、36张历史案例及预设0.1/0.5阈值。每组都使用同一个A，不加温和增强。阈值内做前后比较，没有逐图调阈值。默认方案未替换。</p>'
    (OUT/'index.html').write_text(head+'<title>扩大训练数据：检测与实际修复对照</title><h1>扩大正常样本后的36张整图对照</h1>'+introduction+'<p><a href="reviewed.html">重点核看结论</a> · <a href="validation.html">33张有标注验证照片</a></p><nav>查找编号 <input id="q" placeholder="SC01 / R02 / P154"></nav>'+''.join(cards)+"<script>document.getElementById('q').addEventListener('input',e=>document.querySelectorAll('article').forEach(a=>a.hidden=!a.dataset.search.toLowerCase().includes(e.target.value.trim().toLowerCase())))</script></html>",encoding='utf-8')
    vcards=[]
    for row in p['validation']:
        rid=row['review_id'];f=OUT/'validation'/rid;old=OLD/'validation'/rid;a=engine.rgb(ROOT/row['image'])
        for tag in ['010','050']:
            board([a,engine.rgb(old/('new'+tag+'_A.png')),engine.rgb(f/('new'+tag+'_A.png'))],['原图','扩充前 '+('0.1' if tag=='010' else '0.5')+' + A','扩充后同阈值 + A'],f/('before_after'+tag+'.jpg'))
        vcards.append(f'<article><h2>{rid}</h2><img src="validation/{rid}/before_after010.jpg" loading="lazy"><details><summary>0.5前后对照</summary><img src="validation/{rid}/before_after050.jpg" loading="lazy"></details><details><summary>扩充后检测与当前默认</summary><img src="validation/{rid}/detection.jpg" loading="lazy"></details></article>')
    (OUT/'validation.html').write_text(head+'<title>扩大数据：固定验证集</title><h1>33张固定验证照片</h1><p><a href="index.html">返回历史照片</a></p>'+introduction+'<table><tr><th>方案</th><th>精确率</th><th>检出率</th><th>正常像素实际改动</th></tr>'+table+'</table><p>相同九类破损目标及明确正常像素，按像素汇总。这不是修复成功率；忽略类别不计入指标。验证照片以前看过，不是盲测。</p>'+''.join(vcards)+'</html>',encoding='utf-8')
    write(OUT/'completion.json',dict(training_complete=True,historical=36,validation=33,default_changed=False,visual_review='pending'))
    print('REPORT COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['all','report']);stage=parser.parse_args().stage
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    p=read(OUT/'protocol.json');assert sha(CONFIG)==p['initial_config_sha256'];assert sha(HEAD)==p['repair_sha256']
    frozen=dict(runner_sha256=sha(__file__),engine_sha256=sha(engine.__file__),training_protocol_sha256=sha(OUT/'protocol.json'),candidate_config_sha256=sha(OUT/'trained/detector.json'),baseline_config_sha256=sha(CONFIG),A_sha256=sha(HEAD),previous_config_sha256=sha(OLD/'trained/detector.json'),mining_sha256=sha(OUT/'mining.json'))
    if (OUT/'evaluation_protocol.json').exists():assert read(OUT/'evaluation_protocol.json')==frozen
    else:write(OUT/'evaluation_protocol.json',frozen)
    engine.OUT=OUT
    if stage=='all':
        engine.historical(p);engine.validation(p);engine.normal_checks(p)
    report(p)
