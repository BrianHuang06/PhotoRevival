"""Source-held-out selection, confirmation and frozen-A full-photo comparison."""
from pathlib import Path
import os,sys,argparse,time,collections,html
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2,torch
from PIL import Image
from scripts.training.train_structure_preserve_20261104 import OUT,read,write,sha,load_samples,TARGET
from photo_revival.native_zoo_detection import NativeZooScratchDetector,_load
from photo_revival.current_restoration import CurrentRestorationPipeline,CONFIG,HEAD
from photo_revival import detector_zoo_models as models
from scripts.evaluation.evaluate_artefact_current import board

def rgb(p):
    with Image.open(p) as im:return np.array(im.convert('RGB'))

def overlay(a,m):
    out=a.copy();sel=m>0;out[sel]=np.rint(.45*a[sel]+.55*np.array([245,45,30])).astype('uint8');return out

def rate(a,b):return a/max(1,b)

def metrics(gt,m):
    positive=np.isin(gt,TARGET);selected=m>0;normal=gt==0
    d=dict(tp=int((positive&selected).sum()),positive=int(positive.sum()),fp=int((normal&selected).sum()),normal=int(normal.sum()),
        text_selected=int((np.isin(gt,[8,11])&selected).sum()),text=int(np.isin(gt,[8,11]).sum()),
        classes={str(k):dict(tp=int(((gt==k)&selected).sum()),positive=int((gt==k).sum())) for k in TARGET})
    return d

def aggregate(records):
    totals={k:sum(r[k] for r in records) for k in ['tp','positive','fp','normal','text_selected','text']}
    totals['classes']={str(k):{x:sum(r['classes'][str(k)][x] for r in records) for x in ['tp','positive']} for k in TARGET}
    totals.update(recall=rate(totals['tp'],totals['positive']),fpr=rate(totals['fp'],totals['normal']),
        precision=rate(totals['tp'],totals['tp']+totals['fp']),text_fpr=rate(totals['text_selected'],totals['text']))
    totals['linear_recall']=rate(sum(totals['classes'][str(k)]['tp'] for k in [4,5,7,9]),sum(totals['classes'][str(k)]['positive'] for k in [4,5,7,9]))
    return totals

def real_eval(name,config,rows,stage):
    detector=NativeZooScratchDetector(config,'cuda');records=[]
    for i,r in enumerate(rows):
        folder=OUT/stage/name/r['review_id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'metrics.json').exists():records.append(read(folder/'metrics.json'));continue
        a=rgb(ROOT/r['image']);m=detector.detect(a)
        Image.fromarray(m).save(folder/'mask.png')
        g=np.array(Image.open(ROOT/r['annotation']));d=metrics(g,m);d['id']=r['review_id'];records.append(d);write(folder/'metrics.json',d)
        print(stage,name,i+1,'/',len(rows),r['review_id'],flush=True)
    result=aggregate(records);write(OUT/stage/name/'summary.json',result);return result

def patch_eval(name,config):
    path=OUT/'selection'/name/'patch_metrics.json';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return read(path)
    model,_=_load(str(config),'cuda');records=[]
    for r in read(OUT/'data_manifest.json')['samples']:
        if r['split']!='selection':continue
        with np.load(r['path']) as z:a=z['image'];y=z['label']
        with torch.inference_mode():m=model(models.tensor(a,'cuda')).sigmoid()[0,0].cpu().numpy()>=.1
        records.append(dict(id=r['id'],kind=r['kind'],polarity=r.get('polarity'),fp=int(((y==0)&m).sum()),normal=int((y==0).sum()),tp=int(((y==1)&m).sum()),positive=int((y==1).sum())))
    d=dict(records=records,normal_fpr=rate(sum(r['fp'] for r in records),sum(r['normal'] for r in records)),
        bright_recall=rate(sum(r['tp'] for r in records if r['polarity']=='bright'),sum(r['positive'] for r in records if r['polarity']=='bright')),
        dark_recall=rate(sum(r['tp'] for r in records if r['polarity']=='dark'),sum(r['positive'] for r in records if r['polarity']=='dark')))
    write(path,d);return d

def select(p):
    if (OUT/'selection.json').exists():return read(OUT/'selection.json')
    results={}
    for name,config in [('baseline',CONFIG)]+[(f'step{s:04d}',OUT/f'step{s:04d}/detector.json') for s in p['checkpoints']]:
        results[name]=dict(real=real_eval(name,config,p['selection_photos'],'selection'),patch=patch_eval(name,config))
        print('SELECTION_RESULT',name,results[name]['real']['linear_recall'],results[name]['patch']['normal_fpr'],flush=True)
    b=results['baseline'];gates={}
    for name,r in results.items():
        if name=='baseline':continue
        perclass=all(rate(r['real']['classes'][str(k)]['tp'],r['real']['classes'][str(k)]['positive'])>=.9*rate(b['real']['classes'][str(k)]['tp'],b['real']['classes'][str(k)]['positive']) for k in [4,5,7,9] if b['real']['classes'][str(k)]['positive'])
        checks=dict(real_linear_recall=r['real']['linear_recall']>=.95*b['real']['linear_recall'],each_linear_class=perclass,
            all_recall=r['real']['recall']>=.95*b['real']['recall'],bright_recall=r['patch']['bright_recall']>=.95*b['patch']['bright_recall'],dark_recall=r['patch']['dark_recall']>=.95*b['patch']['dark_recall'],
            real_fpr=r['real']['fpr']<=b['real']['fpr'],normal_fpr=r['patch']['normal_fpr']<=.8*b['patch']['normal_fpr'])
        gates[name]=checks
    eligible=[name for name,g in gates.items() if all(g.values())]
    recall_safe=[name for name,g in gates.items() if all(v for k,v in g.items() if k not in ['real_fpr','normal_fpr'])]
    candidates=eligible or recall_safe or list(gates)
    selected=min(candidates,key=lambda name:results[name]['patch']['normal_fpr'])
    result=dict(selected=selected,eligible=eligible,recall_safe=recall_safe,gates=gates,results=results,
        status='selection_passed_pending_confirmation' if eligible else 'exploratory_selection_failed',default_changed=False)
    write(OUT/'selection.json',result);print('SELECTED',selected,result['status'],flush=True);return result

def confirmation(p,s):
    rows=p['confirmation_photos'];name=s['selected'];config=OUT/name/'detector.json'
    old=real_eval('baseline',CONFIG,rows,'confirmation');new=real_eval(name,config,rows,'confirmation')
    pipeline=CurrentRestorationPipeline('cuda');records=[]
    for i,r in enumerate(rows):
        f=OUT/'confirmation'/'repairs'/r['review_id'];f.mkdir(parents=True,exist_ok=True)
        if (f/'record.json').exists():records.append(read(f/'record.json'));continue
        a=rgb(ROOT/r['image']);g=np.array(Image.open(ROOT/r['annotation']));normal=g==0;rr={}
        for key in ['baseline',name]:
            m=np.array(Image.open(OUT/'confirmation'/key/r['review_id']/'mask.png'))
            b,_=pipeline.repair(a,m);assert not np.any(b[m==0]!=a[m==0]);delta=np.abs(b.astype('float32')-a.astype('float32')).mean(2)
            rr[key]=dict(normal_pixels=int(normal.sum()),normal_error_sum=float(delta[normal].sum()),normal_changed=int((np.any(b!=a,axis=2)&normal).sum()))
            Image.fromarray(b).save(f/(key+'.png'))
        rr['id']=r['review_id'];write(f/'record.json',rr);records.append(rr);print('CONFIRM_REPAIR',i+1,flush=True)
    actual={key:dict(normal_mae=rate(sum(r[key]['normal_error_sum'] for r in records),sum(r[key]['normal_pixels'] for r in records)),normal_changed_rate=rate(sum(r[key]['normal_changed'] for r in records),sum(r[key]['normal_pixels'] for r in records))) for key in ['baseline',name]}
    result=dict(baseline=old,candidate=new,repair=actual,linear_recall_pass=new['linear_recall']>=.95*old['linear_recall'],normal_change_pass=actual[name]['normal_changed_rate']<actual['baseline']['normal_changed_rate'])
    write(OUT/'confirmation.json',result);return result

def paired_repairs(s):
    name=s['selected'];pipeline=CurrentRestorationPipeline('cuda');dets={'baseline':NativeZooScratchDetector(CONFIG,'cuda'),name:NativeZooScratchDetector(OUT/name/'detector.json','cuda')}
    samples=read(OUT/'data_manifest.json')['samples'];lookup={r['id']:r for r in samples};records=[]
    for r in samples:
        if r['split']!='selection' or r['kind']!='structure_line':continue
        folder=OUT/'paired_repairs'/r['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'record.json').exists():records.append(read(folder/'record.json'));continue
        with np.load(r['path']) as z:a=z['image'];y=z['label']
        with np.load(lookup[r['clean']]['path']) as z:clean=z['image']
        row=dict(id=r['id'],polarity=r['polarity'],normal=int((y==0).sum()),positive=int((y==1).sum()))
        for key,det in dets.items():
            m=det.detect(a);b,_=pipeline.repair(a,m);assert not np.any(a[m==0]!=b[m==0]);diff=b.astype('float32')-clean.astype('float32')
            row[key]=dict(damage_squared_error_sum=float((diff[y==1]**2).sum()),normal_absolute_error_sum=float(np.abs(diff[y==0]).sum()))
            Image.fromarray(b).save(folder/(key+'.png'))
        write(folder/'record.json',row);records.append(row)
    metrics={key:dict(damage_mse=rate(sum(r[key]['damage_squared_error_sum'] for r in records),3*sum(r['positive'] for r in records)),normal_mae=rate(sum(r[key]['normal_absolute_error_sum'] for r in records),3*sum(r['normal'] for r in records))) for key in dets}
    result=dict(records=records,metrics=metrics,pass_damage=metrics[name]['damage_mse']<=1.05*metrics['baseline']['damage_mse'],scope='Independent-source paired injected scratches; not real-photo damage quality. Post-selection check, no model reranking.')
    write(OUT/'paired_repairs.json',result);return result

def historical(s):
    rows=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/visual_review.json');name=s['selected']
    detector=NativeZooScratchDetector(OUT/name/'detector.json','cuda');pipeline=CurrentRestorationPipeline('cuda');records=[]
    priority=['D070','D021','N091','N134','N081','P039','D038','D071','D072','N121']
    rows.sort(key=lambda r:priority.index(r['id']) if r['id'] in priority else 999)
    for i,r in enumerate(rows):
        f=OUT/'historical'/r['id'];f.mkdir(parents=True,exist_ok=True)
        if (f/'record.json').exists():records.append(read(f/'record.json'));continue
        a=rgb(r['source']);old=rgb(r['repair']);oldm=np.array(Image.open(r['mask']));start=time.monotonic()
        m=detector.detect(a);b,_=pipeline.repair(a,m);torch.cuda.synchronize();seconds=time.monotonic()-start
        assert np.array_equal(a[m==0],b[m==0]);Image.fromarray(m).save(f/'mask.png');Image.fromarray(b).save(f/'repair.png')
        board([a,old,b],['原图','保留方案：原检测器 + A','结构保护候选 + 同一个 A'],f/'comparison.jpg')
        board([a,overlay(a,oldm),overlay(a,m)],['原图','原自动检测 0.1','候选自动检测 0.1'],f/'detection.jpg')
        rr=dict(id=r['id'],source=r['source'],baseline_repair=r['repair'],baseline_mask=r['mask'],candidate=name,baseline_coverage=float((oldm>0).mean()),candidate_coverage=float((m>0).mean()),baseline_selected_retained=rate(int(((oldm>0)&(m>0)).sum()),int((oldm>0).sum())),outside_mask_changed=0,seconds=seconds,scope=r['scope'],source_file_sha256=sha(r['source']),repair_sha256=sha(f/'repair.png'),mask_sha256=sha(f/'mask.png'))
        write(f/'record.json',rr);records.append(rr);print('HISTORICAL',i+1,r['id'],round(seconds,2),flush=True)
    write(OUT/'historical_results.json',records)

def report(s):
    records=read(OUT/'historical_results.json');cards=[]
    for r in records:
        rid=r['id'];f='historical/'+rid
        cards.append(f'<article><h2>{rid} · {html.escape(r["scope"])}</h2><p>掩膜覆盖：原 {r["baseline_coverage"]:.2%} → 候选 {r["candidate_coverage"]:.2%}；覆盖变化不是准确率或修复质量。</p><a href="{f}/comparison.jpg"><img loading="lazy" src="{f}/comparison.jpg"></a><details><summary>查看自动检测对照</summary><img loading="lazy" src="{f}/detection.jpg"></details><p><a href="{f}/repair.png">候选修复原尺寸</a> · <a href="{f}/mask.png">候选自动掩膜</a></p></article>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>正常结构保护 · 划痕保留对照</title><style>body{font:17px/1.7 system-ui;background:#f3f2ed;color:#243b32;margin:24px}article,header{background:white;padding:22px;margin:22px 0}img{width:100%;height:auto}a{color:#176650}summary{cursor:pointer}</style><header><h1>正常结构保护：60例完整照片对照</h1><p>相同单检测器架构、相同0.1阈值、相同A修复；只调整检测器训练。未使用人工修复掩膜，未叠加温和增强。未更改默认方案。</p><p>检查点由独立来源开发样本选择；这些历史照片不参与训练或检查点选择。它们是反复看过的回归案例，不能称为盲测。</p><p>候选 '+html.escape(s['selected'])+'；选择状态 '+html.escape(s['status'])+'。</p><p><a href="selection.json">选择与门槛</a> · <a href="confirmation.json">来源隔离的确认结果</a> · <a href="paired_repairs.json">配对划痕实际修补</a> · <a href="protocol.json">实验记录</a></p></header>'+''.join(cards)+'</html>'
    (OUT/'index.html').write_text(page,encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['selection','confirmation','historical','report','all']);a=ap.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(OUT/'protocol.json');assert sha(CONFIG)==p['initial_config_sha256'];assert sha(HEAD)==p['A_sha256']
    write(OUT/'evaluation_protocol.json',dict(runner_sha256=sha(__file__),training_protocol_sha256=sha(OUT/'protocol.json'),manual_masks=False,repair_sha256=sha(HEAD),default_changed=False))
    s=select(p)
    if a.stage in ['confirmation','all']:confirmation(p,s);paired_repairs(s)
    if a.stage in ['historical','all']:historical(s)
    if a.stage in ['report','all']:report(s)
