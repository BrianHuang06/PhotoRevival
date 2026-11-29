"""Frozen repair-first evaluation: no threshold or checkpoint selection."""
from pathlib import Path
import json,sys,time
import numpy as np
import cv2
import torch
from PIL import Image
from scripts.training import pilot_local_abrasion_verified as exp
from scripts.evaluation import evaluate_native_point_coverage as old
from photo_revival import detector_zoo_models as models
from photo_revival.native_zoo_detection import NativeZooScratchDetector

ROOT,OUT,data,base=exp.ROOT,exp.OUT,exp.data,exp.base
read,write,sha,digest=exp.read,exp.write,exp.sha,exp.digest
ARMS=['original','control','abrasion']


def manifest(p):
    rows=[dict(key=f'dev_{i:03d}',slice='wear_only' if j['condition']=='spot_only' else 'wear_with_line',source_id=j['source_id'],kind='wear',job=j) for i,j in enumerate(p['evaluation'])]
    for j in p['point_retention']:rows.append(dict(key=f'dev_{len(rows):03d}',slice='point_mixed',source_id=j['source_id'],kind='point',job=j))
    for j in p['line_retention']:rows.append(dict(key=f'dev_{len(rows):03d}',slice='line',source_id=j['source_id'],kind='line',job=j))
    for sid in p['source_roles']['selection']:
        j=next(j for j in p['evaluation'] if j['source_id']==sid)
        rows.append(dict(key=f'dev_{len(rows):03d}',slice='clean',source_id=sid,kind='clean',job=j))
    assert len(rows)==120
    return rows


def load(row):
    j=row['job'];kind=row['kind']
    if kind=='wear':return data.render(j)[:4]
    if kind=='point':
        x,c,m=old.load(j);return x,c,m['any_visible'],m['normal_proxy']
    if kind=='clean':
        c,ignore=data.base.data.background(j['crop_id']);return c,c,np.zeros(c.shape[:2],bool),~ignore
    x=base.image(j['files']['input']['path']);c=base.image(j['clean_path']);y=base.image(j['files']['truth']['path'],True)>0;ignore=base.image(j['files']['ignore']['path'],True)>0
    return x,c,y,~(y|ignore)


def measure(x,c,y,a,mask):
    pred=mask>0;out=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
    assert np.array_equal(out[~pred],x[~pred])
    err=(out.astype(np.int64)-c)**2;inp=(x.astype(np.int64)-c)**2
    stats=dict(regions={name:dict(pixels=int(region.sum()),sse=int(err[region].sum()),input_sse=int(inp[region].sum())) for name,region in [('full',np.ones(y.shape,bool)),('visible',y),('background',a)]},
        tp=int((pred&y).sum()),fp_weak_background=int((pred&a).sum()),fn=int((~pred&y).sum()),selected_pixels=int(pred.sum()),
        mask_pixel_sha256=digest(mask),repair_pixel_sha256=digest(out),input_pixel_sha256=digest(x))
    return out,stats


def summarize(records):
    result={}
    for arm in ARMS:
        result[arm]={}
        for t in [.95,.8]:
            result[arm][str(t)]={}
            for slice in ['wear_only','wear_with_line','point_mixed','line','clean']:
                rr=[r for r in records if r['arm']==arm and r['threshold']==t and r['slice']==slice];per={}
                for sid in sorted({r['source_id'] for r in rr}):
                    ss=[r for r in rr if r['source_id']==sid];v={}
                    for region in ['full','visible','background']:
                        n=sum(r['regions'][region]['pixels'] for r in ss)
                        v[region+'_mse']=sum(r['regions'][region]['sse'] for r in ss)/(3*n) if n else None
                        v[region+'_input_mse']=sum(r['regions'][region]['input_sse'] for r in ss)/(3*n) if n else None
                    tp=sum(r['tp'] for r in ss);fp=sum(r['fp_weak_background'] for r in ss);fn=sum(r['fn'] for r in ss)
                    v.update(recall=tp/(tp+fn) if tp+fn else None,weak_precision=tp/(tp+fp) if tp+fp else None)
                    per[sid]=v
                macro={key:float(np.mean([v[key] for v in per.values() if v[key] is not None])) if any(v[key] is not None for v in per.values()) else None for key in next(iter(per.values()))}
                result[arm][str(t)][slice]=dict(macro=macro,per_source=per)
    return result


def evaluate():
    p=exp.frozen();base.configure();cv2.setNumThreads(1)
    assert read(OUT/'abrasion/complete.json')['updates']==1280
    assert not (OUT/'evaluation_started.json').exists()
    rows=manifest(p);write(OUT/'evaluation_manifest.json',rows)
    write(OUT/'evaluation_started.json',dict(evaluator_sha256=sha(Path(__file__)),protocol_sha256=sha(OUT/'protocol.json'),conditions=120,thresholds=p['thresholds']))
    configs=dict(original=p['init']['checkpoint'],control=str(base.OUT/'expanded/endpoint.pt'),abrasion=str(OUT/'abrasion/endpoint.pt'))
    prior_records={}
    for line in (ROOT/'artifacts/evaluations/native_point_workpoints_20261029/records.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['arm'] in ['line','expanded'] and r['threshold'] in p['thresholds']:prior_records[r['arm'],r['id'],r['threshold']]=r
    previewkeys={r['key'] for r in rows if r['kind']=='wear' and r['job']['condition']=='spot_only' and r['job']['strength']==1.}
    previewkeys|={'dev_074','dev_078','dev_081','dev_094','dev_096','dev_097'}
    records=[];calls=0;replays=0;start=time.perf_counter()
    for arm,path in configs.items():
        model=base.load_model(path)
        for i,row in enumerate(rows):
            x,c,y,a=load(row)
            with torch.inference_mode():score=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
            calls+=1;assert np.isfinite(score).all()
            for t in p['thresholds']:
                mask=(score>=t).astype(np.uint8)*255;out,stats=measure(x,c,y,a,mask)
                folder=OUT/'masks'/arm;folder.mkdir(parents=True,exist_ok=True);Image.fromarray(mask).save(folder/f'{row["key"]}_{t}.png')
                if row['kind']=='point' and arm!='abrasion':
                    previous=prior_records['expanded' if arm=='control' else 'line',row['job']['id'],t]
                    assert previous['mask_pixel_sha256']==stats['mask_pixel_sha256'] and previous['repair_pixel_sha256']==stats['repair_pixel_sha256']
                    assert previous['regions']['full']['sse']==stats['regions']['full']['sse'];replays+=1
                records.append(dict(key=row['key'],source_id=row['source_id'],slice=row['slice'],arm=arm,threshold=t,**stats))
                if row['key'] in previewkeys and t==.95:
                    folder=OUT/'examples'/row['key'];folder.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(x).save(folder/'input.png');Image.fromarray(c).save(folder/'reference.png');Image.fromarray(out).save(folder/f'{arm}.png')
            if (i+1)%40==0:print(arm,i+1,'/120',flush=True)
        del model;torch.cuda.empty_cache()
    write(OUT/'evaluation_records.json',records);write(OUT/'summary.json',summarize(records))
    for key in sorted(previewkeys):
        folder=OUT/'examples'/key
        arrays=[np.array(Image.open(folder/(name+'.png'))) for name in ['input','reference','control','abrasion']]
        data.board(arrays,['受损输入','合成前弱参考','原配方 0.95','新配方 0.95'],folder/'comparison.png',width=320)
    write(OUT/'evaluation_complete.json',dict(status='completed',network_calls=calls,score_rows=len(records),prior_point_output_replays=replays,seconds=time.perf_counter()-start,example_keys=sorted(previewkeys)))
    print('Synthetic evaluation complete.',flush=True)


def real():
    p=exp.frozen();base.configure();cv2.setNumThreads(1)
    assert not (OUT/'real_complete.json').exists()
    detector=NativeZooScratchDetector(OUT/'abrasion_research_detector.json',device='cuda');rows=[]
    for entry in p['real']:
        key=entry['key'];prior=ROOT/'artifacts/evaluations/native_point_visual_comparison_20261029'/key
        x=np.array(Image.open(prior/'input.png'));result=detector.detect_with_details(x);folder=OUT/'real'/key;folder.mkdir(parents=True)
        Image.fromarray(x).save(folder/'input.png');outputs={}
        for t in p['thresholds']:
            mask=(result.score>=t).astype(np.uint8)*255;out=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
            assert np.array_equal(out[mask==0],x[mask==0]);Image.fromarray(mask).save(folder/f'mask_{t}.png');Image.fromarray(out).save(folder/f'abrasion_{t}.png')
            ctrl=np.array(Image.open(prior/f'restored_{t}.png'));Image.fromarray(ctrl).save(folder/f'control_{t}.png');outputs[t]=(ctrl,out)
            rows.append(dict(key=key,threshold=t,selected_pixels=int((mask>0).sum()),mask_fraction=float((mask>0).mean()),input_sha256=digest(x),mask_sha256=digest(mask),output_sha256=digest(out),metadata=result.metadata))
        from scripts.diagnostics.local_abrasion_repair_probe import board
        for t in p['thresholds']:
            ctrl,out=outputs[t];board([x,ctrl,out],['原图',f'原配方 {t}',f'新配方 {t}'],folder/f'full_{t}.png',width=350)
            if key=='damaged_obvious_000803':
                for name,box in [('left',[64,96,304,928]),('face',[336,208,568,504])]:board([x,ctrl,out],['原图',f'原配方 {t}',f'新配方 {t}'],folder/f'{name}_{t}.png',box,width=320)
            else:board([x,ctrl,out],['原图',f'原配方 {t}',f'新配方 {t}'],folder/f'detail_{t}.png',entry['crop'],width=320)
        print('Real',key,'completed',flush=True)
    write(OUT/'real_records.json',rows);write(OUT/'real_complete.json',dict(status='completed',photos=3,new_detector_tile_calls=sum(len(r['metadata']['tiles']) for r in rows if r['threshold']==.95),new_repair_outputs=6,control_outputs_reused=6))


if __name__=='__main__':{'evaluate':evaluate,'real':real}[sys.argv[1]]()
