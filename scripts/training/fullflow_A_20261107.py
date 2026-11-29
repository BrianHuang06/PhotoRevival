"""Controlled local-crop versus production-flow input adaptation; no runtime edits."""
from pathlib import Path
import sys,os,json,random,time,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,cv2,torch
from PIL import Image,ImageOps
from photo_revival.face_loss_research import read,write,sha,tensor,plane,l1,mse,gradient
from photo_revival.current_restoration import CurrentRestorationPipeline,CONFIG,HEAD
from photo_revival.telea_residual_pilot import load_head,MODEL_CONFIG
from scripts.evaluation.evaluate_face_loss_20261104 import panel,metric,average
OUT=ROOT/'artifacts/evaluations/fullflow_A_20261107'
def rgb(p):
    with Image.open(p) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))
def degrade(y,kind,seed):
    if kind=='normal':return y.copy()
    rng=np.random.default_rng(seed);h,w=y.shape[:2];layer=np.zeros((h,w),np.uint8)
    for j in range(8):
        cx,cy=rng.uniform(.1,.9)*w,rng.uniform(.1,.9)*h
        pts=np.rint([[cx-rng.uniform(20,100),cy-180],[cx,cy],[cx+rng.uniform(-80,80),cy+180]]).astype(np.int32)
        cv2.polylines(layer,[pts],False,255,[2,5,9][j%3],cv2.LINE_AA)
    if kind=='white_loss':
        cv2.rectangle(layer,(w//3,h//3),(w//3+35,h//3+120),255,-1)
    alpha=layer.astype(np.float32)/255*.9;value=15 if kind=='dark' else 245
    return np.rint(y*(1-alpha[...,None])+value*alpha[...,None]).astype(np.uint8)
def prepare():
    OUT.mkdir(exist_ok=True,parents=True);folder=OUT/'pairs';folder.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():return
    sources=read(ROOT/'artifacts/evaluations/lama_preserve_20261104/protocol.json')['normal_sources']
    pipe=CurrentRestorationPipeline('cuda').load();rows=[];full=[];checks=[]
    for si,source in enumerate(sources):
        assert sha(source['path'])==source['sha256'];y=rgb(source['path']);h,w=y.shape[:2]
        pad=((64,((h+383)//384)*384-h+64),(64,((w+383)//384)*384-w+64))
        py=np.pad(y,(*pad,(0,0)),mode='reflect')
        valid=np.pad(np.ones((h,w),np.uint8),pad)
        for ki,kind in enumerate(['normal','bright','dark','white_loss']):
            x=degrade(y,kind,20261107+si*10+ki);m=pipe.detector.detect(x)
            tiles=[(yy,xx,min(384,h-yy),min(384,w-xx)) for yy in range(0,h,384) for xx in range(0,w,384) if (m[yy:yy+384,xx:xx+384]>0).any()]
            # Two predetermined spatial quantiles, independent of restoration errors.
            chosen=sorted(set([0,len(tiles)//2])) if tiles else [];captured={};counter=[0]
            def hook(module,args):
                i=counter[0];counter[0]+=1
                if i in chosen:captured[i]=args[0].detach().cpu().clone()
            handle=pipe.head.register_forward_pre_hook(hook)
            out,t=pipe.repair(x,m);handle.remove();assert counter[0]==len(tiles)
            for ti in chosen:
                yy,xx,rh,rw=tiles[ti];inp=captured[ti];px=np.rint((inp[0,:3].permute(1,2,0).numpy()+1)*127.5).clip(0,255).astype(np.uint8)
                pt=np.rint((inp[0,3:6].permute(1,2,0).numpy()+1)*127.5).clip(0,255).astype(np.uint8)
                pm=inp[0,6].numpy().astype(np.uint8);target=py[yy:yy+512,xx:xx+512];v=np.zeros((512,512),np.uint8);v[64:64+rh,64:64+rw]=1
                lm=(pipe.detector.detect(px)>0).astype(np.uint8);lt=cv2.inpaint(px,lm*255,3,cv2.INPAINT_TELEA);lt[lm==0]=px[lm==0]
                d=(np.max(abs(px.astype(np.int16)-target.astype(np.int16)),axis=2)>2).astype(np.uint8)
                reconstructed=torch.cat([2*tensor(px)-1,2*tensor(pt)-1,plane(pm),torch.zeros((1,7,512,512),device='cuda')],1)
                assert torch.equal(reconstructed.cpu(),inp)
                with torch.no_grad():pred=pipe.head(reconstructed)[0,:,64:64+rh,64:64+rw].permute(1,2,0).cpu().numpy()
                pred=np.rint(pred*255).clip(0,255).astype(np.uint8);support=pm[64:64+rh,64:64+rw]>0
                err=int(np.max(abs(pred[support].astype(int)-out[yy:yy+rh,xx:xx+rw][support].astype(int)))) if support.any() else 0;assert err==0
                key=f'{source["id"]}_{kind}_{ti}';path=folder/(key+'.npz')
                np.savez_compressed(path,x=px,y=target,valid=v,damage=d,full_mask=pm,full_telea=pt,local_mask=lm,local_telea=lt)
                rows.append(dict(id=key,path=str(path),sha256=sha(path),source=source['id'],split=source['split'],kind=kind,shape=[h,w],origin=[yy,xx],local_selected=int((lm*v).sum()),full_selected=int((pm*v).sum())))
                checks.append(dict(id=key,input_exact=True,output_max_error=err,mask_disagreement=int(((pm!=lm)*v).sum()),telea_mae=float(np.abs(pt.astype(float)-lt.astype(float))[v>0].mean())))
            if source['split']!='train':
                dest=OUT/'held_inputs';dest.mkdir(exist_ok=True);key=source['id']+'_'+kind
                Image.fromarray(x).save(dest/(key+'.png'));Image.fromarray(m).save(dest/(key+'_mask.png'))
                full.append(dict(id=key,source=source['id'],target=source['path'],input=str(dest/(key+'.png')),mask=str(dest/(key+'_mask.png')),kind=kind,shape=[h,w]))
        print('SOURCE',si+1,len(sources),source['id'],flush=True)
    write(OUT/'manifest.json',rows);write(OUT/'held_sources.json',full);write(OUT/'input_parity.json',checks)
    write(OUT/'protocol.json',dict(date='2026-11-07',seed=20261107,steps=1200,lr=2e-5,microbatches=2,loss='damage MSE + normal L1 + .1 valid gradient; identical in both arms',
        A=str(HEAD),A_sha256=sha(HEAD),detector=str(CONFIG),detector_sha256=sha(CONFIG),detector_checkpoint_sha256=read(CONFIG)['checkpoint_sha256'],manifest_sha256=sha(OUT/'manifest.json'),sources=sources,
        arms=['local','full'],intervention='Same native RGB/target/window and supervision core. local recomputes detector and Telea inside512; full captures exact production forward inputs after whole-photo detection and max1024 Telea. Both methods use the same frozen detector weights.',
        selection='Fixed final1200; no tuning on held results. >=10% normal improvement vs local, damage<=1.05 local/A and each type<=1.05 local; actual historical visual review required.',
        limits=['35 visually reviewed normal sources, 29train6development; only one native>1024 development source.','Old source audit applies, no new independent blind test.','Synthetic line/chip damage, not true paired old-photo restoration.','This isolates combined detector context and Telea preprocessing; not their separate causal contributions.','Both arms use core-only loss for fair geometry; local is controlled old-style input generation, not byte-identical rerun of previous dataset.'],default_changed=False))
def train(arm):
    p=read(OUT/'protocol.json');dest=OUT/arm;dest.mkdir(exist_ok=True)
    if (dest/'head.pt').exists():return
    torch.manual_seed(p['seed']);rng=random.Random(p['seed']);rows=[r for r in read(OUT/'manifest.json') if r['split']=='train' and r['local_selected'] and r['full_selected']]
    for r in rows:assert sha(r['path'])==r['sha256']
    pools=[[r for r in rows if r['kind']=='normal'],[r for r in rows if r['kind']!='normal']];assert all(pools)
    schedule=[[rng.choice(pool) for pool in pools] for i in range(p['steps'])];write(dest/'schedule.json',[[r['id'] for r in pair] for pair in schedule])
    model=load_head(HEAD,'cuda').train().requires_grad_(True);opt=torch.optim.Adam(model.parameters(),lr=p['lr']);start=time.monotonic();history=[];window=[]
    for step,pair in enumerate(schedule,1):
        opt.zero_grad(set_to_none=True)
        for r in pair:
            with np.load(r['path']) as a:
                x,y=tensor(a['x']),tensor(a['y']);m,t=plane(a[arm+'_mask']),tensor(a[arm+'_telea']);v,d=plane(a['valid']),plane(a['damage'])
            inp=torch.cat([2*x-1,2*t-1,m,torch.zeros((1,7,512,512),device='cuda')],1);out=x+m*(model(inp)-x)
            dl=mse(out,y,m*v*d);nl=l1(out,y,m*v*(1-d));edge=gradient(y+v*(out-y),y,v);loss=dl+nl+.1*edge
            assert torch.isfinite(loss);(loss/2).backward();window.append([float(dl.detach()),float(nl.detach())])
        torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if step%100==0:
            record=dict(step=step,means=np.mean(window,axis=0).tolist(),seconds=time.monotonic()-start);history.append(record);window=[];print(arm,record,flush=True)
    torch.save(dict(model_config=MODEL_CONFIG,model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},protocol_sha256=sha(OUT/'protocol.json')),dest/'head.pt')
    model.eval()
    with torch.no_grad():err=float((model(inp)-load_head(dest/'head.pt','cuda')(inp)).abs().max())
    assert err==0;write(dest/'training.json',dict(history=history,steps=p['steps'],microbatches=2400,seconds=time.monotonic()-start,reload_error=err,sha256=sha(dest/'head.pt'),sampled_sources=len({r['source'] for pair in schedule for r in pair}),default_changed=False))
def evaluate():
    pipe=CurrentRestorationPipeline('cuda').load();models={'A':pipe.head,**{arm:load_head(OUT/arm/'head.pt','cuda').requires_grad_(False) for arm in ['local','full']}};records=[]
    for r in read(OUT/'held_sources.json'):
        x,y=rgb(r['input']),rgb(r['target']);m=rgb(r['mask'])[:,:,0]>0;d=np.max(abs(x.astype(int)-y.astype(int)),axis=2)>2;preds=[]
        for arm,model in models.items():
            pipe.head=model;out,_=pipe.repair(x,m.astype(np.uint8)*255);assert np.array_equal(out[~m],x[~m]);preds.append(out)
            records.append(dict(id=r['id'],source=r['source'],kind=r['kind'],arm=arm,normal_mae=metric(out,y,m*~d),damage_mse=metric(out,y,m*d,2),all_damage_mse=metric(out,y,d,2),large=max(r['shape'])>1024,normal_pixels=int((m*~d).sum()),selected_damage_pixels=int((m*d).sum()),all_damage_pixels=int(d.sum())))
        dest=OUT/'held';dest.mkdir(exist_ok=True);panel([y,x,*preds],['参照','合成破损','现有A','图块输入训练','整图流程训练'],dest/(r['id']+'.jpg'),width=350)
    write(OUT/'paired_records.json',records)
    summary={arm:{k:average([r for r in records if r['arm']==arm],k) for k in ['normal_mae','damage_mse','all_damage_mse']} for arm in models};write(OUT/'summary.json',summary);print('SUMMARY',summary,flush=True)
    old=ROOT/'artifacts/evaluations/face_loss_20261104';historical=[]
    for i,r in enumerate(read(old/'historical_records.json')):
        assert sha(r['source'])==r['source_sha256']
        x=rgb(r['source']);mp=old/'historical'/r['id']/'mask.png';assert sha(mp)==r['mask_sha256'];mask=rgb(mp)[:,:,0];base=r['outputs']['A'];assert sha(base['path'])==base['sha256'];preds=[rgb(base['path'])]
        dest=OUT/'historical'/r['id'];dest.mkdir(exist_ok=True,parents=True)
        for arm in ['local','full']:
            path=dest/(arm+'.png');pipe.head=models[arm];out,_=pipe.repair(x,mask);assert np.array_equal(out[mask==0],x[mask==0]);Image.fromarray(out).save(path);preds.append(out)
        panel([x,*preds],['原图','现有A','图块输入训练','整图流程训练'],dest/'comparison.jpg',width=450)
        boxes=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/detail_boxes.json')
        if r['id'] in boxes:
            h,w=x.shape[:2];a,b,c,d=np.rint(np.array(boxes[r['id']])*[w,h,w,h]).astype(int);panel([z[b:d,a:c] for z in [x,*preds]],['原图局部','现有A','图块输入训练','整图流程训练'],dest/'detail.jpg',width=400)
        historical.append(dict(id=r['id'],source=r['source'],source_sha256=sha(r['source']),mask_sha256=sha(mp),outside_mask_changed=0,outputs={arm:dict(path=str(dest/(arm+'.png')),sha256=sha(dest/(arm+'.png'))) for arm in ['local','full']}));print('HISTORICAL',i+1,60,flush=True)
    write(OUT/'historical_records.json',historical)
    page='<html lang="zh"><meta charset="utf-8"><title>A整图流程训练对照</title><style>body{font:18px system-ui;background:#f5f4ed;color:#234;margin:25px}img{width:100%;height:auto}article{margin:30px 0;background:white;padding:14px}p{line-height:1.7}</style><h1>固定检测器与A结构：图块输入 / 整图流程输入</h1><p>三种修复均使用相同生产流程和缓存的自动掩码。未开启温和增强。完整画面对照如下；合成留出仅6张来源，其中超过1024的仅1张，不能据此推断普遍收益。默认方案未替换。</p><p><a href="report.md">实验结论</a> · <a href="summary.json">配对指标</a></p>'
    order=['D070','D071','D021','N134','N081','P039'];historical.sort(key=lambda r:(order.index(r['id']) if r['id'] in order else 99,r['id']))
    for r in historical:
        k=r['id'];page+=f'<article><h2>{k}</h2><img loading="lazy" src="historical/{k}/comparison.jpg"><a href="historical/{k}/full.png">整图流程训练原尺寸</a> · <a href="historical/{k}/local.png">图块训练原尺寸</a></article>'
    for r in read(OUT/'held_sources.json'):page+=f'<article><h2>合成对照 {r["id"]}</h2><img loading="lazy" src="held/{r["id"]}.jpg"></article>'
    (OUT/'index.html').write_text(page,encoding='utf8')
if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    command=sys.argv[1]
    if command=='prepare':prepare()
    elif command in ['local','full']:train(command)
    elif command=='evaluate':evaluate()
