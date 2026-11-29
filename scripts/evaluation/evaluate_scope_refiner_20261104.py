"""Calibrate on development only, then fresh-source tests and whole-photo regression."""
from pathlib import Path
import sys,argparse,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image
from photo_revival.scope_refiner_research import OUT,DETECTOR,load,load_repair,repair,score_image,read,write,sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival.lama_preserve_research import OUT as PREV,PreserveLaMa,tiled as preserve_tiled
from photo_revival.repair_balance_research import OUT as BAL,load as load_balance,tiled as balance_tiled,fill
from scripts.evaluation.evaluate_lama_preserve_20261104 import rgb,overlay,metrics
from scripts.evaluation.evaluate_artefact_current import board
TARGET=[1,2,3,4,5,6,7,9,13]

def detcounts(mask,damage,normal=None):
    m=mask>0;d=damage>0;core=cv2.distanceTransform(d.astype(np.uint8),cv2.DIST_L2,5)>=4
    out=dict(tp=int((m&d).sum()),positive=int(d.sum()),core_tp=int((m&core).sum()),core=int(core.sum()))
    if normal is not None:out.update(fp=int((m&normal).sum()),normal=int(normal.sum()))
    return out

def rates(v):return dict(**dict(v),recall=v['tp']/max(v['positive'],1),core_recall=v['core_tp']/max(v['core'],1),normal_fpr=v['fp']/max(v['normal'],1))

def real_scores(r,model,det):
    path=OUT/'score_cache'/(r['review_id']+'.npz');path.parent.mkdir(exist_ok=True)
    a=rgb(ROOT/r['image'])
    if not path.exists():
        old=det.detect_with_details(a).score;new=score_image(model,a,old)
        np.savez_compressed(path,old=old,new=new)
    with np.load(path) as z:old=z['old'];new=z['new']
    assert old.shape==new.shape==a.shape[:2]
    prior=PREV/'validation'/r['review_id']/'recent/mask.png'
    oldmask=np.array(Image.open(prior)) if prior.exists() else (old>=.1).astype(np.uint8)*255
    return a,old,new,oldmask

def synth_scores(r,model):
    path=OUT/'score_cache'/(r['id']+'.npy');path.parent.mkdir(exist_ok=True)
    with np.load(r['path']) as z:a=z['image'];old=z['score'].astype(np.float32);d=z['damage'];v=z['valid']
    if not path.exists():np.save(path,score_image(model,a,old))
    return a,old,np.load(path),d,v

def detection_stage(p,split):
    model=load();det=NativeZooScratchDetector(DETECTOR,'cuda');thresholds=p['thresholds'] if split=='development' else [read(OUT/'selection.json')['threshold']]
    records=[];totals={'synthetic':collections.defaultdict(collections.Counter),'real':collections.defaultdict(collections.Counter)}
    rows=[r for r in read(OUT/'manifest.json') if r['split']==split]
    for i,r in enumerate(rows):
        a,old,new,d,v=synth_scores(r,model);counts={'old':detcounts(old>=.1,d)}
        counts.update({str(t):detcounts(new>=t,d) for t in thresholds});records.append(dict(id=r['id'],kind=r['kind'],source=r['source'],counts=counts))
        for name,x in counts.items():totals['synthetic'][name].update(x)
        if (i+1)%30==0:print(split,'SYNTHETIC DETECTION',i+1,flush=True)
    for i,r in enumerate(p['real_'+split]):
        a,old,new,oldmask=real_scores(r,model,det);g=np.array(Image.open(ROOT/r['annotation']));assert g.shape==a.shape[:2]
        d=np.isin(g,TARGET);n=g==0;counts={'old':detcounts(oldmask,d,n)};counts.update({str(t):detcounts(new>=t,d,n) for t in thresholds})
        records.append(dict(id=r['review_id'],kind='real',counts=counts))
        for name,x in counts.items():totals['real'][name].update(x)
        print(split,'REAL DETECTION',i+1,'/',len(p['real_'+split]),flush=True)
    result={kind:{name:rates(v) for name,v in data.items()} for kind,data in totals.items()}
    write(OUT/(split+'_detection.json'),dict(summary=result,records=records))
    if split=='development':
        choices={}
        for t in thresholds:
            sr=result['synthetic'];rr=result['real'];name=str(t)
            ng=rr[name]['normal_fpr']<=rr['old']['normal_fpr'];rg=rr[name]['recall']>=.95*rr['old']['recall'];cg=sr[name]['core_recall']>=sr['old']['core_recall']+.10
            score=.6*rr[name]['normal_fpr']/max(rr['old']['normal_fpr'],1e-9)+.4*(1-sr[name]['core_recall'])/max(1-sr['old']['core_recall'],1e-9)
            choices[name]=dict(normal_guard=ng,real_recall_guard=rg,core_gain_guard=cg,passed=ng and rg and cg,score=score)
        eligible=[k for k,v in choices.items() if v['passed']] or list(choices);chosen=min(eligible,key=lambda k:choices[k]['score'])
        write(OUT/'selection.json',dict(threshold=float(chosen),passed=choices[chosen]['passed'],choices=choices,checkpoint_sha256=sha(OUT/'trained/endpoint.pt'),chosen_before_test=True))
        print('THRESHOLD',chosen,choices,flush=True)

def paired_test(p):
    model=load();lama=load_repair();prev=PreserveLaMa().load_adapted(PREV/'trained/endpoint.pt').eval();balance=load_balance('recovery');threshold=read(OUT/'selection.json')['threshold'];records=[]
    rows=[r for r in read(OUT/'manifest.json') if r['split']=='test'];folder=OUT/'paired_test';folder.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        recpath=folder/(r['id']+'.json')
        if recpath.exists():records.append(read(recpath));continue
        a,old,new,d,v=synth_scores(r,model)
        with np.load(r['reference']) as z:y=z['image']
        om=(old>=.1).astype(np.uint8)*255;nm=(new>=threshold).astype(np.uint8)*255
        previous=preserve_tiled(prev,a,om,old);bb=balance_tiled(balance,a,previous,fill(a,om),om,old)
        outputs={'balance':bb,'fixed_lama_old_mask':repair(lama,a,om),'fixed_lama_new_mask':repair(lama,a,nm)}
        core=cv2.distanceTransform(d.astype(np.uint8),cv2.DIST_L2,5)>=4;arms={}
        for name,z in outputs.items():
            e=((z.astype(np.float32)-y.astype(np.float32))**2).mean(2)
            arms[name]=dict(damage=int(d.sum()),damage_se=float(e[d>0].sum()),core=int(core.sum()),core_se=float(e[core].sum()))
        record=dict(id=r['id'],source=r['source'],kind=r['kind'],arms=arms);records.append(record);write(recpath,record)
        if i<12:board([y,a,bb,outputs['fixed_lama_new_mask']],['注入前参考（不等于全图干净）','合成粗痕输入','上一轮平衡','修正检测范围 + 固定LaMa'],folder/(r['id']+'.jpg'))
        if (i+1)%25==0:print('PAIRED REPAIR',i+1,'/',len(rows),flush=True)
    totals=collections.defaultdict(collections.Counter)
    for r in records:
        for name,x in r['arms'].items():totals[name].update(x)
    summary={name:dict(damage_mse=v['damage_se']/max(v['damage'],1),core_mse=v['core_se']/max(v['core'],1),counts=dict(v)) for name,v in totals.items()}
    write(OUT/'test_repair.json',dict(summary=summary,records=records,normal_metric='not computed: unlabelled pre-existing damage outside injected support is unknown'))
    print('PAIRED TEST',summary,flush=True)

def whole(p):
    model=load();det=NativeZooScratchDetector(DETECTOR,'cuda');lama=load_repair();threshold=read(OUT/'selection.json')['threshold'];pp=read(PREV/'protocol.json')
    tasks=[('images',r['id'],r['path'],r['sha256'],r) for r in pp['comparison']]+[('validation',r['review_id'],str(ROOT/r['image']),r['image_sha256'],r) for r in pp['validation']]
    priority=['D038','D071','D072','D021','D070','D005'];tasks.sort(key=lambda r:priority.index(r[1]) if r[1] in priority else 6)
    fresh=read(OUT/'evaluation_protocol.json')['fresh_full_sources'];tasks += [('fresh',r['id'],r['path'],r['sha256'],r) for r in fresh]
    prev=None;balance=None
    for i,(split,rid,path,hash_,r) in enumerate(tasks):
        folder=OUT/split/rid;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'record.json').exists():continue
        a=rgb(path);assert sha(path)==hash_
        if split=='validation':a,s,q,om=real_scores(r,model,det)
        else:
            s=det.detect_with_details(a).score;q=score_image(model,a,s)
            om=np.array(Image.open(PREV/'images'/rid/'recent/mask.png')) if split=='images' else (s>=.1).astype(np.uint8)*255
        nm=(q>=threshold).astype(np.uint8)*255;z=repair(lama,a,nm)
        if split!='fresh':bb=rgb(BAL/split/rid/'recent/balanced.png')
        else:
            if prev is None:prev=PreserveLaMa().load_adapted(PREV/'trained/endpoint.pt').eval();balance=load_balance('recovery')
            previous=preserve_tiled(prev,a,om,s);bb=balance_tiled(balance,a,previous,fill(a,om),om,s)
        Image.fromarray(z).save(folder/'restored.png');Image.fromarray(nm).save(folder/'mask.png');Image.fromarray(om).save(folder/'old_mask.png')
        board([a,bb,z],['原图','上一轮平衡方案','范围修正 + 无Telea修补'],folder/'comparison.jpg');board([a,overlay(a,om),overlay(a,nm)],['原图','原检测0.1','完整范围修正'],folder/'detection.jpg')
        rec=dict(id=rid,source=path,source_sha256=hash_,output_sha256=sha(folder/'restored.png'),mask_sha256=sha(folder/'mask.png'),old_mask_sha256=sha(folder/'old_mask.png'),threshold=threshold,outside_mask_changes=int(np.any(z!=a,2)[nm==0].sum()),mask_fraction=float((nm>0).mean()),old_mask_fraction=float((om>0).mean()))
        assert rec['outside_mask_changes']==0
        if split=='validation':
            g=np.array(Image.open(ROOT/r['annotation']));v=(g==0).astype(np.uint8);rec['normal_metrics']={name:metrics(arr,a,v,np.zeros_like(v),m) for name,arr,m in [('balance',bb,om),('new',z,nm)]};rec['evaluation_group']='development' if rid in {x['review_id'] for x in p['real_development']} else 'test'
        write(folder/'record.json',rec);print('WHOLE PHOTO',i+1,'/',len(tasks),rid,flush=True)

def freeze():
    path=OUT/'evaluation_protocol.json';p=read(OUT/'protocol.json')
    sources=[r for r in read(OUT/'backgrounds.json') if r['split']=='test'];buckets=collections.defaultdict(list)
    for r in sources:buckets[r['content_type']].append(r)
    chosen=[]
    while len(chosen)<12:
        for k in sorted(buckets):
            if buckets[k] and len(chosen)<12:chosen.append(buckets[k].pop(0))
    result=dict(script_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=p['model_sha256'],checkpoint_sha256=sha(OUT/'trained/endpoint.pt'),fresh_full_sources=chosen,fresh_selection='12 sources round-robin by content type, frozen before test outputs',acceptance='Held-out paired full-core MSE<=.90 previous balance; labelled real-test normal MAE<=previous balance; no severe structural regression on qualitative cases. Detection guards separately reported; no default promotion automatically.')
    if path.exists():assert read(path)==result
    else:write(path,result)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['calibrate','test','whole']);args=ap.parse_args();torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    freeze();p=read(OUT/'protocol.json')
    if args.stage=='calibrate':detection_stage(p,'development')
    elif args.stage=='test':
        assert (OUT/'selection.json').exists();detection_stage(p,'test');paired_test(p)
    else:whole(p)
