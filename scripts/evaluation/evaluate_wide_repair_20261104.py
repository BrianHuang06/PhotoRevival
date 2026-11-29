"""Select on paired sources, then restore all historical cases with exact old masks."""
from pathlib import Path
import sys,argparse,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image
from photo_revival.wide_repair_research import OUT,BAL,PREV,load,read,write,sha,tiled
from photo_revival.lama_preserve_research import PreserveLaMa
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.evaluation.evaluate_lama_preserve_20261104 import metrics,rgb
from scripts.evaluation.evaluate_artefact_current import board

def measured(z,y,v,d,m):
    r=metrics(z,y,v,d,m);core=(cv2.distanceTransform(d.astype(np.uint8),cv2.DIST_L2,5)>=4)&(v>0)
    e=((z.astype(np.float32)-y.astype(np.float32))**2).mean(2)
    r.update(core_pixels=int(core.sum()),core_squared_error=float(e[core].sum()),selected_core_pixels=int((core&(m>0)).sum()),selected_core_squared_error=float(e[core&(m>0)].sum()))
    return r

def aggregate(records,sources,wide=False,kind=None):
    totals=collections.defaultdict(collections.Counter)
    for r in records:
        if r['source'] not in sources or r['kind'].startswith('wide_')!=wide or (kind and r['kind']!=kind):continue
        for name,v in r['arms'].items():totals[name].update(v)
    return {name:dict(damage_mse=v['damage_squared_error']/max(v['damage_pixels'],1),normal_mae=v['normal_absolute_error']/max(v['normal_pixels'],1),core_mse=v['core_squared_error']/max(v['core_pixels'],1),selected_core_mse=v['selected_core_squared_error']/max(v['selected_core_pixels'],1),core_coverage=v['selected_core_pixels']/max(v['core_pixels'],1),counts=dict(v)) for name,v in totals.items()}

def development(p):
    # Telea-dependent models are comparisons ONLY, never inputs to new models.
    from photo_revival.repair_balance_research import load as load_balance,tiled as balance_tiled
    from photo_revival.current_restoration import CurrentRestorationPipeline
    models={arm:load(arm) for arm in p['arms']};prev=PreserveLaMa().load_adapted(PREV/'trained/endpoint.pt').eval()
    balance=load_balance('recovery');pipeline=CurrentRestorationPipeline()
    old={r['id']:r for r in read(BAL/'development.json') if r['detector']==1}
    path=OUT/'development.json';records=read(path) if path.exists() else [];done={r['id'] for r in records}
    rows=[r for r in read(OUT/'manifest.json') if r['split']=='development']
    for i,r in enumerate(rows):
        if r['id'] in done:continue
        with np.load(r['path']) as z:a,y,v,d,s=[z[k] for k in ['x','y','valid','damage','score1']]
        m=(s>=.1).astype(np.uint8)*255
        if r['kind'].startswith('wide_'):
            previous=tiled(prev,a,m,s);aa,telea=pipeline.repair(a,m);bb=balance_tiled(balance,a,previous,telea,m,s)
            arms={name:measured(z,y,v,d,m) for name,z in [('A',aa),('previous',previous),('balance',bb)]}
        else:
            o=old[r['id']]['arms'];arms={name:o[key] for name,key in [('A','A'),('previous','previous'),('balance','recovery')]}
        for name,model in models.items():arms[name]=measured(tiled(model,a,m,s),y,v,d,m)
        records.append(dict(id=r['id'],source=r['source'],kind=r['kind'],detector=1,arms=arms));write(path,records)
        if (i+1)%15==0:print('PAIRED',i+1,'/',len(rows),flush=True)
    original=aggregate(records,p['selection_sources']);wide=aggregate(records,p['selection_sources'],True);decisions={}
    for arm in p['arms']:
        nlimit=original['previous']['normal_mae']+.30*(original['A']['normal_mae']-original['previous']['normal_mae'])
        ng=original[arm]['normal_mae']<=nlimit;dg=original[arm]['damage_mse']<=1.03*original['balance']['damage_mse'];wg=wide[arm]['core_mse']<=.95*wide['balance']['core_mse']
        kg={}
        for kind in ['scratch','target_scratch','loss']:
            k=aggregate(records,p['selection_sources'],False,kind);kg[kind]=k[arm]['damage_mse']<=1.10*k['balance']['damage_mse']
        score=.6*original[arm]['normal_mae']/max(original['A']['normal_mae'],1e-8)+.2*original[arm]['damage_mse']/max(original['balance']['damage_mse'],1e-8)+.2*wide[arm]['core_mse']/max(wide['balance']['core_mse'],1e-8)
        decisions[arm]=dict(normal_limit=nlimit,normal_guard=ng,damage_guard=dg,wide_core_guard=wg,kind_guards=kg,passed=ng and dg and wg and all(kg.values()),score=score)
    candidates=[a for a,d in decisions.items() if d['passed']] or [a for a,d in decisions.items() if d['normal_guard']] or list(decisions)
    choice=min(candidates,key=lambda a:decisions[a]['score'])
    groups={phase:{'original':aggregate(records,sources),'wide':aggregate(records,sources,True)} for phase,sources in [('selection',p['selection_sources']),('confirmation',p['confirmation_sources']),('all',p['selection_sources']+p['confirmation_sources'])]}
    write(OUT/'selection.json',dict(selected=choice,passed=decisions[choice]['passed'],decisions=decisions,groups=groups,selected_checkpoint_sha256=sha(OUT/choice/'endpoint.pt'),chosen_before_historical=True))
    print('SELECTED',choice,decisions,flush=True)

def real(p):
    choice=read(OUT/'selection.json');arm=choice['selected'];model=load(arm);pp=read(PREV/'protocol.json')
    detectors=[NativeZooScratchDetector(d['config'],'cuda') for d in pp['detectors']]
    tasks=[('images',r['id']) for r in pp['comparison']]+[('validation',r['review_id']) for r in pp['validation']]
    priority=['D038','D021','D070','D071','D072','D005'];tasks.sort(key=lambda t:priority.index(t[1]) if t[1] in priority else 6)
    for i,(split,rid) in enumerate(tasks):
        for label,di in ([('recent',1),('retained',0)] if split=='images' else [('recent',1)]):
            old=PREV/split/rid/label;folder=OUT/split/rid/label;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'record.json').exists():continue
            prior=read(old/'record.json');a=rgb(prior['source']);assert sha(prior['source'])==prior['source_sha256'];m=np.array(Image.open(old/'mask.png'));assert sha(old/'mask.png')==prior['mask_sha256']
            s=detectors[di].detect_with_details(a).score;z=tiled(model,a,m,s);Image.fromarray(z).save(folder/'trained.png')
            previous=rgb(old/'adapted.png');bb=rgb(BAL/split/rid/label/'balanced.png')
            board([a,previous,bb,z],['原图','上一轮少涂抹','上一轮平衡方案','本轮无Telea粗痕训练'],folder/'comparison.jpg')
            board([a,bb,z],['原图','上一轮平衡方案','本轮无Telea粗痕训练'],folder/'short.jpg')
            board([a,rgb(old/'A.png'),rgb(old/'pretrained.png'),z],['原图','现有A','纯预训练LaMa','本轮无Telea粗痕训练'],folder/'baselines.jpg')
            record=dict(id=rid,selected=arm,source=prior['source'],source_sha256=prior['source_sha256'],previous_record_sha256=sha(old/'record.json'),automatic_mask_sha256=sha(old/'mask.png'),output_sha256=sha(folder/'trained.png'),outside_mask_changes=int(np.any(z!=a,2)[m==0].sum()))
            assert record['outside_mask_changes']==0
            if split=='validation':
                row=next(r for r in pp['validation'] if r['review_id']==rid);g=np.array(Image.open(ROOT/row['annotation']));v=(g==0).astype(np.uint8)
                record['normal_metrics']=metrics(z,a,v,np.zeros_like(v),m)
            write(folder/'record.json',record)
        print('REAL',i+1,'/',len(tasks),rid,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['development','real']);args=ap.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(OUT/'protocol.json');frozen=dict(script_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(ROOT/'src/photo_revival/wide_repair_research.py'),checkpoints={arm:sha(OUT/arm/'endpoint.pt') for arm in p['arms']})
    if (OUT/'evaluation_protocol.json').exists():assert read(OUT/'evaluation_protocol.json')==frozen
    else:write(OUT/'evaluation_protocol.json',frozen)
    development(p) if args.stage=='development' else real(p)
