"""Three matched loss balances using frozen production-flow A inputs."""
from pathlib import Path
import sys,time,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.fullflow_A_20261107 import (OUT as PREV,read,write,sha,rgb,tensor,plane,l1,mse,gradient,panel,metric,average,np,torch,cv2,Image,CurrentRestorationPipeline,CONFIG,HEAD,load_head,MODEL_CONFIG)
OUT=ROOT/'artifacts/evaluations/tradeoff_A_20261107'
ARMS={'protect':{'normal':1.5,'damage':.5,'label':'偏保护'},'balance':{'normal':1.,'damage':1.,'label':'折中'},'repair':{'normal':.5,'damage':1.5,'label':'偏去痕'}}
HISTORY=ROOT/'artifacts/evaluations/face_loss_20261104'

def init():
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'protocol.json').exists():return
    previous=read(PREV/'protocol.json');verified=read(PREV/'verification.json');assert verified['status']=='passed'
    assert sha(HEAD)==previous['A_sha256'];assert sha(CONFIG)==previous['detector_sha256'];assert sha(read(CONFIG)['checkpoint'])==previous['detector_checkpoint_sha256']
    manifest=read(PREV/'manifest.json');assert sha(PREV/'manifest.json')==previous['manifest_sha256']
    for r in manifest:assert sha(r['path'])==r['sha256']
    schedule=read(PREV/'full/schedule.json');write(OUT/'schedule.json',schedule)
    sourcefiles=['protocol.json','manifest.json','held_sources.json','input_parity.json','source_audit.json','verification.json','full/head.pt','full/training.json','historical_records.json']
    files={str(PREV/f):sha(PREV/f) for f in sourcefiles}
    for r in read(PREV/'held_sources.json'):
        for k in ['input','mask','target']:files[r[k]]=sha(r[k])
    for r in previous['sources']:assert sha(r['path'])==r['sha256']
    code=['scripts/training/tradeoff_A_20261107.py','scripts/training/fullflow_A_20261107.py','src/photo_revival/current_restoration.py','src/photo_revival/native_zoo_detection.py','src/photo_revival/face_loss_research.py']
    write(OUT/'protocol.json',dict(date='2026-11-07',arms=ARMS,seed=20261107,steps=1200,microbatches_per_step=2,lr=2e-5,edge_weight=.1,initial_A=str(HEAD),A_sha256=sha(HEAD),detector_config=str(CONFIG),detector_sha256=sha(CONFIG),detector_checkpoint_sha256=sha(read(CONFIG)['checkpoint']),
        input_files=files,code={f:sha(ROOT/f) for f in code},schedule_sha256=sha(OUT/'schedule.json'),data='Same 219 eligible patches from 29 training originals; frozen production full_mask/full_telea; 6 historical held originals and 60 real regression photos. No new labels, masks, sources or augmentation.',
        comparison='All three start from original A, same final1200 endpoint, schedule, optimizer and input tensors; only normal/damage loss weights vary. Balance reproduces previous full arm; coefficient sum2, edge coefficient fixed.',
        selection=dict(priority='Normal preservation slightly favored; one-sided regression permitted, no requirement for simultaneous improvement.',provisional_cost_bounds=dict(overall_damage_ratio_vs_A=1.05,each_damage_type_ratio_vs_A=1.10),rule='Find nondominated candidates on source-macro normal/damage errors. Among candidates within provisional damage cost bounds and normal mean <= original A, prefer lowest normal error. Also report pure-normal, per-source/type costs and inspect real images. If none fit, report nearest tradeoff without declaring success. These bounds are an operational interpretation, not user-provided tolerances or statistical guarantees.',deployment='Research recommendation only; do not replace defaults from six-source metrics alone.'),
        limits=['6 reused held sources, only one >1024, single seed; not an independent blind test.','Synthetic marks and visually reviewed reference images are not real clean/damaged ground truth.','Loss coefficients describe training preference, not guaranteed output ranking.'],default_changed=False))
    print('FROZEN',dict(ARMS),flush=True)

def assert_inputs(p):
    assert sha(HEAD)==p['A_sha256'];assert sha(CONFIG)==p['detector_sha256'];assert sha(read(CONFIG)['checkpoint'])==p['detector_checkpoint_sha256']
    amendment=read(OUT/'numeric_tolerance_amendment.json') if (OUT/'numeric_tolerance_amendment.json').exists() else None
    if amendment:assert amendment['original_protocol_sha256']==sha(OUT/'protocol.json')
    for f,h in p['code'].items():assert sha(ROOT/f)==(amendment['code_overrides'].get(f,h) if amendment else h),f
    for f,h in p['input_files'].items():assert sha(f)==h,f
    assert sha(OUT/'schedule.json')==p['schedule_sha256']

def train(arm):
    p=read(OUT/'protocol.json');assert_inputs(p);dest=OUT/arm;dest.mkdir(exist_ok=True)
    if (dest/'training.json').exists():return
    torch.manual_seed(p['seed']);schedule=read(OUT/'schedule.json');byid={r['id']:r for r in read(PREV/'manifest.json')};weight=p['arms'][arm]
    model=load_head(HEAD,'cuda').train().requires_grad_(True);opt=torch.optim.Adam(model.parameters(),lr=p['lr']);start=time.monotonic();history=[];window=[]
    for step,pair in enumerate(schedule,1):
        opt.zero_grad(set_to_none=True)
        for key in pair:
            r=byid[key];assert r['split']=='train'
            with np.load(r['path']) as a:
                x,y=tensor(a['x']),tensor(a['y']);m,t=plane(a['full_mask']),tensor(a['full_telea']);v,d=plane(a['valid']),plane(a['damage'])
            inp=torch.cat([2*x-1,2*t-1,m,torch.zeros((1,7,512,512),device='cuda')],1);out=x+m*(model(inp)-x)
            dl=mse(out,y,m*v*d);nl=l1(out,y,m*v*(1-d));edge=gradient(y+v*(out-y),y,v);loss=weight['damage']*dl+weight['normal']*nl+p['edge_weight']*edge
            assert torch.isfinite(loss);(loss/2).backward();window.append([float(dl.detach()),float(nl.detach()),float(edge.detach())])
        torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if step%100==0:
            rec=dict(step=step,damage_normal_edge=np.mean(window,axis=0).tolist(),seconds=time.monotonic()-start);window=[];history.append(rec);write(dest/'progress.json',history);print(arm,rec,flush=True)
    state={k:v.detach().cpu() for k,v in model.state_dict().items()};torch.save(dict(model_config=MODEL_CONFIG,model_state=state,protocol_sha256=sha(OUT/'protocol.json'),arm=arm),dest/'head.pt')
    model.eval()
    with torch.no_grad():err=float((model(inp)-load_head(dest/'head.pt','cuda')(inp)).abs().max())
    assert err==0
    previous=None
    if arm=='balance':
        old=torch.load(PREV/'full/head.pt',map_location='cpu',weights_only=True)['model_state'];previous=max(float((state[k]-old[k]).abs().max()) for k in state);assert previous<=1e-6,previous
    write(dest/'training.json',dict(arm=arm,weights=weight,steps=1200,sampled_items=2400,sampled_sources=len({byid[k]['source'] for pair in schedule for k in pair}),history=history,seconds=time.monotonic()-start,reload_max_error=err,balance_reproduction_parameter_max_error=previous,checkpoint_sha256=sha(dest/'head.pt'),schedule_sha256=sha(OUT/'schedule.json'),default_changed=False))

def summarize(records):
    keys=['normal_mae','damage_mse','all_damage_mse'];groups={}
    for name,group in [('all',records)]+[(k,[r for r in records if r['kind']==k]) for k in ['normal','bright','dark','white_loss']]+[(name,[r for r in records if r['large']==v]) for name,v in [('large',True),('small',False)]]:
        groups[name]={a:{k:average([r for r in group if r['arm']==a],k) for k in keys} for a in ['A',*ARMS]}
    write(OUT/'summary.json',groups)
    base=groups['all']['A'];trade={}
    for arm in ARMS:
        row=groups['all'][arm];ratios={k:row[k]['mean']/base[k]['mean'] for k in keys}
        types={k:groups[k][arm]['damage_mse']['mean']/groups[k]['A']['damage_mse']['mean'] for k in ['bright','dark','white_loss']}
        pure=groups['normal'][arm]['normal_mae']['mean']/groups['normal']['A']['normal_mae']['mean']
        dominated=any(groups['all'][b]['normal_mae']['mean']<=row['normal_mae']['mean'] and groups['all'][b]['damage_mse']['mean']<=row['damage_mse']['mean'] and (groups['all'][b]['normal_mae']['mean']<row['normal_mae']['mean'] or groups['all'][b]['damage_mse']['mean']<row['damage_mse']['mean']) for b in ['A',*ARMS] if b!=arm)
        trade[arm]=dict(ratios_vs_A=ratios,damage_type_ratios_vs_A=types,pure_normal_ratio_vs_A=pure,dominated=dominated,within_provisional_cost_bounds=ratios['damage_mse']<=1.05 and max(types.values())<=1.10,normal_improved_source_count=sum(v<base['normal_mae']['per_source'][k] for k,v in row['normal_mae']['per_source'].items()),damage_worse_source_count=sum(v>base['damage_mse']['per_source'][k] for k,v in row['damage_mse']['per_source'].items()))
    candidates=[a for a,r in trade.items() if not r['dominated'] and r['within_provisional_cost_bounds'] and r['ratios_vs_A']['normal_mae']<=1]
    preferred=min(candidates,key=lambda a:trade[a]['ratios_vs_A']['normal_mae']) if candidates else None
    write(OUT/'numerical_tradeoff.json',dict(arms=trade,provisional_preferred=preferred,requires_visual_review=True,default_changed=False));print('TRADEOFF',trade,'PREFERRED',preferred,flush=True)

def evaluate():
    p=read(OUT/'protocol.json');assert_inputs(p);pipe=CurrentRestorationPipeline('cuda').load();models={'A':pipe.head,**{a:load_head(OUT/a/'head.pt','cuda').requires_grad_(False) for a in ARMS}};records=[]
    for r in read(PREV/'held_sources.json'):
        x,y=rgb(r['input']),rgb(r['target']);m=rgb(r['mask'])[:,:,0]>0;d=np.max(abs(x.astype(int)-y.astype(int)),axis=2)>2;preds=[]
        for arm,head in models.items():
            pipe.head=head;out,_=pipe.repair(x,m.astype(np.uint8)*255);assert np.array_equal(out[~m],x[~m]);preds.append(out)
            records.append(dict(id=r['id'],source=r['source'],kind=r['kind'],arm=arm,normal_mae=metric(out,y,m*~d),damage_mse=metric(out,y,m*d,2),all_damage_mse=metric(out,y,d,2),large=max(r['shape'])>1024))
        dest=OUT/'held';dest.mkdir(exist_ok=True);panel([y,x,*preds],['参照','合成破损','现有A',*[ARMS[a]['label'] for a in ARMS]],dest/(r['id']+'.jpg'),width=330)
    write(OUT/'paired_records.json',records);summarize(records)
    # Numerical reproduction: tolerate tiny FP accumulation differences, not quality drift.
    prev={r['id']:r for r in read(PREV/'paired_records.json') if r['arm']=='full'}
    for r in records:
        if r['arm']=='balance':
            for k in ['normal_mae','damage_mse','all_damage_mse']:
                before=prev[r['id']][k]
                assert (r[k] is None and before is None) or (r[k] is not None and before is not None and abs(r[k]-before)<= (1e-3 if k=='normal_mae' else .02)),(r['id'],k)
    historical=[];boxes=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/detail_boxes.json')
    for i,r in enumerate(read(HISTORY/'historical_records.json')):
        x=rgb(r['source']);assert sha(r['source'])==r['source_sha256'];mp=HISTORY/'historical'/r['id']/'mask.png';assert sha(mp)==r['mask_sha256'];mask=rgb(mp)[:,:,0]
        assert sha(r['outputs']['A']['path'])==r['outputs']['A']['sha256'];preds=[rgb(r['outputs']['A']['path'])];dest=OUT/'historical'/r['id'];dest.mkdir(exist_ok=True,parents=True);outputs={}
        for arm in ARMS:
            pipe.head=models[arm];out,_=pipe.repair(x,mask);assert np.array_equal(out[mask==0],x[mask==0]);path=dest/(arm+'.png');Image.fromarray(out).save(path);preds.append(out)
            if arm=='balance':
                previous=rgb(PREV/'historical'/r['id']/'full.png');diff=abs(out.astype(int)-previous.astype(int));assert diff.max()<=1 and np.any(diff,2).mean()<=.001
            outputs[arm]=dict(path=str(path),sha256=sha(path))
        labels=['原图','现有A',*[ARMS[a]['label'] for a in ARMS]]
        panel([x,*preds],labels,dest/'comparison.jpg',width=400)
        if r['id'] in boxes:
            h,w=x.shape[:2];a,b,c,d=np.rint(np.array(boxes[r['id']])*[w,h,w,h]).astype(int);panel([z[b:d,a:c] for z in [x,*preds]],labels,dest/'detail.jpg',width=380)
        historical.append(dict(id=r['id'],source=r['source'],source_sha256=sha(r['source']),mask_sha256=sha(mp),outputs=outputs,outside_mask_changed=0));print('HISTORICAL',i+1,60,r['id'],flush=True)
    write(OUT/'historical_records.json',historical)

if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cmd=sys.argv[1]
    if cmd=='init':init()
    elif cmd=='train':
        for arm in ['balance','protect','repair']:train(arm)
    elif cmd in ARMS:train(cmd)
    elif cmd=='evaluate':evaluate()
