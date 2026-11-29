"""Full matched evaluation, with real labels used only for positive coverage."""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_real_red_fusion_20261118 as t
from scripts.evaluation import evaluate_context_fusion_20261116 as prior
from scripts.evaluation.try_eomt_all250_20261115 import count,total
from PIL import Image
torch,np=t.torch,t.np
read,write,sha,arr=t.read,t.write,t.sha,t.arr
OUT=t.OUT;ARMS=('fusion','control','candidate')
def mask(path):return arr(path,'L')>0

def scores(a,seg,e,models,processor):
    h,w=a.shape[:2];a=np.pad(a,((0,max(0,512-h)),(0,max(0,512-w)),(0,0)),mode='reflect');hh,ww=a.shape[:2]
    coords=[(x,y) for y in t.positions(hh) for x in t.positions(ww)]
    win=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype('float32')
    acc=np.zeros((4,hh,ww),np.float32);weights=np.zeros((hh,ww),np.float32)
    with torch.inference_mode():
        for x,y in coords:
            tile=a[y:y+512,x:x+512];rgb=t.old.tensor(tile)
            torch.backends.cudnn.allow_tf32=True;s=seg(rgb);torch.backends.cudnn.allow_tf32=False
            inp=processor(images=Image.fromarray(tile),return_tensors='pt').to('cuda')
            sem=t.old.base.author.semantic_scores(e(**inp));q=(sem[:,t.old.base.TARGET].sum(1,keepdim=True)/sem.sum(1,keepdim=True).clamp_min(1e-8)).clamp(1e-6,1-1e-6)
            z=torch.cat([s,torch.logit(q)],1)
            r=torch.cat([models[arm](rgb,z).sigmoid() for arm in ARMS]+[s.sigmoid()],1)[0].cpu().numpy()
            if len(coords)==1:acc[:]=r;weights[:]=1
            else:acc[:,y:y+512,x:x+512]+=r*win;weights[y:y+512,x:x+512]+=win
    assert weights.min()>0
    acc=(acc/weights)[:,:h,:w]
    return dict(zip((*ARMS,'current'),acc))

def main():
    p=t.verify();t.old.base.setup();seq=prior.cases(p)
    manifest=read(t.DATA)['items'];seq+=[dict(id='annotated_'+r['id'],input=r['source_path'],source=r['source_id'],group='annotated',scope='real_labels') for r in manifest if not r['id'].startswith(('D','N','P'))]
    assert len(seq)==414
    done=read(OUT/'training_complete.json');assert done['passed']
    seg,e=t.old.load_teachers(p)
    from transformers import AutoImageProcessor
    processor=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    models={}
    for arm in ARMS:
        path=p['initialization'] if arm=='fusion' else done['endpoints'][arm]['path']
        assert sha(path)==(p['initialization_sha256'] if arm=='fusion' else done['endpoints'][arm]['sha256'])
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['protocol_sha256']==(p['baseline_protocol_sha256'] if arm=='fusion' else sha(OUT/'protocol_v2.json'))
        m=t.old.Fusion().cuda().eval().requires_grad_(False);m.load_state_dict(state['state_dict']);models[arm]=m
    before=[t.old.state_digest(m) for m in (seg,e,*models.values())]
    thresholds=dict(fusion=read(t.old.OUT/'calibration.json')['threshold'],current=read(t.old.CONFIG)['threshold'],eomt=read(t.old.EOMT/'calibration.json')['threshold'])
    start=time.monotonic()
    for i,c in enumerate(seq):
        d=OUT/'detection'/c['id'];d.mkdir(parents=True,exist_ok=True)
        if (d/'record.json').exists():
            r=read(d/'record.json');assert r['protocol_sha256']==sha(OUT/'protocol_v2.json') and r['scores_sha256']==sha(d/'scores.npz') and r['input_sha256']==sha(c['input']);continue
        sc=scores(arr(c['input']),seg,e,models,processor)
        if c['group']!='annotated':
            bm=prior.baseline_masks(c,thresholds)
            for arm in ('fusion','current'):assert np.array_equal(sc[arm]>=thresholds[arm],bm[arm]),(c['id'],arm)
        assert all(np.isfinite(v).all() for v in sc.values());np.savez_compressed(d/'scores.npz',**sc)
        write(d/'record.json',dict(protocol_sha256=sha(OUT/'protocol_v2.json'),input_sha256=sha(c['input']),scores_sha256=sha(d/'scores.npz'),baseline_exact=c['group']!='annotated'))
        if (i+1)%8==0:
            progress=dict(completed=i+1,total=len(seq),seconds=time.monotonic()-start);write(OUT/'detection_progress.json',progress);print(t.old.base.json.dumps(progress),flush=True)
    assert before==[t.old.state_digest(m) for m in (seg,e,*models.values())]
    write(OUT/'frozen_inference_verification.json',dict(passed=True,all_five_states_unchanged=True,hashes=before))
    finish(p,seq,manifest,thresholds)

def finish(p,seq,manifest,thresholds):
    values={a:[] for a in ('control','candidate')};fp=normal=0
    for c in seq:
        if c['group']!='materials' or c['source'] not in p['calibration_sources']:continue
        n=~mask(c['alpha_support'])&mask(c['trusted_reference'])
        with np.load(OUT/'detection'/c['id']/'scores.npz') as z:
            for a in values:values[a].append(z[a][n])
            fp+=int(((z['current']>=thresholds['current'])&n).sum());normal+=int(n.sum())
    budget=fp/normal;achieved={}
    for a,vv in values.items():
        v=np.concatenate(vv);th=float(np.quantile(v,1-budget,method='higher'))
        if (v>=th).mean()>budget:th=float(np.nextafter(np.float32(th),np.float32(np.inf)))
        assert (v>=th).mean()<=budget+1e-12;thresholds[a]=th;achieved[a]=float((v>=th).mean())
    write(OUT/'calibration.json',dict(thresholds=thresholds,normal_budget=budget,achieved=achieved,sources=p['calibration_sources']))
    rows=[];inventory={r['id']:r for r in read(t.EXPAND/'morphology_inventory.json')}
    for c in seq:
        d=OUT/'detection'/c['id'];rec=read(d/'record.json');assert sha(c['input'])==rec['input_sha256'] and sha(d/'scores.npz')==rec['scores_sha256']
        with np.load(d/'scores.npz') as z:ms={a:z[a]>=thresholds[a] for a in ARMS}
        for a,m in ms.items():Image.fromarray(m.astype('uint8')*255).save(d/(a+'_mask.png'));rec[a+'_mask_sha256']=sha(d/(a+'_mask.png'))
        write(d/'record.json',rec)
        row=dict(id=c['id'],source=c['source'],scope=c['scope'],group=c['group'],tone=c.get('tone'),split='calibration' if c['source'] in p['calibration_sources'] else 'assessment')
        if c['group'] not in ('real','annotated'):
            if c['scope']=='expanded':v=mask(c['visible']);n=~mask(c['support'])&mask(c['trusted_reference']);thin=v
            else:
                v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference'])
                thin=v if c['group']=='line' else mask(inventory[c['id']]['thin'])
            row.update({a:count(m,v,n) for a,m in ms.items()});row['thin']={a:count(m,thin,n) for a,m in ms.items()}
        else:row['selected_fractions']={a:float(m.mean()) for a,m in ms.items()}
        rows.append(row)
    groups={}
    definitions={'original250':[r for r in rows if r['group']=='materials'],'assessment':[r for r in rows if r['group']=='materials' and r['split']=='assessment'],'expanded96':[r for r in rows if r['group']=='expanded'],'identity24':[r for r in rows if r['group']=='identity'],'legacy6':[r for r in rows if r['group']=='line']}
    for name in ('original250','assessment','expanded96'):
        for tone in ('light','dark'):definitions[name+'_'+tone]=[r for r in definitions[name] if r['tone']==tone]
    for name,rr in definitions.items():
        groups[name]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),**{a:total([r[a] for r in rr]) for a in ARMS},thin={a:total([r['thin'][a] for r in rr]) for a in ARMS})
    real=[]
    for r in manifest:
        cid=('real_' if r['id'].startswith(('D','N','P')) else 'annotated_')+r['id'];d=OUT/'detection'/cid
        lab=arr(r['paths']['labels'],'L');positive=lab==1;n=int(positive.sum());rec=dict(id=r['id'],source=r['source_id'],role=r['role'],positive_pixels=n)
        for a in ARMS:
            m=mask(d/(a+'_mask.png'));rec[a]=dict(tp=int((m&positive).sum()),labeled_positive_recall=float(m[positive].mean()) if n else None,selected_fraction=float(m.mean()))
        real.append(rec)
    real_groups={}
    for role in sorted({r['role'] for r in real}):
        rr=[r for r in real if r['role']==role and r['positive_pixels']];n=sum(r['positive_pixels'] for r in rr)
        real_groups[role]=dict(positive_sources=len(rr),pixels=n,**{a:dict(micro_recall=sum(r[a]['tp'] for r in rr)/n,source_mean_recall=float(np.mean([r[a]['labeled_positive_recall'] for r in rr]))) for a in ARMS})
    write(OUT/'detection_records.json',rows);write(OUT/'detection_summary.json',groups)
    write(OUT/'real_positive_coverage.json',dict(groups=real_groups,rows=real,not_precision=True,unmarked_not_negative=True,independent_human_gt=False))
    write(OUT/'detection_complete.json',dict(passed=True,cases=414,baseline_exact_cases=384,real_sources=38,production_changed=False))
    print('DETECTION_COMPLETE',flush=True)

if __name__=='__main__':main()
