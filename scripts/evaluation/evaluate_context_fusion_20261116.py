"""Pinned historical teachers, exact prior-fusion reproduction and384-case evaluation."""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_context_fusion_20261116 as t
from scripts.evaluation.try_eomt_all250_20261115 import count,total
from PIL import Image
torch,np=t.torch,t.np
read,write,sha,arr=t.read,t.write,t.sha,t.old.arr
OUT=t.OUT

def mask(p):return arr(p,'L')>0
def positions(n):return [0] if n<=512 else sorted({*range(0,n-512+1,384),n-512})

def cases(p):
    a=read(p['eval_parent_protocol'])['cases'];b=read(p['expansion_protocol'])['cases']
    return [dict(c,scope='original') for c in a]+[dict(c,scope='expanded',group='identity' if c['tone']=='identity' else 'expanded') for c in b]

def scores(a,seg,e,baseline,candidate,processor):
    h,w=a.shape[:2];a=np.pad(a,((0,max(0,512-h)),(0,max(0,512-w)),(0,0)),mode='reflect' if min(h,w)>1 else 'edge');hh,ww=a.shape[:2]
    coords=[(x,y) for y in positions(hh) for x in positions(ww)]
    win=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype('float32')
    acc=np.zeros((3,hh,ww),np.float32);semacc=np.zeros((17,hh,ww),np.float32);weights=np.zeros((hh,ww),np.float32)
    with torch.inference_mode():
        for x,y in coords:
            tile=a[y:y+512,x:x+512];rgb=t.old.tensor(tile)
            torch.backends.cudnn.allow_tf32=True;s=seg(rgb);torch.backends.cudnn.allow_tf32=False
            inp=processor(images=Image.fromarray(tile),return_tensors='pt').to('cuda')
            sem=t.old.base.author.semantic_scores(e(**inp));q=(sem[:,t.old.base.TARGET].sum(1,keepdim=True)/sem.sum(1,keepdim=True).clamp_min(1e-8)).clamp(1e-6,1-1e-6)
            z=torch.cat([s,torch.logit(q)],1)
            r=torch.cat([candidate(rgb,z).sigmoid(),baseline(rgb,z).sigmoid(),s.sigmoid()],1)[0].cpu().numpy();sem=sem[0].cpu().numpy()
            if len(coords)==1:acc[:]=r;semacc[:]=sem;weights[:]=1
            else:acc[:,y:y+512,x:x+512]+=r*win;semacc[:,y:y+512,x:x+512]+=sem*win;weights[y:y+512,x:x+512]+=win
    assert weights.min()>0
    acc=(acc/weights)[:,:h,:w];semacc=(semacc/weights)[:,:h,:w]
    return dict(candidate=acc[0],fusion=acc[1],current=acc[2],eomt=semacc[t.old.base.TARGET].sum(0)/semacc.sum(0).clip(1e-8))

def baseline_masks(c,thresholds):
    if c['scope']=='expanded':
        d=t.EXPAND/'new'/c['id'];rec=read(d/'detection.json')
        assert rec['input_sha256']==sha(c['input'])
        result={a:mask(d/(a+'_mask.png')) for a in ('fusion','current','eomt')}
        for a in result:assert sha(d/(a+'_mask.png'))==rec['masks'][a]
        return result
    d=t.BASELINE/'evaluation_v4'/c['id'];rec=read(d/'record.json')
    assert rec['input_sha256']==sha(c['input']) and sha(d/'score.npz')==rec['score_sha256']
    ed=t.old.EOMT/'evaluation'/c['id'];er=read(ed/'record.json');assert er['input_sha256']==sha(c['input']) and sha(ed/'score.npz')==er['score_sha256']
    with np.load(ed/'score.npz') as pack:em=pack['score']>=thresholds['eomt']
    assert np.array_equal(em,mask(ed/'calibrated.png'))
    assert sha(d/'fusion.png')==rec['fusion_mask_sha256'] and sha(d/'current.png')==rec['current_mask_sha256']
    return dict(fusion=mask(d/'fusion.png'),current=mask(d/'current.png'),eomt=em)

def main():
    p=t.verify();assert sha(__file__)==p['eval_script_sha256'];t.old.base.setup()
    seq=cases(p);assert len(seq)==384
    thresholds={a:read(path)['threshold'] for a,path in [('fusion',t.BASELINE/'calibration.json'),('current',t.old.CONFIG),('eomt',t.old.EOMT/'calibration.json')]}
    seg,e=t.old.load_teachers(p)
    from transformers import AutoImageProcessor
    processor=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    models=[]
    for cls,root in [(t.OriginalFusion,t.BASELINE),(t.ContextFusion,OUT)]:
        record=read(root/'training_complete.json');assert sha(record['endpoint'])==record['endpoint_sha256'] and record['updates']==2500
        state=torch.load(record['endpoint'],map_location='cpu',weights_only=True);assert state['protocol_sha256']==sha(root/'protocol_v2.json')
        model=cls().cuda().eval().requires_grad_(False);model.load_state_dict(state['state_dict']);models.append(model)
    baseline,candidate=models;before=[t.old.state_digest(m) for m in (seg,e,baseline,candidate)];start=time.monotonic()
    for i,c in enumerate(seq):
        d=OUT/'detection'/c['id'];d.mkdir(parents=True,exist_ok=True)
        if (d/'record.json').exists():
            rec=read(d/'record.json');assert rec['protocol_sha256']==sha(OUT/'protocol_v2.json') and rec['scores_sha256']==sha(d/'scores.npz');continue
        sc=scores(arr(c['input']),seg,e,baseline,candidate,processor)
        for a,bm in baseline_masks(c,thresholds).items():assert np.array_equal(sc[a]>=thresholds[a],bm),(c['id'],a)
        assert all(np.isfinite(v).all() for v in sc.values());np.savez_compressed(d/'scores.npz',**sc)
        write(d/'record.json',dict(protocol_sha256=sha(OUT/'protocol_v2.json'),input_sha256=sha(c['input']),scores_sha256=sha(d/'scores.npz'),baselines_exact=True))
        if (i+1)%8==0:
            r=dict(stage='detection',completed=i+1,total=384,seconds=time.monotonic()-start);write(OUT/'detection_progress.json',r);print(t.old.base.json.dumps(r),flush=True)
    assert before==[t.old.state_digest(m) for m in (seg,e,baseline,candidate)]
    write(OUT/'frozen_inference_verification.json',dict(passed=True,all_four_full_states_unchanged=True,hashes=before))
    finish(p,seq,thresholds)

def finish(p,seq,thresholds):
    values=[];fp=normal=0
    for c in seq:
        if c['group']!='materials' or c['source'] not in p['calibration_sources']:continue
        n=~mask(c['alpha_support'])&mask(c['trusted_reference'])
        with np.load(OUT/'detection'/c['id']/'scores.npz') as z:
            values.append(z['candidate'][n]);fp+=int(((z['current']>=thresholds['current'])&n).sum());normal+=int(n.sum())
    v=np.concatenate(values);budget=fp/normal;th=float(np.quantile(v,1-budget,method='higher'))
    if (v>=th).mean()>budget:th=float(np.nextafter(np.float32(th),np.float32(np.inf)))
    assert (v>=th).mean()<=budget+1e-12;thresholds['candidate']=th
    write(OUT/'calibration.json',dict(threshold=th,normal_budget=budget,achieved=float((v>=th).mean()),sources=p['calibration_sources'],thresholds=thresholds))
    rows=[]
    for c in seq:
        d=OUT/'detection'/c['id'];rec=read(d/'record.json');assert sha(c['input'])==rec['input_sha256'] and sha(d/'scores.npz')==rec['scores_sha256']
        with np.load(d/'scores.npz') as z:ms={a:z[a]>=thres for a,thres in thresholds.items()}
        Image.fromarray(ms['candidate'].astype('uint8')*255).save(d/'candidate_mask.png');rec['candidate_mask_sha256']=sha(d/'candidate_mask.png');write(d/'record.json',rec)
        row=dict(id=c['id'],source=c['source'],scope=c['scope'],group=c['group'],tone=c.get('tone'),strength=c.get('strength'),split='calibration' if c['source'] in p['calibration_sources'] else 'assessment')
        if c['group']!='real':
            if c['scope']=='expanded':v=mask(c['visible']);n=~mask(c['support'])&mask(c['trusted_reference'])
            else:v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference'])
            row.update({a:count(m,v,n) for a,m in ms.items()})
        else:row['selected_fractions']={a:float(m.mean()) for a,m in ms.items()}
        rows.append(row)
    groups={}
    for name,rr in [('original250',[r for r in rows if r['group']=='materials']),('assessment',[r for r in rows if r['group']=='materials' and r['split']=='assessment']),('expanded96',[r for r in rows if r['group']=='expanded']),('identity24',[r for r in rows if r['group']=='identity']),('legacy6',[r for r in rows if r['group']=='line'])]:
        groups[name]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),**{a:total([r[a] for r in rr]) for a in thresholds})
        if name in ('original250','assessment','expanded96'):
            for tone in ('light','dark'):
                sub=[r for r in rr if r['tone']==tone];groups[name+'_'+tone]=dict(cases=len(sub),**{a:total([r[a] for r in sub]) for a in thresholds})
    write(OUT/'detection_records.json',rows);write(OUT/'detection_summary.json',groups)
    write(OUT/'detection_complete.json',dict(passed=True,cases=384,all_baseline_masks_exact=True,threshold=th,production_changed=False))
    print('CONTEXT_DETECTION_COMPLETE',flush=True)

if __name__=='__main__':main()
