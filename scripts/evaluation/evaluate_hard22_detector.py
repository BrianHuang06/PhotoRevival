"""Whole-source detection, ten-source normal-budget calibration and matched auditing."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_hard22_fusion as train
from scripts.evaluation import evaluate_real_red_fusion_20261118 as det
t=train.t;torch,np=t.torch,t.np
from PIL import Image
OUT=train.OUT;DATA=train.DATA
read,write,sha,arr=t.read,t.write,t.sha,t.arr

def hard_rows():
    rows=read(DATA/'dataset.json')['items']
    return [dict(r,label=str(DATA/r['paths']['labels']),label_sha256=r['hashes']['labels']) for r in rows]+read(OUT/'heldout_review/validation.json')

def inventory(p,hard):
    cases=det.prior.cases(p)
    reals=read(t.OUT.parent/'annotated_real_repairs_20261118/protocol.json')['cases']
    cases=[c for c in cases if c['group']!='real']+[dict(id=r['detection_id'],input=r['input'],source=r['id'],group='real',role=r['role']) for r in reals]
    extras={r['id']:r for r in hard if r['id'].startswith('AF')}
    return cases+[dict(id=k,source=k,input=r['source'],group='artefact',role=r['role']) for k,r in extras.items()]

def load_model(path,h):
    assert sha(path)==h
    m=t.old.Fusion().cuda().eval().requires_grad_(False)
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
    return m

def count(m,v,n,thin):
    return dict(positive=int(v.sum()),hit=int((m&v).sum()),normal=int(n.sum()),fp=int((m&n).sum()),thin=int(thin.sum()),thin_hit=int((m&thin).sum()))

def main():
    p=read(t.OUT/'protocol_v2.json');train_done=read(OUT/'training_complete.json')
    hard=hard_rows();seq=inventory(p,hard)
    existing=read(OUT/'protocol.json')['previous_endpoint']
    t.old.base.setup();seg,e=t.old.load_teachers(p)
    from transformers import AutoImageProcessor
    processor=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    old=load_model(existing['path'],existing['sha256']);new=load_model(train_done['endpoint'],train_done['sha256'])
    models=dict(fusion=old,control=old,candidate=new)
    prev_cal=read(t.OUT/'calibration.json');ot=prev_cal['thresholds']['candidate']
    cal=[c for c in seq if c['group']=='materials' and c['source'] in p['calibration_sources']]
    cal_ids={c['id'] for c in cal}
    assert len({c['source'] for c in cal})==10
    rows=[];rr=[];thin_ref={r['id']:r['thin'] for r in read(t.EXPAND/'morphology_inventory.json')}
    def forward(c):
        sc=det.scores(arr(c['input']),seg,e,models,processor)
        assert all(np.isfinite(sc[k]).all() for k in ('fusion','candidate'))
        om=sc['fusion']>=ot;d=OUT/'detection'/c['id'];d.mkdir(parents=True,exist_ok=True)
        previous=t.OUT/'detection'/c['id']
        if previous.is_dir():
            rec=read(previous/'record.json')
            assert rec['input_sha256']==sha(c['input']) and rec['candidate_mask_sha256']==sha(previous/'candidate_mask.png')
            assert np.array_equal(om,det.mask(previous/'candidate_mask.png')),c['id']
        elif c['role']=='train':
            md=ROOT/'artifacts/dataset_audits/wide_damage_hard_cases_20261118/masks'/c['id']
            assert read(md/'record.json')['source_sha256']==sha(c['input']) and np.array_equal(om,det.mask(md/'new_auto_mask.png'))
        Image.fromarray(om.astype('uint8')*255).save(d/'previous.png')
        return sc['candidate']
    values=[]
    for c in cal:
        s=forward(c);d=OUT/'detection'/c['id'];np.save(d/'cal.npy',s)
        values.append(s[~det.mask(c['alpha_support'])&det.mask(c['trusted_reference'])])
    vals=np.concatenate(values);budget=prev_cal['normal_budget'];nt=float(np.quantile(vals,1-budget,method='higher'))
    if np.mean(vals>=nt)>budget:nt=float(np.nextafter(np.float32(nt),np.float32(np.inf)))
    assert np.mean(vals>=nt)<=budget+1e-12
    write(OUT/'calibration.json',dict(previous=ot,new=nt,normal_budget=budget,achieved=float(np.mean(vals>=nt)),sources=p['calibration_sources']))
    del values,vals
    for j,c in enumerate(seq):
        d=OUT/'detection'/c['id']
        s=np.load(d/'cal.npy') if c['id'] in cal_ids else forward(c)
        om=det.mask(d/'previous.png');nm=s>=nt;fixed=s>=ot
        Image.fromarray(nm.astype('uint8')*255).save(d/'new.png')
        write(d/'record.json',dict(input_sha256=sha(c['input']),previous_sha256=sha(d/'previous.png'),new_sha256=sha(d/'new.png'),endpoint=train_done['sha256']))
        g=c['group'];ms=dict(previous=om,new=nm,fixed=fixed)
        result=dict(id=c['id'],group=g,source=c['source'],tone=c.get('tone'),assessment=c['source'] in p['assessment_sources'])
        if g in ('materials','line','expanded','identity'):
            if g=='materials':
                v=det.mask(c['mask']);n=~det.mask(c['alpha_support'])&det.mask(c['trusted_reference']);thin=det.mask(thin_ref[c['id']])&v
            elif g=='line':
                v=det.mask(c['mask']);n=det.mask(c['normal']);thin=v
            else:
                v=det.mask(c['visible']);n=~det.mask(c['support'])&det.mask(c['trusted_reference']);thin=v
            result.update({k:count(m,v,n,thin) for k,m in ms.items()})
        else:
            for r in [r for r in hard if r['id']==c['source']]:
                assert sha(r['label'])==r['label_sha256']
                lab=arr(r['label'],'L');x,y,X,Y=r['bbox_xyxy'];n=r['kind']=='normal_texture';valid=lab==int(not n)
                assert int(valid.sum())==r['labeled_pixels']
                hits={k:int((m[y:Y,x:X]&valid).sum()) for k,m in ms.items()}
                errs={k:z if n else r['labeled_pixels']-z for k,z in hits.items()}
                if 'new_error' in r:assert errs['previous']==r['new_error']
                rr.append(dict(key=r['key'],id=r['id'],case=c['id'],role=r['role'],kind=r['kind'],n=r['labeled_pixels'],**errs))
        rows.append(result)
        if (j+1)%10==0:write(OUT/'detection_progress.json',dict(cases=j+1,total=len(seq)))
    assert len(rr)==len(hard)
    write(OUT/'cases.json',seq);write(OUT/'detection.json',rows);write(OUT/'hard.json',rr)
if __name__=='__main__':main()
