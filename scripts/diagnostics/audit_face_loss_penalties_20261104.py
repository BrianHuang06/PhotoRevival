"""Post-hoc audit of coverage and actual loss terms, without retraining or tuning."""
from pathlib import Path
import sys,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,numpy as np,cv2
from photo_revival.face_loss_research import *
from photo_revival.telea_residual_pilot import load_head
def main():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    p=read(OUT/'protocol.json');rows={r['id']:r for r in read(OUT/'manifest.json')};counts=collections.Counter(read(OUT/'face/schedule.json'))
    teacher=recognition();heads={a:load_head(OUT/a/'head.pt','cuda') for a in ['control','face']};features={};records=[];grads=[]
    names=['damage','normal','edge','identity','local_normal','local_damage'];weights=[1,1,.1,.05,.5,.2]
    for i,(key,count) in enumerate(counts.items()):
        r=rows[key];a,x,y,t,m,v,d,inp=load_pair(r);local=plane(a['local']);pn=v*m*(1-d);pd=v*m*d
        coverage=dict(face=r['face'],normal_pixels=int(pn.sum()),damage_pixels=int(pd.sum()),local_normal_pixels=int((pn*local).sum()),local_damage_pixels=int((pd*local).sum()),local_pixels=int(local.sum()))
        grid=torch.from_numpy(a['grid'])[None].cuda() if r['face'] else None
        if r['face'] and r['source'] not in features:
            with torch.no_grad():features[r['source']]=teacher(2*align(y,grid)-1)
        for arm,model in heads.items():
            with torch.no_grad():
                pred=x+m*(model(inp)-x)
                values=[mse(pred,y,pd),l1(pred,y,pn),gradient(y+v*(pred-y),y,v)]
                if r['face']:
                    feat=teacher(2*align(y+v*(pred-y),grid)-1)
                    values += [(1-(feat*features[r['source']]).sum(1)).mean(),l1(pred,y,pn*local),l1(pred,y,pd*local)]
                else:values += [torch.zeros((),device='cuda')]*3
                terms={k:float(z) for k,z in zip(names,values)}
                records.append(dict(id=key,arm=arm,count=count,source=r['source'],kind=r['kind'],**coverage,terms=terms,weighted_total=sum(terms[k]*w for k,w in zip(names,weights))))
        if r['face'] and coverage['local_normal_pixels']>0 and coverage['local_damage_pixels']>0 and len(grads)<16:
            model=heads['face'];model.requires_grad_(True);params=list(model.parameters())
            pred=x+m*(model(inp)-x);feat=teacher(2*align(y+v*(pred-y),grid)-1)
            losses=[mse(pred,y,pd),l1(pred,y,pn),gradient(y+v*(pred-y),y,v),(1-(feat*features[r['source']]).sum(1)).mean(),l1(pred,y,pn*local),l1(pred,y,pd*local)]
            vectors=[]
            for loss,w in zip(losses,weights):
                g=torch.autograd.grad(loss*w,params,retain_graph=True);vectors.append(torch.cat([q.reshape(-1) for q in g]))
            def cosine(u,z):return float(torch.nn.functional.cosine_similarity(u[None],z[None])[0])
            grads.append(dict(id=key,**coverage,weighted_gradient_norm={k:float(g.norm()) for k,g in zip(names,vectors)},
                identity_vs_normal_cosine=cosine(vectors[3],vectors[1]),local_damage_vs_normal_cosine=cosine(vectors[5],vectors[1]),
                extra_vs_normal_cosine=cosine(sum(vectors[3:]),vectors[1])))
        if i%40==0:print('AUDIT',i,len(counts),flush=True)
    coverage={}
    base=[r for r in records if r['arm']=='face'];total=sum(r['count'] for r in base)
    for scope in ['all','face','face_normal_controls','face_damaged']:
        sub=[r for r in base if scope=='all' or (r['face'] and (scope=='face' or (scope=='face_normal_controls' and r['kind']=='normal') or (scope=='face_damaged' and r['kind']!='normal')))]
        coverage[scope]=dict(steps=sum(r['count'] for r in sub),**{key:sum(r['count'] for r in sub if r[key]>0) for key in ['normal_pixels','damage_pixels','local_normal_pixels','local_damage_pixels']},
            local_normal_pixel_quantiles=np.quantile([r['local_normal_pixels'] for r in sub],[0,.25,.5,.75,1]).tolist())
    aggregate={}
    for scope in ['all','face','face_normal_controls','face_damaged']:
        aggregate[scope]={}
        for arm in heads:
            sub=[r for r in records if r['arm']==arm and (scope=='all' or (r['face'] and (scope=='face' or (scope=='face_normal_controls' and r['kind']=='normal') or (scope=='face_damaged' and r['kind']!='normal'))))];n=sum(r['count'] for r in sub)
            aggregate[scope][arm]={k:sum(r['terms'][k]*r['count'] for r in sub)/n for k in names}
            aggregate[scope][arm]['same_full_objective']=sum(r['weighted_total']*r['count'] for r in sub)/n
    result=dict(note='Endpoint post-hoc evaluation on the actual sampled training examples, weighted by sample frequency. Not a saved training trajectory; no retraining. Raw differentiable training geometry, unlike final tiled uint8 evaluation.',
        coverage=coverage,training_endpoint_losses=aggregate,weighted_gradient_samples=grads,
        logging_issue='Original training progress recorded step 1 and every40 steps; every40th sample is replay, so all periodic logged face terms are zero by schedule. Cannot infer missing face supervision from those progress snapshots.')
    write(OUT/'penalty_audit.json',result);write(OUT/'penalty_audit_records.json',records)
    print('COVERAGE',coverage,flush=True);print('LOSSES',aggregate,flush=True)
    print('GRADIENT SUMMARY',dict(samples=len(grads),identity_opposes_normal=sum(r['identity_vs_normal_cosine']<0 for r in grads),local_damage_opposes_normal=sum(r['local_damage_vs_normal_cosine']<0 for r in grads),extra_opposes_normal=sum(r['extra_vs_normal_cosine']<0 for r in grads)),flush=True)
if __name__=='__main__':main()
