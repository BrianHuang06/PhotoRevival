"""Verify the intervention, split integrity and paired source uncertainty."""
from pathlib import Path
import sys,collections,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,numpy as np,cv2
from photo_revival.face_loss_research import *
from photo_revival.telea_residual_pilot import load_head
from scripts.training.train_artefact_real import fingerprints
def main():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    p=read(OUT/'protocol.json');rows=read(OUT/'manifest.json');review=read(OUT/'face_review.json')
    faces={r['key']:r for r in review['accepted']};old={r['id']:r for r in read(ROOT/'artifacts/evaluations/lama_preserve_20261104/protocol.json')['normal_sources']}
    sources={r['source']:dict(split=r['split'],path=(faces.get(r['source']) or old[r['source']])['path']) for r in rows}
    fp={k:fingerprints({'image':v['path']}) for k,v in sources.items()};conflicts=[]
    keys=list(sources)
    for i,k in enumerate(keys):
        for q in keys[i+1:]:
            if sources[k]['split']!=sources[q]['split']:
                dist=min((a^b).bit_count() for a in fp[k] for b in fp[q])
                if dist<=10:conflicts.append([k,q,dist])
    assert not conflicts,conflicts
    held=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/records.json');historical_conflicts=[]
    for h in held:
        hf=fingerprints({'image':h['source']})
        for k,f in fp.items():
            dist=min((a^b).bit_count() for a in f for b in hf)
            if dist<=10:historical_conflicts.append([k,h['id'],dist])
    assert not historical_conflicts,historical_conflicts
    assert read(OUT/'face/schedule.json')==read(OUT/'control/schedule.json')
    assert sha(p['A'])==p['A_sha256'] and sha(p['detector'])==p['detector_sha256']
    r=next(r for r in rows if r['face'] and r['kind']=='bright_wide' and r['selected_damage']>0)
    a,x,y,t,m,v,d,inp=load_pair(r);grid=torch.from_numpy(a['grid'])[None].cuda()
    _,mat=face_grid(faces[r['source']]['landmarks']);cv=cv2.warpAffine(a['y'],mat,(112,112),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    warped=align(y,grid)[0].permute(1,2,0).detach().cpu().numpy()*255
    align_mae=float(np.abs(warped-cv).mean());assert align_mae<1
    teacher=recognition();model=load_head(OUT/'face/head.pt','cuda').requires_grad_(True)
    pred=x+m*(model(inp)-x)
    with torch.no_grad():target=teacher(2*align(y,grid)-1)
    identity=(1-(teacher(2*align(y+v*(pred-y),grid)-1)*target).sum()).clamp_min(0)
    local=plane(a['local']);local_loss=l1(pred,y,m*v*(1-d)*local)+l1(pred,y,m*v*d*local)
    idg=torch.autograd.grad(identity,model.output.weight,retain_graph=True)[0];lg=torch.autograd.grad(local_loss,model.output.weight)[0]
    assert idg.abs().sum()>0 and lg.abs().sum()>0 and all(w.grad is None for w in teacher.parameters())
    records=read(OUT/'paired_records.json');uncertainty={};rng=np.random.default_rng(20261104)
    for split in ['development','confirmation']:
        uncertainty[split]={}
        for metric in ['normal_mae','local_normal_mae','damage_mse','identity_cosine_distance']:
            source_values={}
            for arm in ['control','face']:
                buckets=collections.defaultdict(list)
                for row in records:
                    if row['face'] and row['split']==split and row['arm']==arm and row.get(metric) is not None:buckets[row['source']].append(row[metric])
                source_values[arm]={k:np.mean(v) for k,v in buckets.items()}
            k=sorted(set(source_values['control'])&set(source_values['face']));c=np.array([source_values['control'][x] for x in k]);f=np.array([source_values['face'][x] for x in k])
            idx=rng.integers(0,len(k),(10000,len(k)));ratios=f[idx].mean(1)/c[idx].mean(1)-1
            uncertainty[split][metric]=dict(source_count=len(k),relative_change=float(f.mean()/c.mean()-1),source_bootstrap_95_percent_interval=np.quantile(ratios,[.025,.975]).tolist())
    write(OUT/'uncertainty.json',uncertainty)
    links=[]
    if (OUT/'index.html').exists():
        content=(OUT/'index.html').read_text(encoding='utf8')
        for link in re.findall(r'(?:href|src)="([^"]+)"',content):
            if not link.startswith(('#','http')):assert (OUT/link).is_file(),link;links.append(link)
    verification=dict(source_count=len(sources),cross_split_near_duplicate_conflicts=conflicts,historical_overlap_conflicts=historical_conflicts,alignment_cv2_mean_error_255=align_mae,
        identity_gradient_on_head_output=float(idg.abs().sum()),local_gradient_on_head_output=float(lg.abs().sum()),teacher_frozen=True,equal_training_schedules=True,
        default_A_hash_unchanged=True,default_detector_hash_unchanged=True,paired_images=len(records)//3,historical_images=len(read(OUT/'historical_records.json')) if (OUT/'historical_records.json').exists() else 0,html_links_checked=len(links),default_changed=False)
    write(OUT/'verification.json',verification);print(verification,flush=True);print(uncertainty,flush=True)
if __name__=='__main__':main()
