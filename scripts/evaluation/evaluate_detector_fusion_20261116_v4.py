"""Frozen final fusion evaluation; same250 materials,6 line controls,8 real inputs."""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_detector_fusion_20261116_v2 as tr
from scripts.evaluation.try_eomt_all250_20261115 import count,total,IDS
from PIL import Image,ImageDraw,ImageOps
torch,np=tr.torch,tr.np
read,write,sha,arr=tr.read,tr.write,tr.sha,tr.arr
OUT=tr.OUT;BASE=tr.base.BASE;EOMT=tr.EOMT;OLD=BASE/'eomt_full_repair_cfg1_20261115'
def mask(p):return arr(p,'L')>0
def positions(n):return [0] if n<=512 else sorted({*range(0,n-512+1,384),n-512})

def main():
    p=tr.verify();amendment=read(OUT/'evaluation_amendment_v4.json');assert sha(__file__)==amendment['evaluation_script_sha256'] and sha(OUT/'protocol_v2.json')==amendment['training_protocol_sha256'];tr.base.setup()
    parent=read(p['eval_parent_protocol']);training=read(OUT/'training_complete.json')
    assert training['updates']==2500 and sha(training['endpoint'])==training['endpoint_sha256']
    seg,e=tr.load_teachers(p)
    from transformers import AutoImageProcessor
    processor=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    before=[tr.state_digest(m) for m in (seg,e)]
    m=tr.Fusion().cuda().eval().requires_grad_(False);state=torch.load(training['endpoint'],map_location='cpu',weights_only=True)
    assert state['protocol_sha256']==sha(OUT/'protocol_v2.json');m.load_state_dict(state['state_dict']);del state
    window=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype('float32');start=time.monotonic()
    dest=OUT/'evaluation_v4';dest.mkdir(exist_ok=True)
    for i,c in enumerate(parent['cases']):
        d=dest/c['id'];d.mkdir(exist_ok=True)
        if (d/'record.json').exists():
            r=read(d/'record.json');assert r['protocol_sha256']==sha(OUT/'protocol_v2.json') and sha(d/'score.npz')==r['score_sha256'];continue
        a=arr(c['input']);h,w=a.shape[:2];a=np.pad(a,((0,max(0,512-h)),(0,max(0,512-w)),(0,0)),mode='reflect' if min(h,w)>1 else 'edge');hh,ww=a.shape[:2]
        coords=[(x,y) for y in positions(hh) for x in positions(ww)]
        accum=np.zeros((2,hh,ww),np.float32);semacc=np.zeros((17,hh,ww),np.float32);weights=np.zeros((hh,ww),np.float32)
        with torch.inference_mode():
            for x,y in coords:
                rgb=tr.tensor(a[y:y+512,x:x+512])
                torch.backends.cudnn.allow_tf32=True  # Frozen historical SegFormer detection flag.
                seglogit=seg(rgb)
                torch.backends.cudnn.allow_tf32=False  # Frozen EoMT/fusion FP32 inference.
                inp=processor(images=Image.fromarray(a[y:y+512,x:x+512]),return_tensors='pt').to('cuda')
                sem=tr.base.author.semantic_scores(e(**inp))
                q=(sem[:,tr.base.TARGET].sum(1,keepdim=True)/sem.sum(1,keepdim=True).clamp_min(1e-8)).clamp(1e-6,1-1e-6)
                z=torch.cat([seglogit,torch.logit(q)],1)
                responses=torch.cat([m(rgb,z).sigmoid(),z[:,0:1].sigmoid()],1)[0].cpu().numpy();sem=sem[0].cpu().numpy()
                if len(coords)==1:accum[:]=responses;semacc[:]=sem;weights[:]=1
                else:
                    accum[:,y:y+512,x:x+512]+=responses*window;semacc[:,y:y+512,x:x+512]+=sem*window;weights[y:y+512,x:x+512]+=window
        assert weights.min()>0;accum=(accum/weights[None])[:,:h,:w];semacc=(semacc/weights[None])[:,:h,:w]
        escore=semacc[tr.base.TARGET].sum(0)/semacc.sum(0).clip(1e-8)
        ed=EOMT/'evaluation'/c['id'];er=read(ed/'record.json')
        assert er['input_sha256']==sha(c['input']) and sha(ed/'score.npz')==er['score_sha256']
        with np.load(ed/'score.npz') as pack:cached=pack['score']
        diff=float(np.abs(escore-cached).max());assert diff<2e-6,(c['id'],diff)
        eth=read(EOMT/'calibration.json')['threshold'];assert np.array_equal(escore>=eth,mask(ed/'calibrated.png'))
        current=accum[1]>=read(tr.CONFIG)['threshold']
        if c['group']!='line':assert np.array_equal(current,mask(OLD/c['id']/'old_mask.png')),c['id']
        assert np.isfinite(accum).all();np.savez_compressed(d/'score.npz',score=accum[0],current=accum[1]);Image.fromarray(current.astype('uint8')*255).save(d/'current.png')
        write(d/'record.json',dict(protocol_sha256=sha(OUT/'protocol_v2.json'),input_sha256=sha(c['input']),score_sha256=sha(d/'score.npz'),current_mask_sha256=sha(d/'current.png'),eomt_score_sha256=er['score_sha256'],eomt_max_abs_difference=diff,teacher_masks_reproduced=True,tiles=len(coords),precision='FP32 inference',evaluation_script_sha256=sha(__file__)))
        if (i+1)%10==0:
            progress=dict(completed=i+1,total=264,seconds=time.monotonic()-start);write(OUT/'evaluation_progress.json',progress);print(tr.base.json.dumps(progress),flush=True)
    assert before==[tr.state_digest(q) for q in (seg,e)]
    del seg,e,m;torch.cuda.empty_cache();finish(p,parent)

def finish(p,parent):
    cases=parent['cases'];dest=OUT/'evaluation_v4';values=[];fp=normal=0
    for c in cases:
        if c['group']!='materials' or c['source'] not in p['calibration_sources']:continue
        n=~mask(c['alpha_support'])&mask(c['trusted_reference'])
        with np.load(dest/c['id']/'score.npz') as z:values.append(z['score'][n])
        fp+=int((mask(dest/c['id']/'current.png')&n).sum());normal+=int(n.sum())
    budget=fp/normal;values=np.concatenate(values);threshold=float(np.quantile(values,1-budget,method='higher'))
    if (values>=threshold).mean()>budget:threshold=float(np.nextafter(np.float32(threshold),np.float32(np.inf)))
    assert (values>=threshold).mean()<=budget+1e-12
    write(OUT/'calibration.json',dict(threshold=threshold,normal_budget=budget,achieved=float((values>=threshold).mean()),sources=p['calibration_sources'],rule='Only10source trusted normal quantile+higher/nextafter; same current normal budget, no threshold sweep.'))
    del values;rows=[];assets={}
    for c in cases:
        d=dest/c['id'];rec=read(d/'record.json');assert sha(d/'score.npz')==rec['score_sha256'] and sha(c['input'])==rec['input_sha256']
        for k in ('input','mask','normal','alpha_support','trusted_reference'):
            if k in c:assets[c[k]]=sha(c[k])
        with np.load(d/'score.npz') as z:score=z['score']
        masks=dict(current=mask(d/'current.png'),eomt=mask(EOMT/'evaluation'/c['id']/'calibrated.png'),fusion=score>=threshold,fixed05=score>=.5)
        for a in ('fusion','fixed05'):Image.fromarray(masks[a].astype('uint8')*255).save(d/(a+'.png'))
        rec['fusion_mask_sha256']=sha(d/'fusion.png');write(d/'record.json',rec)
        row=dict(id=c['id'],group=c['group'],source=c['source'])
        if c['group']!='real':
            v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference'])
            row.update({a:count(m,v,n) for a,m in masks.items()})
            if c['group']=='materials':row.update(tone=c['tone'],split='calibration' if c['source'] in p['calibration_sources'] else 'assessment')
        else:row['selected_fractions']={a:float(m.mean()) for a,m in masks.items()}
        rows.append(row)
    write(OUT/'records.json',rows);write(OUT/'evaluation_assets.json',assets)
    mat=[r for r in rows if r['group']=='materials'];groups={}
    definitions=[('all',mat),('light',[r for r in mat if r['tone']=='light']),('dark',[r for r in mat if r['tone']=='dark']),('assessment',[r for r in mat if r['split']=='assessment']),('calibration',[r for r in mat if r['split']=='calibration']),('line',[r for r in rows if r['group']=='line'])]
    definitions += [('assessment_'+tone,[r for r in mat if r['split']=='assessment' and r['tone']==tone]) for tone in ('light','dark')]
    old=read(EOMT/'summary.json')
    for name,rr in definitions:
        groups[name]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),**{a:total([r[a] for r in rr]) for a in ('current','eomt','fusion','fixed05')})
        if name in old:
            for arm,oa in [('current','current'),('eomt','calibrated')]:
                for key in ('recall','normal_fpr'):assert abs(groups[name][arm][key]-old[name][oa][key])<1e-12,(name,arm,key)
    write(OUT/'summary.json',groups)
    selected=[c['id'] for c in cases if c['group'] in ('real','line')]+IDS
    for tone in ('light','dark'):
        rr=[r for r in mat if r['tone']==tone]
        for comparator in ('current','eomt'):
            for metric in ('tp','fp'):selected.append(max(rr,key=lambda r:r['fusion'][metric]-r[comparator][metric])['id'])
    selected=list(dict.fromkeys(selected));write(OUT/'visual_selection.json',selected);cards=[]
    for c in cases:
        d=dest/c['id'];a=arr(c['input']);panels=[('Input',a)]
        for label,path in [('Current',d/'current.png'),('Full EoMT',EOMT/'evaluation'/c['id']/'calibrated.png'),('Fusion',d/'fusion.png')]:
            m=mask(path);overlay=a.copy();overlay[m]=np.rint(a[m]*.4+np.array([255,35,35])*.6).astype('uint8');panels.append((label,overlay))
        board=Image.new('RGB',(1280,355),'white');draw=ImageDraw.Draw(board)
        for j,(label,b) in enumerate(panels):
            im=ImageOps.contain(Image.fromarray(b),(320,320));board.paste(im,(320*j+(320-im.width)//2,30));draw.text((320*j+4,8),label,fill='black')
        board.save(d/'comparison.jpg',quality=96);cards.append(f'<h2>{c["id"]}</h2><img loading="lazy" style="max-width:100%" src="evaluation_v4/{c["id"]}/comparison.jpg">')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>冻结双检测器＋融合模块</h1><p>当前SegFormer、全量EoMT、融合模块；红色为检测区域。250素材＋6细线＋8真实。</p>'+''.join(cards),encoding='utf-8')
    gates={}
    for tone in ('light','dark'):
        g=groups['assessment_'+tone];gates[tone+'_recall_vs_both']=g['fusion']['recall']>=max(g[a]['recall'] for a in ('current','eomt'))
    gates['assessment_normal_vs_current']=groups['assessment']['fusion']['normal_fpr']<=groups['assessment']['current']['normal_fpr']
    gates['line_retention']=groups['line']['fusion']['recall']>=groups['line']['current']['recall']
    write(OUT/'evaluation_verification.json',dict(passed=True,cases=264,material=250,line=6,real=8,teacher_masks_reproduced=True,teacher_summaries_reproduced=True,training_updates=2500,gates=gates,production_changed=False))
    print(tr.base.json.dumps(dict(summary=groups,gates=gates)),flush=True)

if __name__=='__main__':main()
