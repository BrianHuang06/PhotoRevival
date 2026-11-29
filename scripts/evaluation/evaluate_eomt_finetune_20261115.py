"""Frozen final endpoint evaluation: full250,6 lines,8 real, no repair."""
from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.finetune_eomt_20261115 import OUT,BASE,PRIOR,TARGET,read,write,sha,arr,load_model,trainable,setup,author,torch,np,Image
from PIL import ImageOps,ImageDraw
from scripts.evaluation.try_eomt_all250_20261115 import count,total,IDS
def mask(p):return arr(p,'L')>0
def positions(n):return [0] if n<=512 else sorted({*range(0,n-512+1,384),n-512})
PRETRAINED=BASE/'eomt_tiles_20261115';CURRENT=BASE/'all250_detector_repair_cfg1_20261114'
def main():
    setup();p=read(OUT/'protocol.json');assert sha(__file__)==p['eval_script_sha256']
    parent=read(p['eval_parent_protocol']);assert sha(p['eval_parent_protocol'])==p['eval_parent_protocol_sha256']
    training=read(OUT/'training_complete.json');assert training['updates']==2500 and sha(training['endpoint'])==training['endpoint_sha256']
    m=load_model(p['source']['path']);names=trainable(m);state=torch.load(training['endpoint'],map_location='cpu',weights_only=True)
    assert state['protocol_sha256']==sha(OUT/'protocol.json') and set(state['state_dict'])==set(names)==set(state['trainable_names'])
    with torch.no_grad():
        for n,v in m.named_parameters():
            if n in state['state_dict']:v.copy_(state['state_dict'][n])
    m.eval().requires_grad_(False);del state
    from transformers import AutoImageProcessor
    processor=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    dest=OUT/'evaluation';dest.mkdir(exist_ok=True);ph=sha(OUT/'protocol.json');window=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype('float32');start=time.monotonic()
    for i,c in enumerate(parent['cases']):
        d=dest/c['id'];d.mkdir(exist_ok=True)
        if (d/'record.json').exists():
            r=read(d/'record.json');assert r['protocol_sha256']==ph and sha(d/'score.npz')==r['score_sha256'] and sha(d/'classes.png')==r['classes_sha256'];continue
        a=arr(c['input']);h,w=a.shape[:2];a=np.pad(a,((0,max(0,512-h)),(0,max(0,512-w)),(0,0)),mode='reflect' if min(h,w)>1 else 'edge');hh,ww=a.shape[:2]
        coords=[(x,y) for y in positions(hh) for x in positions(ww)];acc=np.zeros((17,hh,ww),np.float32);weights=np.zeros((hh,ww),np.float32)
        with torch.inference_mode():
            for x,y in coords:
                inputs=processor(images=Image.fromarray(a[y:y+512,x:x+512]),return_tensors='pt').to('cuda');outputs=m(**inputs);s=author.semantic_scores(outputs)[0].cpu().numpy()
                if len(coords)==1:acc[:]=s;weights[:]=1
                else:acc[:,y:y+512,x:x+512]+=s*window;weights[y:y+512,x:x+512]+=window
                del inputs,outputs,s
        assert weights.min()>0;acc=(acc/weights[None])[:,:h,:w];cl=acc.argmax(0).astype('uint8');prob=acc[TARGET].sum(0)/acc.sum(0).clip(1e-8)
        assert np.isfinite(prob).all();np.savez_compressed(d/'score.npz',score=prob);Image.fromarray(cl).save(d/'classes.png');Image.fromarray(np.isin(cl,TARGET).astype('uint8')*255).save(d/'argmax.png')
        write(d/'record.json',dict(protocol_sha256=ph,input_sha256=sha(c['input']),classes_sha256=sha(d/'classes.png'),score_sha256=sha(d/'score.npz'),argmax_sha256=sha(d/'argmax.png'),tiles=len(coords),precision='float32'))
        del acc,weights,a,prob
        if (i+1)%10==0:write(OUT/'evaluation_progress.json',dict(completed=i+1,total=264,seconds=time.monotonic()-start));print(json.dumps(read(OUT/'evaluation_progress.json')),flush=True)
    del m;torch.cuda.empty_cache();finish(p,parent)
def finish(p,parent):
    dest=OUT/'evaluation';cases=parent['cases'];strata={r['id']:r for r in read(CURRENT/'analysis.json')['cases']};prior_rows={r['id']:r for r in read(PRETRAINED/'records.json')}
    calibration=[];fp=normal=0
    for c in cases:
        if c['group']!='materials' or c['source'] not in p['calibration_sources']:continue
        n=~mask(c['alpha_support'])&mask(c['trusted_reference']);m=mask(CURRENT/c['id']/'new_mask.png')
        with np.load(dest/c['id']/'score.npz') as z:calibration.append(z['score'][n])
        fp+=int((m&n).sum());normal+=int(n.sum())
    budget=fp/normal;values=np.concatenate(calibration);threshold=float(np.quantile(values,1-budget,method='higher'))
    if (values>=threshold).mean()>budget:threshold=float(np.nextafter(np.float32(threshold),np.float32(np.inf)))
    assert (values>=threshold).mean()<=budget+1e-12
    write(OUT/'calibration.json',dict(threshold=threshold,normal_budget=budget,achieved=float((values>=threshold).mean()),sources=p['calibration_sources'],rule='Quantile then nextafter if ties exceed budget, only10 frozen calibration sources; threshold on normalized9class sum. Not argmax calibration.'))
    del values,calibration;records=[]
    for c in cases:
        d=dest/c['id'];rec=read(d/'record.json');assert sha(d/'score.npz')==rec['score_sha256'] and sha(d/'classes.png')==rec['classes_sha256'] and sha(c['input'])==rec['input_sha256']
        with np.load(d/'score.npz') as z:score=z['score']
        masks={'argmax':mask(d/'argmax.png'),'fixed05':score>=.5,'calibrated':score>=threshold,'pretrained':mask(PRETRAINED/c['id']/'mask.png')}
        for a in ('fixed05','calibrated'):Image.fromarray(masks[a].astype('uint8')*255).save(d/(a+'.png'))
        row=dict(id=c['id'],group=c['group'],source=c['source'])
        if c['group']!='real':
            v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference'])
            row.update({a:count(m,v,n) for a,m in masks.items()})
            if c['group']=='materials':
                current=mask(CURRENT/c['id']/'new_mask.png');row.update(current=count(current,v,n),tone=c['tone'],split=strata[c['id']]['split'])
                assert row['current']==prior_rows[c['id']]['current'] and row['pretrained']==prior_rows[c['id']]['tile']
            else:assert row['pretrained']==prior_rows[c['id']]['tile']
        else:row.update(selected_fractions={a:float(m.mean()) for a,m in masks.items()})
        records.append(row)
    write(OUT/'records.json',records);mat=[r for r in records if r['group']=='materials'];groups={}
    for name,rr in [('all',mat),('light',[r for r in mat if r['tone']=='light']),('dark',[r for r in mat if r['tone']=='dark']),('assessment',[r for r in mat if r['split']=='assessment']),('assessment_light',[r for r in mat if r['split']=='assessment' and r['tone']=='light']),('assessment_dark',[r for r in mat if r['split']=='assessment' and r['tone']=='dark'])]:
        groups[name]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),**{a:total([r[a] for r in rr]) for a in ('current','pretrained','argmax','fixed05','calibrated')})
    line=[r for r in records if r['group']=='line'];groups['line']={a:total([r[a] for r in line]) for a in ('pretrained','argmax','fixed05','calibrated')};groups['line']['current']=read(PRIOR/'line_regression.json')['new_calibrated']
    write(OUT/'summary.json',groups)
    selected=[c['id'] for c in cases if c['group']=='real']+IDS
    for tone in ('light','dark'):
        rr=[r for r in mat if r['tone']==tone]
        selected+=[max(rr,key=lambda r:r['calibrated']['tp']-r['current']['tp'])['id'],max(rr,key=lambda r:r['calibrated']['fp']-r['current']['fp'])['id']]
    selected=list(dict.fromkeys(selected));write(OUT/'visual_selection.json',selected);cards=[]
    for c in cases:
        d=dest/c['id'];a=arr(c['input']);current=mask(CURRENT/c['id']/'new_mask.png') if c['group']=='materials' else mask(PRIOR/c['id']/'new_calibrated.png') if c['group']=='real' else None
        panels=[('Input',a)]
        for label,m in [('Current SegFormer',current),('EoMT pretrained',mask(PRETRAINED/c['id']/'mask.png')),('EoMT trained argmax',mask(d/'argmax.png')),('EoMT trained calibrated',mask(d/'calibrated.png'))]:
            if m is None:continue
            ov=a.copy();ov[m]=np.rint(a[m]*.4+np.array([255,35,35])*.6).astype('uint8');panels.append((label,ov))
        board=Image.new('RGB',(320*len(panels),365),'white');draw=ImageDraw.Draw(board)
        for j,(label,b) in enumerate(panels):
            im=ImageOps.contain(Image.fromarray(b),(320,320));board.paste(im,(320*j+(320-im.width)//2,35));draw.text((320*j+3,8),label,fill='black')
        board.save(d/'comparison.jpg',quality=95);cards.append(f'<h2>{c["id"]}</h2><img loading="lazy" style="max-width:100%" src="evaluation/{c["id"]}/comparison.jpg">')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>EoMT微调2500步检测对照</h1><p>红色为选区，无修复推理。最后一列阈值仅用10来源校准。</p>'+''.join(cards),encoding='utf-8')
    write(OUT/'evaluation_verification.json',dict(passed=True,cases=264,material=250,line=6,real=8,all_outputs_hashed=True,original_material_and_line_counts_reproduced=True,calibration_sources_only=True,training_updates=2500,production_changed=False))
    print(json.dumps({n:{a:{'recall':v['recall'],'normal_fpr':v['normal_fpr']} for a,v in g.items() if isinstance(v,dict)} for n,g in groups.items()},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
