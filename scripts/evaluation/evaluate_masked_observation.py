"""Exact-mask SDXL evaluation followed by old-fusion real-photo integrated repair."""
from pathlib import Path
import argparse
import sys
import shutil

from repair_paired_lines import core, Selector, transitions, blend
from paired_lines_protocol import BASE, OUT as PREVIOUS, sha, write, read, np, Image, cv2
from photo_revival.masked_observation import MaskedObservation, observed_luminance
from scripts.training.train_masked_observation import TRIAL

OUT=BASE/'masked_observation_20261127'
ARMS=('old','zero','hint')


def freeze():
    OUT.mkdir(exist_ok=True)
    source=read(PREVIOUS/'eval_protocol.json')['cases']+read(PREVIOUS/'plate_lock.json')['cases']
    morphology={r['id']:r for r in read(BASE/'thin_expansion_20261116/v2/morphology_inventory.json')}
    rows=[]
    for c in source:
        g=c['group']
        if g not in ('materials','expanded','real','fresh','fresh_crack'):continue
        cid=c['id']; paired=g in ('materials','expanded')
        assert sha(c['input'])==c['sha256']
        if paired:
            key='full_coverage_condition' if g=='materials' else 'visible'
            m=c['mask' if g=='materials' else 'visible']
            assert sha(m)==c['hashes'][key] and sha(c['target'])==c['hashes']['target']
        else:
            m=PREVIOUS/'masks'/cid/'fusion.png';record=read(m.parent/'record.json')
            assert record['input']==c['sha256'] and record['hashes']['fusion']==sha(m)
        r=dict(id=cid,source=c['source'],group=g,input=c['input'],image_hash=c['sha256'],mask=str(m),mask_hash=sha(m),tone=c.get('tone'),role=c.get('role'))
        if paired:
            thin=morphology[cid]['thin'] if g=='materials' else m
            r.update(target=c['target'],target_hash=sha(c['target']),thin=thin,thin_hash=sha(thin))
        rows.append(r)
    assert len(rows)==427 and len(set(c['id'] for c in rows))==427
    p=dict(cases=rows,training_protocol=sha(core.PARENT/'protocol.json'),training_schedule=sha(core.PARENT/'schedule.json'),
           settings=dict(CFG=1,long_side=1024,strength=.95,steps=28,seed=42),detector_cutoff=read(PREVIOUS/'cutoffs.json')['fusion'],
           contour_metric='Reference Canny(40,100), one pixel dilation, intersect exact visible mask. Mean L2 distance of signed Sobel luminance gradient vectors (scale 1/8), per eligible image. Also evaluate surviving evidence where damaged gradient projects positively onto reference and >=50% reference magnitude. Synthetic reference only used for scoring.',
           residual_metric='max absolute RGB reference error >=24 in exact mask; MSE separately. Real stored auto masks, smooth selector. All sets previously evaluated.')
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    return p


def gradients(im):
    y=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('float32')
    return np.stack([cv2.Sobel(y,-1,x,1-x,ksize=3,scale=.125) for x in (1,0)],axis=-1)


def metrics(c,inp,final,m):
    t=core.rgb(c['target']);v=core.mask(c['thin'])&m
    e=final.astype('float32')-t
    edge=cv2.Canny(cv2.cvtColor(t,cv2.COLOR_RGB2GRAY),40,100)>0
    ref=gradients(t);g=gradients(final);gi=gradients(inp)
    strength=(ref*ref).sum(-1)
    edge=m & (cv2.dilate(edge.astype('uint8'),np.ones((3,3),np.uint8))>0) & (strength>=16)
    surviving=edge & ((gi*ref).sum(-1)>=.5*strength)
    err=np.linalg.norm(g-ref,axis=-1)
    def avg(x,b):return float(x[b].mean(dtype='float64')) if b.any() else None
    return dict(mse=avg(e*e,m),residual=avg(np.abs(e).max(2)>=24,m),thin=avg(e*e,v),thin_n=int(v.sum()),
                contour=avg(err,edge),contour_n=int(edge.sum()),visible_contour=avg(err,surviving),visible_contour_n=int(surviving.sum()))


def run(arm,phase):
    torch=core.torch;torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pr=read(OUT/'protocol.json');parent=core.verify_protocol(core.PARENT/'evaluation_protocol.json')
    trained=TRIAL/arm
    if arm=='old':
        pipe,emb=core.load(parent,'new1024')
        endpoint=Path(read(parent['config'])['output_dir'])/'final'
    else:
        s=read(trained/'training_summary.json');endpoint=trained/'final'
        assert s['optimizer_steps']==1333 and s['samples']==5330 and s['adapter_sha256']==sha(endpoint/'adapter_model.safetensors') and s['hint_sha256']==sha(trained/'hint.pt')
        pipe,emb=core.load(dict(parent,old_adapter=str(endpoint)),'old512')
        hint=MaskedObservation().cuda().eval().requires_grad_(False)
        hint.load_state_dict(torch.load(trained/'hint.pt',weights_only=True))
        def condition(module,args):
            sample=args[0];assert sample.shape[1]==9 and sample.shape[-2:]==delta.shape[-2:]
            new=torch.cat((sample[:,:5],(sample[:,5:].float()+delta).to(sample.dtype)),dim=1)
            return (new,*args[1:])
        pipe.unet.register_forward_pre_hook(condition)
    observed=[]
    pipe.unet.register_forward_hook(lambda mod,args,out:observed.append(str((out[0] if isinstance(out,tuple) else out.sample).dtype)))
    selector=Selector() if phase=='real' else None
    bind=dict(protocol=sha(OUT/'protocol.json'),adapter=sha(endpoint/'adapter_model.safetensors'),hint=sha(trained/'hint.pt') if arm!='old' else None)
    cases=[r for r in pr['cases'] if ('target' in r)==(phase=='exact')]
    for i,c in enumerate(cases):
        d=OUT/'outputs'/c['id'];d.mkdir(exist_ok=True,parents=True)
        out=d/(arm+'.png');meta=out.with_suffix('.json')
        if meta.exists():
            rec=read(meta);assert rec['binding']==bind and sha(out)==rec['hash'];continue
        inp=core.rgb(c['input']);m=core.mask(c['mask'])
        assert sha(c['input'])==c['image_hash'] and sha(c['mask'])==c['mask_hash']
        if arm!='old':
            work,f=core.geometry.prepare_working_image(Image.fromarray(inp),1024)
            wm=core.geometry.mask_to_working(Image.fromarray(m.astype('uint8')*255),f,work.size)
            with torch.inference_mode():delta=hint(observed_luminance(work,wm).cuda(),zero=arm=='zero')
        historical=None
        if arm=='old' and c['group']=='materials':
            historical=BASE/'all_materials_cfg1_20261112'/c['id']/'new.png'
            h=read(historical.with_suffix('.json'));assert h['input_sha256']==c['image_hash'] and h['mask_sha256']==c['mask_hash'] and h['output_sha256']==sha(historical)
        if arm=='old' and phase=='real':
            historical=PREVIOUS/'outputs'/c['id']/'fusion.png'
            h=read(historical.with_suffix('.json'));assert h['input']==c['image_hash'] and h['mask']==c['mask_hash'] and h['hash']==sha(historical)
        if historical and i>0:
            shutil.copyfile(historical,out);final=core.rgb(out);how='verified prior output'
        else:
            base,info=core.infer(pipe,emb,c,m,observed)
            assert info['actual_steps']==(28 if info['working_selected_pixels'] else 0)
            final=base
            if selector:
                _,route,inv,_,_=selector.apply(inp,m,base)
                final=blend(inv,base,m,transitions(m,route,base)[0])
            if historical:assert np.array_equal(final,core.rgb(historical))
            Image.fromarray(final).save(out);how='fresh'
        assert final.shape==inp.shape and np.array_equal(final[~m],inp[~m])
        values={}
        if phase=='exact':
            assert sha(c['target'])==c['target_hash'] and sha(c['thin'])==c['thin_hash']
            values=metrics(c,inp,final,m)
        write(meta,dict(binding=bind,hash=sha(out),mode=how,metrics=values,selected=int(m.sum()),changed=int(np.any(inp!=final,axis=2).sum())))
        write(OUT/(phase+'_'+arm+'_progress.json'),dict(done=i+1,total=len(cases),id=c['id']))
    write(OUT/(phase+'_'+arm+'_done.json'),dict(count=len(cases),binding=bind))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('arm',choices=(*ARMS,'freeze'));ap.add_argument('phase',nargs='?',choices=('exact','real'))
    a=ap.parse_args()
    if a.arm=='freeze':freeze()
    else:run(a.arm,a.phase)
