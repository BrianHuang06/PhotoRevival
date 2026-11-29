"""Supplements the matched-budget trial by freezing the original numeric cutoff for repair."""
import sys,time,shutil
from pathlib import Path
from collections import Counter
from paired_lines_protocol import ROOT,OUT,BASE,RED,INTEGRATED,ARMS,read,write,sha,np,Image,cv2
from score_paired_lines import inputs,im,mask,mae,stats


def inventory():
    return read(OUT/'eval_protocol.json')['cases']+read(OUT/'plate_lock.json')['cases']+read(OUT/'prior28_lock.json')['cases']


def lock():
    rows=inventory()
    cuts=read(OUT/'cutoffs.json')
    path=OUT/'strict_threshold_protocol.json'
    protocol=dict(cases=[r['id'] for r in rows],main=sha(OUT/'eval_protocol.json'),plates=sha(OUT/'plate_lock.json'),prior=sha(OUT/'prior28_lock.json'),endpoint=read(OUT/'trained.json')['sha256'],cutoff=cuts['fusion'],calibrated_candidate=cuts['candidate'],fixed_numeric_cutoff=True,notes='Additional sensitivity test triggered by opposite material FPR direction under fixed vs matched calibration. All previously inventoried sources and same final pipeline/seed. No further training/tuning. Reuse final RGB only for exact input and exact full native mask. New 43 rated with original focus, preserving first-pass scores. Historical benchmark remains repeated development.')
    if path.exists():assert read(path)==protocol
    else:write(path,protocol)


def main():
    from repair_paired_lines import core,Selector,transitions,blend
    lock();rows=inventory();h=sha(OUT/'strict_threshold_protocol.json')
    torch=core.torch;torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipe,emb=core.load(core.verify_protocol(core.PARENT/'evaluation_protocol.json'),'new1024')
    observed=[];hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    selector=Selector()
    c=next(r for r in rows if r['id']=='material_tex037_v00_light');cid=c['id'];m=mask(OUT/'masks'/cid/'fusion.png');y=im(c['input'])
    b,meta=core.infer(pipe,emb,c,m,observed);_,route,inv,_,_=selector.apply(y,m,b)
    assert np.array_equal(blend(inv,b,m,transitions(m,route,b)[0]),im(OUT/'outputs'/cid/'fusion.png'))
    write(OUT/'strict_probe.json',dict(id=cid,previous_full_exact=True,**meta))
    thin={r['id']:r['thin'] for r in read(BASE/'thin_expansion_20261116/v2/morphology_inventory.json')}
    real={r['id']:r for r in read(ROOT/'data/work/real_whole_red_20261118/v2/dataset.json')['items']}
    oldrows={r['id']:r for r in read(OUT/'per_case.json')+read(OUT/'prior28_results.json')}
    groups=['fresh_crack','fresh','artefact_scratch','line','materials','expanded','identity','real','prior_real']
    ordered=sorted(rows,key=lambda r:groups.index(r['group']))
    start=time.monotonic();scored={}
    for i,c in enumerate(ordered,1):
        cid=c['id'];d=OUT/'outputs'/cid;md=OUT/'masks'/cid
        mh=sha(md/'candidate_fixed.png');rec=read(md/'record.json')
        assert rec['input']==c['sha256']==sha(c['input']) and mh==rec['hashes']['candidate_fixed']
        y=im(c['input']);m=mask(md/'candidate_fixed.png')
        path=d/'candidate_fixed.png';record=path.with_suffix('.json')
        if record.exists():
            rr=read(record);assert rr['protocol']==h and rr['hash']==sha(path) and rr['mask']==mh
            final=im(path)
        else:
            same=next((a for a in ARMS if rec['hashes'][a]==mh),None)
            if same:
                src=d/(same+'.png');info=read(src.with_suffix('.json'))
                assert info['mask']==mh and info['hash']==sha(src) and info['input']==c['sha256']
                shutil.copyfile(src,path);final=im(path);mode='exact_final_reuse';extra=dict(arm=same)
            else:
                b,extra=core.infer(pipe,emb,c,m,observed)
                assert extra['actual_steps']==(28 if extra['working_selected_pixels'] else 0)
                _,route,inv,_,_=selector.apply(y,m,b);final=blend(inv,b,m,transitions(m,route,b)[0])
                Image.fromarray(final).save(path);mode='fresh_sdxl' if extra['actual_steps'] else 'passthrough'
            rr=dict(hash=sha(path),protocol=h,mask=mh,input=c['sha256'],mode=mode,**extra)
            write(record,rr)
        assert np.array_equal(y[~m],final[~m])
        target,v,n,t=inputs(c,thin,real)
        s=dict(selected=int(m.sum()),mode=rr['mode'])
        if v is not None:s.update(visible_n=int(v.sum()),miss=int((v&~m).sum()))
        if n is not None:s.update(normal_n=int(n.sum()),fp=int((n&m).sum()))
        if t is not None:s.update(thin_n=int(t.sum()),thin_hit=int((t&m).sum()))
        if target is not None:
            e=final.astype('int16')-target;bad=np.abs(e).max(2)>=24
            s.update(visible=mae(e,v,2),normal=mae(e,n),thin=mae(e,t,2),harm=int((n&bad).sum()),selected_residual=int((m&v&bad).sum()),missed_residual=int((~m&v&bad).sum()))
        if c['group']=='artefact_scratch':s['normal_change']=mae(final.astype('int16')-y,n)
        item=dict(oldrows[cid]);item['candidate']=s;item['candidate_fixed']=s
        scored[cid]=item;write(d/'fixed_score.json',s)
        write(OUT/'strict_progress.json',dict(done=i,total=len(ordered),id=cid,seconds=time.monotonic()-start))
    hook.remove();allrows=[scored[c['id']] for c in rows]
    write(OUT/'strict_per_case.json',allrows);write(OUT/'strict_summary.json',stats(allrows))
    write(OUT/'strict_done.json',dict(cases=len(allrows),protocol=h,summary=sha(OUT/'strict_summary.json'),modes=dict(Counter(r['candidate']['mode'] for r in allrows))))


if __name__=='__main__':(lock if 'lock' in sys.argv else main)()
