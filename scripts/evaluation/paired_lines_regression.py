"""Re-evaluate the previous 28 real museum photos at their original locked locations."""
import sys,time,secrets
from pathlib import Path
from paired_lines_protocol import ROOT,OUT,BASE,ARMS,read,write,sha,Image,np
OLD=BASE/'real_generalization_20261125'


def lock():
    assert sha(OLD/'protocol.json')==(OLD/'protocol.sha256').read_text().strip()
    rows=[];focus={}
    for r in read(OLD/'protocol.json')['cases']:
        k='prior_'+r['id'];p=OLD/r['id'];w,h=Image.open(r['input']).size
        s=160;x=int(np.clip(w*r['focus'][0]-s/2,0,w-s));y=int(np.clip(h*r['focus'][1]-s/2,0,h-s))
        assert sha(r['input'])==r['sha256']
        info=read(p/'fusion.json')
        assert sha(p/'fusion.png')==info['hash'] and sha(p/'fusion_mask.png')==info['mask']
        rows.append(dict(r,id=k,source=r['id'],group='prior_real',old_output=str(p/'fusion.png'),old_hash=info['hash'],old_mask=info['mask']))
        focus[k]=dict(kind=dict(detail='normal',damage='scratch').get(r['group'],'other'),feature=r['note'],box=[x,y,s])
    assert len(rows)==28
    write(OUT/'prior28_lock.json',dict(cases=rows,focus=focus,prior_protocol=sha(OLD/'protocol.json'),main=sha(OUT/'eval_protocol.json')))
    key=read(OUT/'blind_key.json')
    for r in rows:
        if r['id'] not in key:
            a=['fusion','candidate'];secrets.SystemRandom().shuffle(a);key[r['id']]=a
    write(OUT/'blind_key.json',key)


def detect():
    from paired_lines_plate_eval import detect_cases
    rows=read(OUT/'prior28_lock.json')['cases'];detect_cases(rows)
    for r in rows:assert sha(OUT/'masks'/r['id']/'fusion.png')==r['old_mask']
    write(OUT/'prior28_detected.json',dict(cases=28,cutoffs=sha(OUT/'cutoffs.json'),lock=sha(OUT/'prior28_lock.json')))


def repair():
    from repair_paired_lines import core,Selector,transitions,blend,cv2
    cut=read(OUT/'prior28_detected.json');assert cut['lock']==sha(OUT/'prior28_lock.json') and cut['cutoffs']==sha(OUT/'cutoffs.json')
    torch=core.torch;torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipe,emb=core.load(core.verify_protocol(core.PARENT/'evaluation_protocol.json'),'new1024')
    observed=[];hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    selector=Selector();rows=[]
    for i,r in enumerate(read(OUT/'prior28_lock.json')['cases']):
        y=core.rgb(r['input']);md=OUT/'masks'/r['id'];d=OUT/'outputs'/r['id'];d.mkdir(parents=True,exist_ok=True)
        rec=read(md/'record.json');assert rec['input']==sha(r['input']) and rec['endpoint']==read(OUT/'trained.json')['sha256']
        row=dict(id=r['id'],source=r['source'],group=r['group'])
        for a in ARMS:
            m=core.mask(md/(a+'.png'));h=sha(md/(a+'.png'));assert h==rec['hashes'][a]
            dest=d/(a+'.png');record=dest.with_suffix('.json')
            if record.exists():
                rr=read(record);assert rr['hash']==sha(dest) and rr['mask']==h and rr['lock']==cut['lock']
                f=core.rgb(dest)
            else:
                if a=='fusion':
                    import shutil
                    assert sha(r['old_output'])==r['old_hash'] and h==r['old_mask']
                    shutil.copyfile(r['old_output'],dest);f=core.rgb(dest);mode='verified_historical_full_output'
                else:
                    base,meta=core.infer(pipe,emb,r,m,observed)
                    assert meta['actual_steps']==(28 if meta['working_selected_pixels'] else 0)
                    _,route,inv,_,_=selector.apply(y,m,base);f=blend(inv,base,m,transitions(m,route,base)[0])
                    Image.fromarray(f).save(dest);mode='fresh_sdxl' if meta['actual_steps'] else 'passthrough'
                assert np.array_equal(f[~m],y[~m])
                rr=dict(hash=sha(dest),mask=h,input=r['sha256'],lock=cut['lock'],mode=mode)
                write(record,rr)
            assert np.array_equal(f[~m],y[~m])
            row[a]=dict(selected=int(m.sum()),changed=int(np.any(f!=y,2).sum()),mode=rr['mode'])
        rows.append(row);write(OUT/'prior28_progress.json',dict(done=i+1,total=28))
    hook.remove();write(OUT/'prior28_results.json',rows)


if __name__=='__main__':{'lock':lock,'detect':detect,'repair':repair}[sys.argv[1]]()
