"""Run the frozen automatic repair chain; validate historical reuse and native output."""
import sys
import time
from pathlib import Path
from paired_lines_protocol import OUT,ROOT,BASE,RED,INTEGRATED,ARMS,read,write,sha,np,Image,cv2
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
from local_selector_20261118 import Selector
from selector_transition_20261118 import transitions,blend


def archived(c,arm,history):
    g=c['group'];cid=c['id']
    if arm=='control':
        path=RED/'repair'/cid/'control.png'
        if not path.exists():return None
        r=read(path.with_suffix('.json'))
        assert r['protocol_sha256']==sha(RED/'repair_protocol_v2.json')
    elif arm=='fusion':
        if g=='materials':path=BASE/'fusion_repair_cfg1_20261116'/cid/'fusion.png'
        elif g in ('expanded','identity'):path=BASE/'thin_expansion_20261116/v2/new'/cid/'fusion.png'
        elif g=='line':path=INTEGRATED/'line_fusion'/(cid+'_sdxl.png')
        elif g=='real':path=INTEGRATED/'gpu'/c['source']/'old_auto.png'
        else:return None
        if g in ('line','real'):
            r=history[cid];r=dict(r,output_sha256=r['base_sha256'])
        else:r=read(path.with_suffix('.json'))
    else:return None
    assert sha(path)==r['output_sha256'] and c['sha256']==r['input_sha256']
    assert sha(OUT/'masks'/cid/(arm+'.png'))==r['mask_sha256'],cid
    return path


def main():
    torch=core.torch;torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pr=read(OUT/'eval_protocol.json');cases=pr['cases']
    done=read(OUT/'detection_done.json')
    assert done['protocol']==sha(OUT/'eval_protocol.json') and done['cases']==len(cases)
    plates=read(OUT/'plates_detected.json')
    assert plates['lock']==sha(OUT/'plate_lock.json') and plates['cutoffs']==done['cutoffs']
    cases=cases+read(OUT/'plate_lock.json')['cases']
    old=read(RED/'repair_protocol_v2.json')
    assert sha(old['adapter_path'])==old['adapter_sha256']
    history={r['id']:r for r in read(INTEGRATED/'line_fusion.json')}
    reals={c['source']:c['id'] for c in cases if c['group']=='real'}
    history.update({reals[r['id']]:r for r in read(INTEGRATED/'real_fusion.json')})
    parent=core.verify_protocol(core.PARENT/'evaluation_protocol.json')
    pipe,emb=core.load(parent,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    selector=Selector();binding=dict(eval=done['protocol'],plates=plates['lock'],cutoffs=done['cutoffs'],checkpoint=read(OUT/'trained.json')['sha256'],adapter=old['adapter_sha256'],implementation=sha(__file__))
    probes=[]
    for cid in ('material_tex037_v00_light','material_tex056_v00_dark'):
        c=next(r for r in cases if r['id']==cid);m=core.mask(OUT/'masks'/cid/'fusion.png')
        y,meta=core.infer(pipe,emb,c,m,observed)
        assert np.array_equal(y,core.rgb(archived(c,'fusion',history)))
        probes.append(dict(id=cid,exact=True,**meta))
    write(OUT/'probes.json',probes)
    order=['fresh_crack','artefact_scratch','fresh','line','materials','expanded','identity','real']
    start=time.monotonic()
    for i,c in enumerate(sorted(cases,key=lambda c:order.index(c['group'])),1):
        cid=c['id'];d=OUT/'outputs'/cid;d.mkdir(parents=True,exist_ok=True)
        md=OUT/'masks'/cid;record=read(md/'record.json')
        assert record['input']==sha(c['input'])==c['sha256']
        y=core.rgb(c['input']);available={}
        for arm in ARMS:
            mpath=md/(arm+'.png');mh=sha(mpath);m=core.mask(mpath)
            assert mh==record['hashes'][arm]
            out=d/(arm+'.png');rp=out.with_suffix('.json')
            if rp.exists():
                rec=read(rp);assert rec['binding']==binding and rec['mask']==mh and rec['hash']==sha(out) and rec['input']==c['sha256']
            else:
                hist=archived(c,arm,history)
                if mh in available:
                    import shutil
                    shutil.copyfile(available[mh],out)
                    mode='exact_mask_and_input_reuse';meta={}
                else:
                    if hist is not None:
                        base=core.rgb(hist);mode='verified_historical_sdxl';meta=dict(base=str(hist),base_hash=sha(hist))
                    else:
                        base,meta=core.infer(pipe,emb,c,m,observed)
                        assert meta['actual_steps']==(28 if meta['working_selected_pixels'] else 0)
                        mode='fresh_sdxl' if meta['actual_steps'] else 'passthrough'
                    assert np.array_equal(y[~m],base[~m])
                    _,route,inv,_,_=selector.apply(y,m,base)
                    final=blend(inv,base,m,transitions(m,route,base)[0])
                    assert np.array_equal(final[~m],y[~m])
                    Image.fromarray(final).save(out)
                write(rp,dict(binding=binding,id=cid,input=c['sha256'],hash=sha(out),mask=mh,mode=mode,**meta))
            available[mh]=out
        write(OUT/'repair_progress.json',dict(done=i,total=len(cases),id=cid,seconds=time.monotonic()-start))
    hook.remove()
    write(OUT/'repair_complete.json',dict(cases=len(cases),outputs=len(cases)*3,binding=binding))


if __name__=='__main__':
    import subprocess
    if not (OUT/'plates_detected.json').exists():
        subprocess.run([sys.executable,str(Path(__file__).with_name('paired_lines_plate_eval.py'))],check=True)
    main()
