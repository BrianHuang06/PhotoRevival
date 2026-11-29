"""Supplement the full evaluation with six archived 512px line controls on four backgrounds."""
from integrated_repair_20261118 import OUT,BASE,ROOT,RED,im,sha,read,write,sys,Path,np,cv2,Image,Selector,infer,score,draw
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core


def main():
    cv2.setNumThreads(1);core.torch.set_num_threads(2)
    core.torch.backends.cuda.matmul.allow_tf32=False;core.torch.backends.cudnn.allow_tf32=False
    dataset=[c for c in read(BASE/'eomt_all250_20261115/protocol.json')['cases'] if c['group']=='line']
    assert len(dataset)==6 and len({c['source'] for c in dataset})==4
    write(OUT/'line_protocol.json',dict(implementation=sha(__file__),parent=sha(OUT/'protocol.json'),cases=[c['id'] for c in dataset],
          groups=['line_fusion','line_candidate'],settings='same CFG1/1024/28 steps, native 512 inputs, archived positive/normal supports; separate regression only'))
    pipe,emb=core.load(core.verify_protocol(core.PARENT/'evaluation_protocol.json'),'new1024')
    observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    selector=Selector()
    for arm in ('fusion','candidate'):
        group='line_'+arm;folder=OUT/group;folder.mkdir(exist_ok=True);rows=[]
        for c in dataset:
            cid=c['id'];det=RED/'detection'/cid
            mp=det/(arm+'_mask.png');rec=read(det/'record.json');assert sha(mp)==rec[arm+'_mask_sha256'] and sha(c['input'])==rec['input_sha256']
            mask=im(mp,'L')>0;y=im(c['input']);dest=folder/(cid+'_sdxl.png')
            scored=dict(c,target=str(Path(c['input']).with_name('clean.png')),alpha=c['mask'],visible=c['mask'],trusted_reference=c['normal'])
            normal=im(c['normal'],'L')>0;vis=im(c['mask'],'L')>0
            assert not (vis&normal).any() and np.array_equal(y[normal],im(scored['target'])[normal])
            base,meta=core.infer(pipe,emb,c,mask,observed)
            assert meta['actual_steps']==28 and np.array_equal(base[~mask],y[~mask])
            Image.fromarray(base).save(dest)
            arms,route,weights,n=infer(y,mask,base,selector,None)
            assert all(np.array_equal(v[~mask],y[~mask]) for v in arms.values())
            stats,gt=score(scored,arms,mask,route,None)
            row=dict(id=cid,source=c['source'],tone='legacy',selected=int(mask.sum()),links=n,input_sha256=sha(c['input']),mask_sha256=sha(mp),base_sha256=sha(dest),**stats)
            for name,key in [('combined','Combined'),('contour','CombinedContour')]:
                p=folder/(cid+'_'+name+'.png');Image.fromarray(arms[key]).save(p);assert np.array_equal(im(p),arms[key])
            arms['Reference']=gt;draw(folder/(cid+'.jpg'),arms,mask,False);rows.append(row)
        write(OUT/(group+'.json'),rows);print(group,len(rows),flush=True)
    hook.remove()


if __name__=='__main__':
    main()
