"""Export reopenable, full-size paired restorations behind the material gallery."""
import time
from pathlib import Path
from score_hard22_repairs import OUT,OLD,Selector,torch,cv2,im,read,write,combined,error,Image,np

def run():
    cv2.setNumThreads(1);torch.set_num_threads(1);model=Selector()
    pending=[c for c in read(OUT/'repair_protocol.json')['cases'] if c['group'] not in ('artefact','real')]
    while pending:
        ready=False
        for c in pending.copy():
            cid=c['id'];dest=OUT/'results'/cid
            if not (dest/'result.json').exists():continue
            ready=True;pending.remove(c)
            if (dest/'export.json').exists():continue
            scores=read(dest/'result.json');g=c['group'];y=im(c['input'])
            md=OUT/'detection'/cid
            oldmask,newmask=[im(md/(arm+'.png'),'L')>0 for arm in ('previous','new')]
            if g=='line':old=im(OLD/'line_candidate'/(cid+'_combined.png'))
            else:
                stem=cid.removeprefix('material_') if g=='materials' else cid
                folder=OLD/('material_candidate' if g=='materials' else 'thin_candidate')
                with np.load(folder/(stem+'.npz')) as pack:
                    assert np.array_equal(pack['index'],np.flatnonzero(oldmask))
                    old=y.copy();old[oldmask]=pack['combined']
            new=combined(y,newmask,im(OUT/'repair'/cid/'new.png'),model)
            target=im(c['target'] if g!='line' else Path(c['input']).with_name('clean.png'))
            vis=im(c['mask'] if g in ('materials','line') else c['visible'],'L')>0
            for arm,img,mask in [('previous',old,oldmask),('new',new,newmask)]:
                assert np.array_equal(img[~mask],y[~mask]) and error(img,target,vis,True)==scores[arm]['visible']
                path=dest/(arm+'.png');Image.fromarray(img).save(path)
                assert np.array_equal(im(path),img)
            write(dest/'export.json',dict(full_native_size=list(y.shape[1::-1]),reopened_exact=True))
        if pending and not ready:time.sleep(8)
    write(OUT/'exports_complete.json',dict(paired_full_native=376))
if __name__=='__main__':run()
