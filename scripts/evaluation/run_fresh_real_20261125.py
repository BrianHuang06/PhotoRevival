"""Frozen detector, diffusion and blinded presentation in separate processes."""
import sys,secrets
from fresh_real_20261125 import OUT,ROOT,BASE,im,read,write,sha,np,cv2,Image,ImageDraw
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

def cases():
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for r in read(OUT/'protocol.json')['cases']:
        assert sha(r['input'])==r['sha256']
        yield r

def detect():
    from scripts.evaluation import evaluate_real_red_fusion_20261118 as det
    from transformers import AutoImageProcessor
    t=det.t;t.old.base.setup()
    p=read(t.OUT/'protocol_v2.json');seg,e=t.old.load_teachers(p)
    processor=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    net=t.old.Fusion().cuda().eval().requires_grad_(False)
    assert sha(p['initialization'])==p['initialization_sha256']
    net.load_state_dict(t.torch.load(p['initialization'],map_location='cpu',weights_only=True)['state_dict'])
    thresholds=read(t.OUT/'calibration.json')['thresholds']
    # Prior evaluator emits three fusion channels and the standalone SegFormer.
    models=dict.fromkeys(det.ARMS,net)
    known=read(BASE/'annotated_real_repairs_20261118/protocol.json')['cases'][0]
    for r in [known,*cases()]:
        scores=det.scores(im(r['input']),seg,e,models,processor)
        if r is known:
            assert np.array_equal(scores['fusion']>=thresholds['fusion'],im(known['masks']['old_auto'],'L')>0)
            continue
        d=OUT/r['id'];d.mkdir(exist_ok=True)
        for k in ['fusion','current']:
            Image.fromarray((scores[k]>=thresholds[k]).astype('uint8')*255).save(d/(k+'_mask.png'))

def restore():
    from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
    from local_selector_20261118 import Selector
    from selector_transition_20261118 import transitions,blend
    torch=core.torch;torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipe,emb=core.load(core.verify_protocol(core.PARENT/'evaluation_protocol.json'),'new1024')
    observed=[];hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    selector=Selector()
    for r in cases():
        d=OUT/r['id'];a=im(r['input'])
        for k in ['current','fusion']:
            fp=d/(k+'.png');m=im(d/(k+'_mask.png'),'L')>0
            if fp.exists():
                rec=read(fp.with_suffix('.json'));assert sha(fp)==rec['hash'] and rec['mask']==sha(d/(k+'_mask.png'));continue
            result,meta=core.infer(pipe,emb,r,m,observed)
            if k=='fusion':
                _,route,inv,_,_=selector.apply(a,m,result)
                result=blend(inv,result,m,transitions(m,route,result)[0])
            assert np.array_equal(a[~m],result[~m])
            Image.fromarray(result).save(fp)
            write(fp.with_suffix('.json'),dict(hash=sha(fp),mask=sha(d/(k+'_mask.png')),selected=int(m.sum()),changed=int(np.any(a!=result,axis=2).sum()),**meta))
        print(r['id'],flush=True)
    hook.remove()

def boards(partial=False):
    path=OUT/'key.json'
    if not path.exists():
        key={}
        for r in cases():
            arms=['current','fusion'];secrets.SystemRandom().shuffle(arms);key[r['id']]=arms
        with path.open('x',encoding='utf8') as f:
            import json
            json.dump(key,f)
    key=read(path);panels=[];full=[]
    for j,r in enumerate(cases()):
        d=OUT/r['id'];arms=key[r['id']]
        if partial and not (d/'fusion.json').exists():break
        pics=[im(r['input'])]+[im(d/(k+'.png')) for k in arms]
        h,w=pics[0].shape[:2];k=min(168,h,w)
        disagreement=np.max(np.stack([np.abs(a.astype('int16')-pics[0]).mean(2) for a in pics[1:]]),axis=0)
        y,x=np.unravel_index(cv2.boxFilter(disagreement.astype('float32'),-1,(k,k)).argmax(),(h,w))
        f=Image.new('RGB',(3*230,226),'white');pen=ImageDraw.Draw(f)
        for ix,a in enumerate(pics):
            p=Image.fromarray(a);p.thumbnail((228,204));f.paste(p,(ix*230,20));pen.text((ix*230,1),str(j+1)+' '+['Original','A','B'][ix],fill='black')
        full.append(f);p=Image.new('RGB',(6*k,19+k),'white');pen=ImageDraw.Draw(p)
        for l,(cx,cy) in enumerate([(r['focus'][0]*w,r['focus'][1]*h),(x,y)]):
            xx=int(np.clip(cx-k//2,0,w-k));yy=int(np.clip(cy-k//2,0,h-k))
            for ix,a in enumerate(pics):
                pos=(3*l+ix)*k;p.paste(Image.fromarray(a[yy:yy+k,xx:xx+k]),(pos,19))
                pen.text((pos,1),f"{j+1} "+['Orig','A','B'][ix]+(' focus' if l==0 else ' edits'),fill='black')
        panels.append(p)
    if not partial:assert len(panels)==len(key)
    for name,allp in [('blind',panels),('whole',full)]:
        for k in range(0,len(allp),5):
            parts=allp[k:k+5];w,h=parts[0].size;b=Image.new('RGB',(w,len(parts)*h),'white')
            for i,p in enumerate(parts):b.paste(p,(0,i*h))
            b.save(OUT/f'{name}_{k}.png')

if __name__=='__main__':{'detect':detect,'restore':restore,'boards':boards,'preview':lambda:boards(True)}[sys.argv[1]]()
