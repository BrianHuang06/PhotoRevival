"""Prepare source-disjoint training repairs with the frozen 1024-pixel SDXL expert."""
from pathlib import Path
import hashlib
import sys
from observation_trial_20261118 import ROOT, BASE, cases, read, write, sha, im

OUT = BASE/'local_selector_20261118'
CACHE = Path('D:/PhotoRevivalData/experiments/local_selector_20261118')
PARENT = BASE/'all_textures1024_20261112/evaluation_protocol.json'


def prepare():
    all_rows = read('D:/PhotoRevivalData/datasets/all_textures1024_20261112/train.json')
    evaluation = [c for group in ('original','expanded','stress') for c in cases(group)]
    sources = {c['source'] for c in evaluation}
    excluded = {sha(p) for p in {str(c['target']) for c in evaluation}}
    excluded.update(sha(c['input']) for c in cases('real'))
    chosen = []
    donors = set()
    for tone in ('light','dark'):
        for mask in ('full_coverage_condition','automatic'):
            pool = [r for r in all_rows if r.get('kind')=='degraded' and r.get('tone')==tone and r.get('full_coverage_condition_pixels',0)>=128]
            pool.sort(key=lambda r:hashlib.sha256((mask+'|'+r['id']).encode()).digest())
            count = 0
            for r in pool:
                if r['source'] in sources or r['hashes']['target'] in excluded or r['texture'] in donors:
                    continue
                assert r['split']=='train' and r['hashes']['target']==sha(r['target'])
                relevant = ('input','target','trusted_reference','alpha','full_coverage_condition')
                entry = {k:r[k] for k in relevant}
                entry.update({k:r[k] for k in ('id','source','tone','texture','dataset_id')})
                mask_path = r[mask] if mask!='automatic' else str(CACHE/(r['id']+'_fusion_mask.png'))
                entry.update(mask=mask_path,mask_kind=mask,hashes={k:r['hashes'][k] for k in relevant})
                chosen.append(entry)
                sources.add(r['source']);excluded.add(r['hashes']['target']);donors.add(r['texture'])
                count+=1
                if count==10:
                    break
            assert count==10
    return chosen


def detect(chosen):
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
    from scripts.evaluation import run_thin_expansion_20261116 as det
    import numpy as np
    p=read(det.OUT/'protocol.json')
    assert sha(p['model_endpoint'])==p['model_endpoint_sha256']
    det.tr.base.setup()
    dp=p['teacher_protocol']
    seg,e=det.tr.load_teachers(dp)
    proc=det.AutoImageProcessor.from_pretrained(dp['source']['path'],local_files_only=True)
    model=det.tr.Fusion().cuda().eval().requires_grad_(False)
    model.load_state_dict(det.torch.load(p['model_endpoint'],map_location='cpu',weights_only=True)['state_dict'])
    def predict(c):
        return det.scores(im(c['input']),seg,e,model,proc)['fusion']>=p['thresholds']['fusion']
    probe=next(cases('expanded'))
    assert np.array_equal(predict(probe),im(probe['mask'],'L')>0)
    for c in chosen:
        if c['mask_kind']=='automatic':
            det.Image.fromarray(predict(c).astype('uint8')*255).save(c['mask'])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    chosen=prepare()
    if '--detector' in sys.argv:
        detect(chosen)
        return
    import subprocess
    subprocess.run([sys.executable,__file__,'--detector'],check=True)
    for c in chosen:
        c['hashes']['mask']=sha(c['mask'])
    protocol=dict(cases=chosen,sdxl_cfg=1,long_side=1024,strength=.95,steps=28,seed=42,
                  tile_size=32,hidden=[32,16],epochs=60,batch=256,lr=.002,
                  selector='binary per nonoverlapping 32px block at image origin, logit > 0 takes SDXL; no smoothing',
                  loss='gain-weighted binary cross entropy; case-balanced trusted visible and normal pixel support',
                  precision='CUDA BF16 selector forward, FP32 master and optimizer/loss; frozen SDXL BF16, VAE FP32',
                  controls=['inverse','SDXL','opacity-weighted prior','32px visible oracle'],
                  evaluation=['original250','expanded96','identity24','stress6','real38x2'],
                  generator_sha256=sha(__file__),sdxl_protocol_sha256=sha(PARENT))
    lock=OUT/'protocol.json'
    if lock.exists():
        assert read(lock)==protocol
    else:
        write(lock,protocol)
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
    from scripts.evaluation.repair_eomt_full_cfg1_20261115 import load,infer
    from PIL import Image
    import torch
    import numpy as np
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pipe,emb=load(read(PARENT),'new1024')
    observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    probe=next(cases('stress'))
    output,_=infer(pipe,emb,probe,im(probe['mask'],'L')>0,observed)
    assert np.array_equal(output,im(probe['base']))
    write(OUT/'reproduction.json',dict(id=probe['id'],passed=True,sha256=sha(probe['base'])))
    for i,r in enumerate(chosen):
        p=CACHE/(r['id']+'.png')
        rec=p.with_suffix('.json')
        if rec.exists():
            old=read(rec)
            assert sha(p)==old['sha256'] and old['protocol']==sha(lock)
            continue
        for key,digest in r['hashes'].items():
            assert sha(r[key])==digest
        result,meta=infer(pipe,emb,r,im(r['mask'],'L')>0,observed)
        assert meta['actual_steps']==(28 if (im(r['mask'],'L')>0).any() else 0)
        Image.fromarray(result).save(p)
        write(rec,dict(sha256=sha(p),protocol=sha(lock),**meta))
        print(i+1,r['id'],flush=True)
    hook.remove()


if __name__=='__main__':
    main()
