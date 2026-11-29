"""Fresh whole-photo detection and frozen SDXL inference on all 38 originals."""
import sys
import subprocess
from pathlib import Path
from observation_trial_20261118 import ROOT, BASE, im, read, write, sha, np, Image
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
OUT=BASE/'integrated_repair_20261118'
REAL=BASE/'annotated_real_repairs_20261118'


def detect():
    from scripts.evaluation import evaluate_real_red_fusion_20261118 as det
    from transformers import AutoImageProcessor
    t=det.t
    t.old.base.setup()
    p=read(t.OUT/'protocol_v2.json');done=read(t.OUT/'training_complete.json')
    seg,e=t.old.load_teachers(p)
    proc=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    models={}
    for arm in det.ARMS:
        path=p['initialization'] if arm=='fusion' else done['endpoints'][arm]['path']
        assert sha(path)==(p['initialization_sha256'] if arm=='fusion' else done['endpoints'][arm]['sha256'])
        net=t.old.Fusion().cuda().eval().requires_grad_(False)
        net.load_state_dict(det.torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
        models[arm]=net
    thresholds=read(t.OUT/'calibration.json')['thresholds']
    for c in read(REAL/'protocol.json')['cases']:
        d=OUT/'gpu'/c['id'];d.mkdir(parents=True,exist_ok=True)
        scores=det.scores(im(c['input']),seg,e,models,proc)
        for arm,arm_id in [('fusion','old_auto'),('candidate','new_auto')]:
            mask=scores[arm]>=thresholds[arm]
            assert np.array_equal(mask,im(c['masks'][arm_id],'L')>0)
            Image.fromarray(mask.astype('uint8')*255).save(d/(arm_id+'_mask.png'))
    write(OUT/'fresh_masks.json',dict(images=38,masks=76,all_exact=True))


def diffuse():
    from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
    torch=core.torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(REAL/'protocol.json')
    assert sha(p['adapter_path'])==p['adapter_sha256'] and read(OUT/'fresh_masks.json')['all_exact']
    pipe,emb=core.load(core.verify_protocol(core.PARENT/'evaluation_protocol.json'),'new1024')
    observed=[]
    hook=pipe.unet.register_forward_hook(lambda module,args,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    rows=[]
    for c in p['cases']:
        d=OUT/'gpu'/c['id'];dest=d/'old_auto.png'
        hist=REAL/'outputs'/c['id']
        assert np.array_equal(im(c['input']),im(hist/'original.png'))
        if not dest.exists():
            result,meta=core.infer(pipe,emb,c,im(d/'old_auto_mask.png','L')>0,observed)
            assert meta['actual_steps']==read(hist/'old_auto.json')['actual_steps']
            assert np.array_equal(result,im(hist/'old_auto.png'))
            Image.fromarray(result).save(dest)
        assert np.array_equal(im(dest),im(hist/'old_auto.png'))
        rows.append(dict(id=c['id'],exact=True,sha256=sha(dest),steps=read(hist/'old_auto.json')['actual_steps']))
        write(OUT/'fresh_sdxl.json',rows)
        print('SDXL',len(rows),c['id'],flush=True)
    hook.remove()


if __name__=='__main__':
    if len(sys.argv)==1:
        for step in ('detect','diffuse'):
            subprocess.run([sys.executable,'-X','utf8',__file__,step],check=True)
    else:
        {'detect':detect,'diffuse':diffuse}[sys.argv[1]]()
