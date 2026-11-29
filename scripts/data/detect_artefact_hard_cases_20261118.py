"""Apply the matched historical thresholds to native whole sources, without updates."""
from mine_wide_failures_20261118 import AUD, REPAIR, ROOT, read, sha, mask, np, Image, write
from propose_artefact_wide_20261118 import PROTOCOL
import sys
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import evaluate_real_red_fusion_20261118 as det
from transformers import AutoImageProcessor

IDS='AF010 AF028 AF029 AF059 AF068 AF071 AF076 AF082 AF101 AF104 AF110 AF111 AF108'.split()

def run():
    t=det.t;t.old.base.setup()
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
    train={r['review_id']:r for r in read(PROTOCOL)['train']}
    for cid in ['D038',*IDS]:
        src=REPAIR/'outputs/D038/original.png' if cid=='D038' else ROOT/train[cid]['image']
        h=sha(src)
        if cid!='D038':assert h==train[cid]['image_sha256']
        out=AUD/'masks'/cid;out.mkdir(parents=True,exist_ok=True)
        sc=det.scores(np.array(Image.open(src).convert('RGB')),seg,e,models,proc)
        log={}
        for arm,tag in [('fusion','old_auto'),('candidate','new_auto')]:
            m=sc[arm]>=thresholds[arm]
            if cid=='D038':assert np.array_equal(m,mask(REPAIR/'outputs/D038'/(tag+'_mask.png')))
            path=out/(tag+'_mask.png');Image.fromarray(m.astype('uint8')*255).save(path)
            log[tag]=sha(path)
        write(out/'record.json',dict(source_sha256=h,thresholds=thresholds,mask_sha256=log))
        print(cid,flush=True)

if __name__=='__main__':run()
