"""Repair all38 annotated real originals with frozen automatic and red-only masks."""
import sys,time,shutil,argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
np,torch,Image=core.np,core.torch,core.Image
read,write,sha,rgb,mask=core.read,core.write,core.sha,core.rgb,core.mask
OUT=core.BASE/'annotated_real_repairs_20261118'
PREV=core.BASE/'real_red_fusion_20261118'
DATA=ROOT/'data/work/real_whole_red_20261118/v2/dataset.json'
ARMS=('old_auto','new_auto','red_only')

def prepare():
    OUT.mkdir(exist_ok=True)
    assert read(PREV/'completion.json')['complete']
    prior=read(PREV/'repair_protocol_v2.json');oldcases={c['id']:c for c in prior['cases'] if c['group']=='real'}
    thresholds=read(PREV/'calibration.json')['thresholds'];rows=[];assets={str(DATA):sha(DATA)}
    parent=core.verify_protocol(core.PARENT/'evaluation_protocol.json')
    assert sha(core.PARENT/'evaluation_protocol.json')==prior['parent_protocol_sha256']
    assert sha(prior['adapter_path'])==prior['adapter_sha256']
    for r in read(DATA)['items']:
        cid=('annotated_' if r['id'].startswith('R') else 'real_')+r['id']
        inp=oldcases[cid]['input'] if cid in oldcases else r['source_path']
        assert sha(r['source_path'])==r['source_sha256'] and np.array_equal(rgb(inp),rgb(r['source_path']))
        d=PREV/'detection'/cid;dr=read(d/'record.json')
        assert dr['input_sha256']==sha(inp) and dr['protocol_sha256']==sha(PREV/'protocol_v2.json')
        assert sha(d/'scores.npz')==dr['scores_sha256']
        masks={'old_auto':str(d/'fusion_mask.png'),'new_auto':str(d/'candidate_mask.png'),'red_only':r['paths']['positive_mask']}
        with np.load(d/'scores.npz') as z:
            for arm,key in [('old_auto','fusion'),('new_auto','candidate')]:
                assert sha(masks[arm])==dr[key+'_mask_sha256'] and np.array_equal(mask(masks[arm]),z[key]>=thresholds[key])
        assert sha(masks['red_only'])==r['hashes']['positive_mask']
        assert np.array_equal(mask(masks['red_only']),core.rgb(r['paths']['labels'])[:,:,0]==1)
        assert int(mask(masks['red_only']).sum())==r['positive_pixels']
        cached={}
        if cid in oldcases:
            for arm,key in [('old_auto','fusion'),('new_auto','candidate')]:
                lin=prior['lineage'][cid]['fusion'] if key=='fusion' else None
                op=Path(lin['output']) if lin else PREV/'repair'/cid/'candidate.png'
                rp=Path(lin['record']) if lin else op.with_suffix('.json')
                rec=read(rp)
                assert sha(op)==rec['output_sha256'] and sha(inp)==rec['input_sha256'] and sha(masks[arm])==rec['mask_sha256']
                assert np.array_equal(rgb(op)[~mask(masks[arm])],rgb(inp)[~mask(masks[arm])])
                cached[arm]=dict(output=str(op),sha256=sha(op),record=str(rp),record_sha256=sha(rp),actual_steps=rec['actual_steps'],working_size=rec['working_size'])
        for path in [inp,r['source_path'],r['paths']['labels'],str(d/'record.json'),str(d/'scores.npz'),*masks.values()]:assets[path]=sha(path)
        rows.append(dict(id=r['id'],detection_id=cid,input=inp,source_original=r['source_path'],role=r['role'],size=r['size'],positive_pixels=r['positive_pixels'],masks=masks,cached=cached))
    shared=[Path(core.__file__),ROOT/'src/photo_revival/restoration_inputs.py',ROOT/'scripts/evaluation/evaluate_sdxl_1024_20261111_v3.py']
    p=dict(cases=rows,assets=assets,settings=prior['settings'],adapter_path=prior['adapter_path'],adapter_sha256=prior['adapter_sha256'],thresholds={k:thresholds[k] for k in ('fusion','candidate')},parent_protocol_sha256=sha(core.PARENT/'evaluation_protocol.json'),previous_protocol_sha256=sha(PREV/'repair_protocol_v2.json'),script_sha256=sha(__file__),shared_hashes={str(x):sha(x) for x in shared},scope='User requested repair of annotated real photos. All38 originals: old/new automatic detector masks and exact red-only partial-positive masks, no dilation or tuning. Empty red labels mean no selected region, NOT clean-negative truth. Roles retained; no training or promotion.',visual_plan='All38 whole-photo comparisons and native320 crops maximizing labeled positives, automatic-union, and labeled misses of new detector when nonempty. No clean reference or claimed repair accuracy.',reproduction_probes=['D005','D021'],training=False,production_changed=False)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    write(OUT/'preparation.json',dict(passed=True,photos=len(rows),positive_photos=sum(c['positive_pixels']>0 for c in rows),annotation_pixels=sum(c['positive_pixels'] for c in rows),cached_verified=sum(len(c['cached']) for c in rows)))
    return p,parent

def run():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p,parent=prepare();pipe,emb=core.load(parent,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    ph=sha(OUT/'protocol.json');probes=[]
    for cid in p['reproduction_probes']:
        c=next(c for c in p['cases'] if c['id']==cid)
        out,meta=core.infer(pipe,emb,c,mask(c['masks']['new_auto']),observed)
        assert np.array_equal(out,rgb(c['cached']['new_auto']['output']))
        probes.append(cid)
    write(OUT/'reproduction.json',dict(passed=True,exact_cases=probes))
    start=time.monotonic()
    for i,c in enumerate(p['cases']):
        dest=OUT/'outputs'/c['id'];dest.mkdir(parents=True,exist_ok=True)
        inp=rgb(c['input']);Image.fromarray(inp).save(dest/'original.png')
        for arm in ARMS:
            mp=dest/(arm+'_mask.png');shutil.copyfile(c['masks'][arm],mp);support=mask(mp)
            op=dest/(arm+'.png');rp=dest/(arm+'.json')
            if rp.exists():
                rec=read(rp);assert rec['protocol_sha256']==ph and rec['output_sha256']==sha(op);continue
            reuse=None
            if arm in c['cached']:
                cache=c['cached'][arm];assert sha(cache['output'])==cache['sha256'];shutil.copyfile(cache['output'],op)
                reuse=cache;meta=dict(actual_steps=cache['actual_steps'],working_size=cache['working_size'],original_size=c['size'])
            else:
                for other in ARMS[:ARMS.index(arm)]:
                    if np.array_equal(support,mask(dest/(other+'_mask.png'))):
                        src=dest/(other+'.png');br=read(dest/(other+'.json'));shutil.copyfile(src,op)
                        reuse=dict(output=str(src),sha256=sha(src));meta={k:br[k] for k in ('actual_steps','working_size','original_size')};break
                if reuse is None:
                    out,meta=core.infer(pipe,emb,c,support,observed);Image.fromarray(out).save(op)
            restored=rgb(op);assert restored.shape==inp.shape and np.array_equal(restored[~support],inp[~support])
            changed=np.any(restored!=inp,axis=2)
            write(rp,dict(id=c['id'],arm=arm,protocol_sha256=ph,input_sha256=sha(c['input']),mask_sha256=sha(mp),output_sha256=sha(op),mask_pixels=int(support.sum()),changed_pixels=int(changed.sum()),outside_mask_changed_pixels=0,reuse=reuse,**meta))
        progress=dict(status='running',completed=i+1,total=len(p['cases']),last_id=c['id'],seconds=time.monotonic()-start)
        write(OUT/'progress.json',progress);print(json.dumps(progress),flush=True)
    hook.remove();write(OUT/'inference_complete.json',dict(complete=True,cases=38,outputs=114,protocol_sha256=ph))
    print('ALL38_REPAIRED',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','run']);args=ap.parse_args()
    prepare() if args.stage=='prepare' else run()
