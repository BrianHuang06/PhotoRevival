"""SDXL-only process;378 matched candidate repairs and verified cached baselines."""
import sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
torch,np,Image=core.torch,core.np,core.Image
read,write,sha,arr,mask=core.read,core.write,core.sha,core.rgb,core.mask
OUT=core.BASE/'context_fusion_20261116';PRIOR=core.BASE/'fusion_repair_cfg1_20261116';EXPAND=core.BASE/'thin_expansion_20261116/v2'
ARMS=('current','eomt','fusion','candidate')

def prepare():
    assert read(OUT/'detection_complete.json')['passed']
    dp=read(OUT/'protocol_v2.json');old=read(PRIOR/'protocol.json');expanded=read(EXPAND/'protocol.json')
    assert old['settings']==expanded['settings'] and old['adapter_sha256']==expanded['adapter_sha256']==sha(old['adapter_path'])
    parent=core.verify_protocol(core.PARENT/'evaluation_protocol.json')
    assert sha(core.PARENT/'evaluation_protocol.json')==old['parent_protocol_sha256']==expanded['repair_parent_sha256']
    seq=[dict(c,scope='original') for c in old['cases']]+[dict(c,scope='expanded') for c in expanded['cases']];assert len(seq)==378
    assets={};lineage={};threshold=read(OUT/'calibration.json')['threshold']
    for c in seq:
        for k in ('input','target','mask','visible','effective','effective_damage','alpha_support','support','trusted_reference'):
            if k in c:assets[c[k]]=sha(c[k])
        bd=PRIOR/c['id'] if c['scope']=='original' else EXPAND/'new'/c['id']
        bp=PRIOR/'protocol.json' if c['scope']=='original' else EXPAND/'protocol.json'
        det=OUT/'detection'/c['id'];dr=read(det/'record.json')
        assert dr['protocol_sha256']==sha(OUT/'protocol_v2.json') and dr['input_sha256']==sha(c['input']) and dr['scores_sha256']==sha(det/'scores.npz') and dr['candidate_mask_sha256']==sha(det/'candidate_mask.png')
        with np.load(det/'scores.npz') as z:assert np.array_equal(z['candidate']>=threshold,mask(det/'candidate_mask.png'))
        lin=dict(candidate_mask=str(det/'candidate_mask.png'),candidate_mask_sha256=sha(det/'candidate_mask.png'),detection_record=str(det/'record.json'),detection_record_sha256=sha(det/'record.json'))
        for a in ARMS[:-1]:
            rec=read(bd/(a+'.json'));mp=bd/(a+'_mask.png');op=bd/(a+'.png')
            assert rec['protocol_sha256']==sha(bp) and rec['input_sha256']==sha(c['input']) and rec['mask_sha256']==sha(mp) and rec['output_sha256']==sha(op)
            assert rec['actual_steps'] in (0,28) and max(rec['working_size'])==1024
            x=arr(c['input']);o=arr(op);m=mask(mp);assert np.array_equal(x[~m],o[~m])
            lin[a]=dict(output=str(op),output_sha256=sha(op),mask=str(mp),mask_sha256=sha(mp),record=str(bd/(a+'.json')),record_sha256=sha(bd/(a+'.json')),protocol=str(bp),protocol_sha256=sha(bp))
        lineage[c['id']]=lin
    p=dict(cases=seq,assets=assets,lineage=lineage,settings=old['settings'],adapter_path=old['adapter_path'],adapter_sha256=old['adapter_sha256'],parent_protocol_sha256=sha(core.PARENT/'evaluation_protocol.json'),
        detector_protocol_sha256=sha(OUT/'protocol_v2.json'),calibration_sha256=sha(OUT/'calibration.json'),threshold=threshold,
        script_sha256=sha(__file__),analysis_script_sha256=sha(ROOT/'scripts/evaluation/analyze_context_fusion_20261116.py'),
        shared_hashes={**old['shared_code_hashes'],str(Path(core.__file__)):sha(core.__file__),str(EXPAND/'morphology_inventory.json'):sha(EXPAND/'morphology_inventory.json')},
        calibration_sources=dp['calibration_sources'],assessment_sources=dp['assessment_sources'],statistics=dp['statistics'],visual_plan=dp['visual_selection'],repair_training=False,production_changed=False)
    if (OUT/'repair_protocol.json').exists():assert read(OUT/'repair_protocol.json')==p
    else:write(OUT/'repair_protocol.json',p)
    write(OUT/'repair_preparation.json',dict(passed=True,cases=378,baseline_outputs_verified=1134,automatic_masks_verified=378,gt_used_for_inference=False))
    return p,parent

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p,parent=prepare();pipe,emb=core.load(parent,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    for cid in ('material_tex037_v00_light','material_tex056_v00_dark'):
        c=next(c for c in p['cases'] if c['id']==cid);lin=p['lineage'][cid]['fusion'];out,meta=core.infer(pipe,emb,c,mask(lin['mask']),observed)
        assert np.array_equal(out,arr(lin['output']))
    write(OUT/'repair_reproduction.json',dict(passed=True,probes=2,exact=True))
    start=time.monotonic()
    for i,c in enumerate(p['cases']):
        d=OUT/'repair'/c['id'];d.mkdir(parents=True,exist_ok=True);rp=d/'candidate.json';lin=p['lineage'][c['id']]
        if rp.exists():
            rec=read(rp);assert rec['protocol_sha256']==sha(OUT/'repair_protocol.json') and rec['output_sha256']==sha(d/'candidate.png');continue
        support=mask(lin['candidate_mask']);assert sha(lin['candidate_mask'])==lin['candidate_mask_sha256']
        reuse=next((a for a in ('fusion','current','eomt') if np.array_equal(support,mask(lin[a]['mask']))),None)
        if reuse:
            br=read(lin[reuse]['record']);shutil.copyfile(lin[reuse]['output'],d/'candidate.png');meta={k:br[k] for k in ('working_size','original_size','actual_steps')}
            original=Image.fromarray(arr(c['input']));work,fitted=core.geometry.prepare_working_image(original,1024)
            wm=core.geometry.mask_to_working(Image.fromarray(support.astype('uint8')*255),fitted,work.size)
            assert meta['working_size']==list(work.size) and meta['original_size']==list(original.size)
            meta.update(working_selected_pixels=int((np.asarray(wm)>0).sum()),original_selected_pixels=int(support.sum()))
        else:
            out,meta=core.infer(pipe,emb,c,support,observed);Image.fromarray(out).save(d/'candidate.png')
        write(rp,dict(id=c['id'],protocol_sha256=sha(OUT/'repair_protocol.json'),input_sha256=sha(c['input']),mask_sha256=sha(lin['candidate_mask']),output_sha256=sha(d/'candidate.png'),reused_from=reuse,reuse_lineage=lin[reuse] if reuse else None,**meta))
        if (i+1)%6==0:
            r=dict(stage='repair',completed=i+1,total=378,seconds=time.monotonic()-start,last_case=c['id']);write(OUT/'repair_progress.json',r);print(core.json.dumps(r),flush=True)
    hook.remove();write(OUT/'repair_complete.json',dict(inference_complete=True,cases=378,analysis_pending=True))
    print('CONTEXT_REPAIRS_COMPLETE',flush=True)

if __name__=='__main__':main()
