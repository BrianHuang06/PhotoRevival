"""Matched full378 repairs for both continuation arms, frozen original fusion comparator."""
import sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
torch,np,Image=core.torch,core.np,core.Image
read,write,sha,arr,mask=core.read,core.write,core.sha,core.rgb,core.mask
OUT=core.BASE/'real_red_fusion_20261118';PRIOR=core.BASE/'fusion_repair_cfg1_20261116';EXPAND=core.BASE/'thin_expansion_20261116/v2'
ARMS=('fusion','control','candidate')

def prepare():
    assert read(OUT/'detection_complete.json')['passed']
    dp=read(OUT/'protocol_v2.json');assert sha(ROOT/'scripts/training/train_real_red_fusion_20261118.py')==dp['train_script_sha256'];old=read(PRIOR/'protocol.json');expanded=read(EXPAND/'protocol.json')
    assert old['settings']==expanded['settings'] and old['adapter_sha256']==expanded['adapter_sha256']==sha(old['adapter_path'])
    parent=core.verify_protocol(core.PARENT/'evaluation_protocol.json')
    assert sha(core.PARENT/'evaluation_protocol.json')==old['parent_protocol_sha256']==expanded['repair_parent_sha256']
    seq=[dict(c,scope='original') for c in old['cases']]+[dict(c,scope='expanded') for c in expanded['cases']];assert len(seq)==378
    assets={};lineage={};thresholds=read(OUT/'calibration.json')['thresholds']
    for c in seq:
        for k in ('input','target','mask','visible','effective','effective_damage','alpha_support','support','trusted_reference'):
            if k in c:assets[c[k]]=sha(c[k])
        bd=PRIOR/c['id'] if c['scope']=='original' else EXPAND/'new'/c['id'];bp=PRIOR/'protocol.json' if c['scope']=='original' else EXPAND/'protocol.json'
        det=OUT/'detection'/c['id'];dr=read(det/'record.json')
        assert dr['protocol_sha256']==sha(OUT/'protocol_v2.json') and dr['input_sha256']==sha(c['input']) and dr['scores_sha256']==sha(det/'scores.npz')
        lin={}
        with np.load(det/'scores.npz') as z:
            for arm in ARMS:
                mp=det/(arm+'_mask.png');assert sha(mp)==dr[arm+'_mask_sha256'] and np.array_equal(z[arm]>=thresholds[arm],mask(mp))
                lin[arm]=dict(mask=str(mp),mask_sha256=sha(mp))
        rec=read(bd/'fusion.json');mp=bd/'fusion_mask.png';op=bd/'fusion.png'
        assert rec['protocol_sha256']==sha(bp) and rec['input_sha256']==sha(c['input']) and rec['mask_sha256']==sha(mp) and rec['output_sha256']==sha(op)
        assert np.array_equal(mask(mp),mask(lin['fusion']['mask']))
        x=arr(c['input']);o=arr(op);m=mask(mp);assert np.array_equal(x[~m],o[~m])
        lin['fusion'].update(output=str(op),output_sha256=sha(op),record=str(bd/'fusion.json'),record_sha256=sha(bd/'fusion.json'),protocol=str(bp),protocol_sha256=sha(bp))
        lineage[c['id']]=lin
    shared=[Path(core.__file__),ROOT/'scripts/evaluation/evaluate_sdxl_1024_20261111_v3.py',ROOT/'scripts/evaluation/evaluate_all_textures_20261112.py',ROOT/'src/photo_revival/restoration_inputs.py',ROOT/'scripts/evaluation/analyze_context_fusion_20261116.py',ROOT/'scripts/evaluation/analyze_thin_expansion_20261116_v2.py',ROOT/'scripts/evaluation/analyze_thin_expansion_20261116.py']
    p=dict(cases=seq,assets=assets,lineage=lineage,settings=old['settings'],adapter_path=old['adapter_path'],adapter_sha256=old['adapter_sha256'],parent_protocol_sha256=sha(core.PARENT/'evaluation_protocol.json'),detector_protocol_sha256=sha(OUT/'protocol_v2.json'),calibration_sha256=sha(OUT/'calibration.json'),thresholds=thresholds,script_sha256=sha(__file__),analysis_script_sha256=sha(ROOT/'scripts/evaluation/analyze_real_red_fusion_20261118_v2.py'),shared_hashes={str(x):sha(x) for x in shared},calibration_sources=dp['calibration_sources'],assessment_sources=dp['assessment_sources'],statistics=dp['statistics'],visual_plan=dp['visual_selection'],repair_training=False,production_changed=False)
    if (OUT/'repair_protocol_v2.json').exists():assert read(OUT/'repair_protocol_v2.json')==p
    else:write(OUT/'repair_protocol_v2.json',p)
    write(OUT/'repair_preparation.json',dict(passed=True,cases=378,arms=2,baseline_outputs_verified=378,automatic_masks_verified=1134,gt_used_for_inference=False))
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
        d=OUT/'repair'/c['id'];d.mkdir(parents=True,exist_ok=True);lin=p['lineage'][c['id']]
        for arm in ('control','candidate'):
            rp=d/(arm+'.json');op=d/(arm+'.png')
            if rp.exists():
                rec=read(rp);assert rec['protocol_sha256']==sha(OUT/'repair_protocol_v2.json') and rec['output_sha256']==sha(op);continue
            support=mask(lin[arm]['mask']);assert sha(lin[arm]['mask'])==lin[arm]['mask_sha256']
            reuse=None;source=None;br=None
            if np.array_equal(support,mask(lin['fusion']['mask'])):reuse='fusion';source=lin['fusion']['output'];br=read(lin['fusion']['record'])
            elif arm=='candidate' and np.array_equal(support,mask(lin['control']['mask'])):reuse='control';source=str(d/'control.png');br=read(d/'control.json')
            if reuse:
                shutil.copyfile(source,op);meta={k:br[k] for k in ('working_size','original_size','actual_steps')}
            else:
                out,meta=core.infer(pipe,emb,c,support,observed);Image.fromarray(out).save(op)
            write(rp,dict(id=c['id'],arm=arm,protocol_sha256=sha(OUT/'repair_protocol_v2.json'),input_sha256=sha(c['input']),mask_sha256=sha(lin[arm]['mask']),output_sha256=sha(op),reused_from=reuse,reused_path=source,reused_sha256=sha(source) if source else None,**meta))
        if (i+1)%3==0:
            progress=dict(stage='repair',completed_cases=i+1,total_cases=378,completed_outputs=2*(i+1),seconds=time.monotonic()-start,last_case=c['id']);write(OUT/'repair_progress.json',progress);print(core.json.dumps(progress),flush=True)
    hook.remove();write(OUT/'repair_complete.json',dict(inference_complete=True,cases=378,outputs=756,analysis_pending=True))
    print('REPAIRS_COMPLETE',flush=True)

if __name__=='__main__':main()
