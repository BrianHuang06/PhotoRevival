"""All250+8real calibrated automatic fusion masks -> frozen SDXL CFG1/1024."""
import sys,time,gc,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
np,torch,Image=core.np,core.torch,core.Image
read,write,sha,rgb,mask,measure=core.read,core.write,core.sha,core.rgb,core.mask,core.measure
BASE=core.BASE;OUT=BASE/'fusion_repair_cfg1_20261116';DET=BASE/'detector_fusion_20261116';OLD=core.OUT
ARMS=('current','eomt','fusion')

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    old=read(OLD/'protocol.json');assert read(OLD/'completion.json')['completed']
    parent=core.verify_protocol(core.PARENT/'evaluation_protocol.json')
    assert sha(core.PARENT/'evaluation_protocol.json')==old['parent_protocol_sha256']
    assert sha(old['adapter_path'])==old['adapter_sha256'] and read(DET/'evaluation_verification.json')['passed']
    dp=read(DET/'protocol_v2.json');cal=read(DET/'calibration.json');training=read(DET/'training_complete.json')
    assert sha(training['endpoint'])==training['endpoint_sha256']
    for path,h in old['assets'].items():assert sha(path)==h
    lineage={}
    for c in old['cases']:
        d=DET/'evaluation_v4'/c['id'];dr=read(d/'record.json');assert dr['protocol_sha256']==sha(DET/'protocol_v2.json') and dr['input_sha256']==sha(c['input'])
        assert sha(d/'score.npz')==dr['score_sha256'] and sha(d/'fusion.png')==dr['fusion_mask_sha256']
        with np.load(d/'score.npz') as z:assert np.array_equal(z['score']>=cal['threshold'],mask(d/'fusion.png'))
        lin=dict(fusion_mask=str(d/'fusion.png'),fusion_mask_sha256=sha(d/'fusion.png'),detector_record=str(d/'record.json'),detector_record_sha256=sha(d/'record.json'))
        for arm,oa in [('current','old'),('eomt','new')]:
            od=OLD/c['id'];rec=read(od/(oa+'.json'))
            assert rec['protocol_sha256']==sha(OLD/'protocol.json') and rec['input_sha256']==sha(c['input'])
            assert rec['mask_sha256']==sha(od/(oa+'_mask.png')) and rec['output_sha256']==sha(od/(oa+'.png'))
            assert rec['actual_steps'] in (0,28) and max(rec['working_size'])==1024
            lin[arm]=dict(output=str(od/(oa+'.png')),output_sha256=rec['output_sha256'],mask=str(od/(oa+'_mask.png')),mask_sha256=rec['mask_sha256'],record=str(od/(oa+'.json')),record_sha256=sha(od/(oa+'.json')))
        lineage[c['id']]=lin
    p=dict(script_sha256=sha(__file__),analysis_script_sha256=sha(ROOT/'scripts/evaluation/analyze_fusion_repair_20261116.py'),
        detector_protocol_sha256=sha(DET/'protocol_v2.json'),detector_evaluation_amendment_sha256=sha(DET/'evaluation_amendment_v4.json'),detector_endpoint_sha256=training['endpoint_sha256'],calibration_sha256=sha(DET/'calibration.json'),threshold=cal['threshold'],
        baseline_protocol_sha256=sha(OLD/'protocol.json'),baseline_completion_sha256=sha(OLD/'completion.json'),parent_protocol_sha256=old['parent_protocol_sha256'],
        adapter_path=old['adapter_path'],adapter_sha256=old['adapter_sha256'],settings=old['settings'],cases=old['cases'],assets=old['assets'],lineage=lineage,
        calibration_sources=dp['calibration_sources'],assessment_sources=dp['assessment_sources'],reproduction_probes=old['reproduction_probes'],
        shared_code_hashes={**old['shared_code_hashes'],str(Path(core.__file__)):sha(core.__file__)},
        scope='User authorizes all250+8real fusion repair vs both frozen originals.258 candidate automatic masks,516 verified prior comparator repairs.2 exact current baseline reproduction probes. Same SDXL LoRA/CFG1/1024/.95/28steps/seed42;no repair training or mask edits.',
        statistics=dp['repair_statistics'],visual_plan=old['visual_plan'],training=False,production_changed=False)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    ph=sha(OUT/'protocol.json')
    for c in p['cases']:
        d=OUT/c['id'];d.mkdir(exist_ok=True);lin=lineage[c['id']]
        if not (d/'fusion_mask.png').exists():shutil.copyfile(lin['fusion_mask'],d/'fusion_mask.png')
        assert sha(d/'fusion_mask.png')==lin['fusion_mask_sha256']
        for arm in ('current','eomt'):
            for key,name in [('output',arm+'.png'),('mask',arm+'_mask.png')]:
                if not (d/name).exists():shutil.copyfile(lin[arm][key],d/name)
                assert sha(d/name)==lin[arm][key+'_sha256']
            rec=read(lin[arm]['record'])
            if not (d/(arm+'.json')).exists():write(d/(arm+'.json'),dict(rec,arm=arm,protocol_sha256=ph,reused=True,lineage=lin[arm]))
    write(OUT/'preparation.json',dict(passed=True,cases=258,baseline_outputs_verified=516,automatic_masks_verified=258,gt_used_for_inference=False))
    return p,parent

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p,parent=prepare();pipe,emb=core.load(parent,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    for cid in p['reproduction_probes']:
        d=OUT/'reproduction'/cid;d.mkdir(parents=True,exist_ok=True);c=next(c for c in p['cases'] if c['id']==cid)
        if (d/'record.json').exists():
            rec=read(d/'record.json');assert rec['passed'] and rec['protocol_sha256']==sha(OUT/'protocol.json') and rec['output_sha256']==sha(d/'output.png');continue
        final,meta=core.infer(pipe,emb,c,mask(OUT/cid/'current_mask.png'),observed);Image.fromarray(final).save(d/'output.png')
        passed=np.array_equal(final,rgb(OUT/cid/'current.png'))
        write(d/'record.json',dict(passed=passed,protocol_sha256=sha(OUT/'protocol.json'),output_sha256=sha(d/'output.png'),max_abs_error=int(np.abs(final.astype('int16')-rgb(OUT/cid/'current.png').astype('int16')).max()),**meta))
        assert passed,'Baseline differs; stop before fusion repairs';print('REPRODUCTION_PASSED',cid,flush=True)
    start=time.monotonic()
    for i,c in enumerate(p['cases']):
        d=OUT/c['id'];rp=d/'fusion.json'
        if rp.exists():
            rec=read(rp);assert rec['protocol_sha256']==sha(OUT/'protocol.json') and rec['output_sha256']==sha(d/'fusion.png');continue
        t=time.monotonic();final,meta=core.infer(pipe,emb,c,mask(d/'fusion_mask.png'),observed);Image.fromarray(final).save(d/'fusion.png')
        write(rp,dict(id=c['id'],arm='fusion',protocol_sha256=sha(OUT/'protocol.json'),input_sha256=sha(c['input']),mask_sha256=sha(d/'fusion_mask.png'),output_sha256=sha(d/'fusion.png'),reused=False,seconds=time.monotonic()-t,metrics=measure(final,c),**meta))
        progress=dict(completed=i+1,total=258,status='running',case=c['id'],seconds=time.monotonic()-start,last_case_seconds=time.monotonic()-t);write(OUT/'execution.json',progress);print(core.json.dumps(progress),flush=True)
    hook.remove();del pipe,emb;gc.collect();torch.cuda.empty_cache()
    write(OUT/'execution.json',dict(completed=258,total=258,status='inference_complete_pending_analysis'))
    print('ALL_FUSION_REPAIRS_COMPLETE',flush=True)

if __name__=='__main__':main()
