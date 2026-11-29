"""Frozen three-detector expanded fine-mark evaluation and matched SDXL repairs."""
import sys,time,gc,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p as data
from scripts.training import train_detector_fusion_20261116_v2 as tr
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as repair
from scripts.evaluation.evaluate_detector_fusion_20261116_v4 import positions
from transformers import AutoImageProcessor
OUT=data.OUT;read,write,sha,arr,mask=data.read,data.write,data.sha,data.arr,data.mask
torch,np,Image=tr.torch,tr.np,repair.Image
ARMS=data.ARMS
def freeze():
    cases=read(OUT/'cases.json');assets=read(OUT/'assets.json');assert len(cases)==120
    for path,h in assets.items():assert sha(path)==h
    # Separate recomposition implementation uses integer alpha units and source donor.
    for c in cases:
        clean=arr(c['target']);a=arr(c['alpha'],'L');donor=arr(c['donor_alpha'],'L');trust=mask(c['trusted_reference']);expected_alpha=np.rint(donor.astype('float64')*c['factor']).astype('uint8');expected_alpha[~trust]=0
        assert np.array_equal(a,expected_alpha)
        expected=np.rint((clean.astype('float64')*(255-a[...,None])+c['color']*a.astype('float64')[...,None])/255).astype('uint8')
        assert np.array_equal(expected,arr(c['input']))
        diff=np.abs(expected.astype('int16')-clean.astype('int16')).max(2)
        assert np.array_equal((diff>=24)&trust,mask(c['visible'])) and np.array_equal((diff>2)&trust,mask(c['effective'])) and np.array_equal(a>0,mask(c['support']))
    dp=tr.verify();rp=read(data.REP/'protocol.json');tp=read(tr.OUT/'training_complete.json');assert sha(tp['endpoint'])==tp['endpoint_sha256']
    assert sha(rp['adapter_path'])==rp['adapter_sha256']
    thresholds=dict(current=read(tr.CONFIG)['threshold'],eomt=read(tr.EOMT/'calibration.json')['threshold'],fusion=read(tr.OUT/'calibration.json')['threshold'])
    files=[Path(__file__),ROOT/'scripts/evaluation/prepare_thin_expansion_20261116.py',ROOT/'scripts/evaluation/prepare_thin_expansion_20261116_v2.py',ROOT/'scripts/evaluation/build_thin_expansion_20261116.py',Path(tr.__file__),Path(repair.__file__),ROOT/'scripts/evaluation/evaluate_detector_fusion_20261116_v4.py',OUT/'cases.json',OUT/'assets.json',OUT/'plan.json',OUT/'pre_inference_review.json',OUT/'source_audit.json',OUT/'morphology_inventory.json',data.REP/'protocol.json',tr.OUT/'protocol_v2.json']
    protocol=dict(cases=cases,assets=assets,thresholds=thresholds,model_endpoint=tp['endpoint'],model_endpoint_sha256=tp['endpoint_sha256'],teacher_protocol=dp,repair_parent=str(repair.PARENT/'evaluation_protocol.json'),repair_parent_sha256=sha(repair.PARENT/'evaluation_protocol.json'),adapter_path=rp['adapter_path'],adapter_sha256=rp['adapter_sha256'],settings=rp['settings'],shared_hashes={**rp['shared_code_hashes'],**{str(f):sha(f) for f in files}},independent_recomposition=True,training=False,threshold_tuning=False,production_changed=False,statistics=read(OUT/'plan.json')['statistics'],visual_plan=read(OUT/'plan.json')['visual_plan'])
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:write(OUT/'protocol.json',protocol)
    return protocol
def verify():
    p=read(OUT/'protocol.json')
    for path,h in p['shared_hashes'].items():assert sha(path)==h,path
    for path,h in p['assets'].items():assert sha(path)==h,path
    assert sha(p['model_endpoint'])==p['model_endpoint_sha256'] and sha(p['adapter_path'])==p['adapter_sha256']
    return p
def scores(a,seg,e,m,processor):
    h,w=a.shape[:2];assert h==w==1024
    window=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype('float32')
    accum=np.zeros((2,h,w),np.float32);semacc=np.zeros((17,h,w),np.float32);weights=np.zeros((h,w),np.float32)
    with torch.inference_mode():
        for y in positions(h):
            for x in positions(w):
                tile=a[y:y+512,x:x+512];rgb=tr.tensor(tile);torch.backends.cudnn.allow_tf32=True;s=seg(rgb);torch.backends.cudnn.allow_tf32=False
                inp=processor(images=Image.fromarray(tile),return_tensors='pt').to('cuda');sem=tr.base.author.semantic_scores(e(**inp));q=(sem[:,tr.base.TARGET].sum(1,keepdim=True)/sem.sum(1,keepdim=True).clamp_min(1e-8)).clamp(1e-6,1-1e-6)
                z=torch.cat([s,torch.logit(q)],1);response=torch.cat([m(rgb,z).sigmoid(),s.sigmoid()],1)[0].cpu().numpy();sem=sem[0].cpu().numpy()
                accum[:,y:y+512,x:x+512]+=response*window;semacc[:,y:y+512,x:x+512]+=sem*window;weights[y:y+512,x:x+512]+=window
    accum/=weights;semacc/=weights
    return dict(fusion=accum[0],current=accum[1],eomt=semacc[tr.base.TARGET].sum(0)/semacc.sum(0).clip(1e-8))
def detect():
    p=verify();tr.base.setup();dp=p['teacher_protocol'];seg,e=tr.load_teachers(dp);processor=AutoImageProcessor.from_pretrained(dp['source']['path'],local_files_only=True)
    m=tr.Fusion().cuda().eval().requires_grad_(False);state=torch.load(p['model_endpoint'],map_location='cpu',weights_only=True);m.load_state_dict(state['state_dict']);del state
    before=[tr.state_digest(q) for q in (seg,e,m)]
    oldcase=next(c for c in read(data.REP/'protocol.json')['cases'] if c['id']=='material_tex037_v00_light');sc=scores(arr(oldcase['input']),seg,e,m,processor)
    for arm in ARMS:assert np.array_equal(sc[arm]>=p['thresholds'][arm],mask(data.REP/oldcase['id']/(arm+'_mask.png'))),arm
    write(OUT/'detector_reproduction.json',dict(passed=True,case=oldcase['id'],all_three_masks_exact=True))
    start=time.monotonic()
    for i,c in enumerate(p['cases']):
        d=OUT/'new'/c['id'];d.mkdir(parents=True,exist_ok=True)
        if (d/'detection.json').exists():
            rec=read(d/'detection.json');assert rec['protocol_sha256']==sha(OUT/'protocol.json') and all(sha(d/(a+'_mask.png'))==rec['masks'][a] for a in ARMS);continue
        sc=scores(arr(c['input']),seg,e,m,processor);np.savez_compressed(d/'scores.npz',**sc)
        for arm in ARMS:assert np.isfinite(sc[arm]).all();data.save(d/(arm+'_mask.png'),(sc[arm]>=p['thresholds'][arm]).astype('uint8')*255)
        write(d/'detection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),input_sha256=sha(c['input']),scores_sha256=sha(d/'scores.npz'),masks={a:sha(d/(a+'_mask.png')) for a in ARMS}))
        if (i+1)%10==0:
            r=dict(stage='detection',completed=i+1,total=120,seconds=time.monotonic()-start);write(OUT/'progress.json',r);print(data.json.dumps(r),flush=True)
    assert before==[tr.state_digest(q) for q in (seg,e,m)]
    write(OUT/'detection_complete.json',dict(passed=True,cases=120,masks=360,frozen_full_state_unchanged=True,thresholds=p['thresholds']))
def restore():
    p=verify();assert read(OUT/'detection_complete.json')['passed'];torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parent=repair.verify_protocol(p['repair_parent']);assert sha(p['repair_parent'])==p['repair_parent_sha256'];pipe,emb=repair.load(parent,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    probe=next(c for c in read(data.REP/'protocol.json')['cases'] if c['id']=='material_tex037_v00_light');final,meta=repair.infer(pipe,emb,probe,mask(data.REP/probe['id']/'fusion_mask.png'),observed)
    assert np.array_equal(final,arr(data.REP/probe['id']/'fusion.png'));write(OUT/'repair_reproduction.json',dict(passed=True,case=probe['id'],exact=True,**meta))
    start=time.monotonic();done=0;fresh=0
    for c in p['cases']:
        d=OUT/'new'/c['id'];det=read(d/'detection.json');assert det['input_sha256']==sha(c['input']) and det['protocol_sha256']==sha(OUT/'protocol.json')
        for arm in ARMS:
            done+=1;record=d/(arm+'.json');mp=d/(arm+'_mask.png');assert sha(mp)==det['masks'][arm]
            if record.exists():
                r=read(record);assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['output_sha256']==sha(d/(arm+'.png'));continue
            t=time.monotonic();out,meta=repair.infer(pipe,emb,c,mask(mp),observed);data.save(d/(arm+'.png'),out)
            write(record,dict(id=c['id'],arm=arm,protocol_sha256=sha(OUT/'protocol.json'),input_sha256=sha(c['input']),mask_sha256=sha(mp),output_sha256=sha(d/(arm+'.png')),seconds=time.monotonic()-t,**meta));fresh+=1
            r=dict(stage='repair',completed=done,total=360,new_this_session=fresh,seconds=time.monotonic()-start,last_case=c['id'],arm=arm,actual_steps=meta['actual_steps']);write(OUT/'progress.json',r)
            if done%6==0:print(data.json.dumps(r),flush=True)
    hook.remove();write(OUT/'repair_complete.json',dict(completed=True,outputs=360,status='pending_independent_analysis_and_visual_review'))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','detect','repair']);stage=parser.parse_args().stage
    {'freeze':freeze,'detect':detect,'repair':restore}[stage]()
