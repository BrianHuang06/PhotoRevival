"""Separate repair process: keep EoMT's Transformers runtime out of SDXL imports."""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p as data
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as repair
OUT=data.OUT;read,write,sha,arr,mask=data.read,data.write,data.sha,data.arr,data.mask
torch,np=repair.torch,repair.np;ARMS=data.ARMS
def main():
    p=read(OUT/'protocol.json');am=read(OUT/'repair_amendment_v2.json');assert sha(__file__)==am['script_sha256'] and sha(OUT/'protocol.json')==am['protocol_sha256']
    for path,h in {**p['shared_hashes'],**p['assets']}.items():assert sha(path)==h,path
    assert sha(p['adapter_path'])==p['adapter_sha256'] and read(OUT/'detection_complete.json')['passed']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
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
            write(record,dict(id=c['id'],arm=arm,protocol_sha256=sha(OUT/'protocol.json'),repair_amendment_sha256=sha(OUT/'repair_amendment_v2.json'),input_sha256=sha(c['input']),mask_sha256=sha(mp),output_sha256=sha(d/(arm+'.png')),seconds=time.monotonic()-t,**meta));fresh+=1
            r=dict(stage='repair',completed=done,total=360,new_this_session=fresh,seconds=time.monotonic()-start,last_case=c['id'],arm=arm,actual_steps=meta['actual_steps']);write(OUT/'progress.json',r)
            if done%6==0:print(data.json.dumps(r),flush=True)
    hook.remove();write(OUT/'repair_complete.json',dict(completed=True,outputs=360,status='pending_independent_analysis_and_visual_review'))
if __name__=='__main__':main()
