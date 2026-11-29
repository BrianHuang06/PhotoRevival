"""Sequential matched SDXL inference in an isolated runtime. Resume verified outputs."""
import sys,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
OUT=core.BASE/'hard22_fusion_20261119';RED=core.BASE/'real_red_fusion_20261118'
REAL=core.BASE/'annotated_real_repairs_20261118';INTEGRATED=core.BASE/'integrated_repair_20261118'
read,write,sha,np,Image=core.read,core.write,core.sha,core.np,core.Image

def prepare():
    parent=core.verify_protocol(core.PARENT/'evaluation_protocol.json')
    old=read(RED/'repair_protocol_v2.json')
    assert sha(old['adapter_path'])==old['adapter_sha256']
    lines={r['id']:r for r in read(INTEGRATED/'line_candidate.json')}
    cases=[]
    for c in read(OUT/'cases.json'):
        cid=c['id'];group=c['group'];d=OUT/'detection'/cid
        rec=read(d/'record.json');assert rec['input_sha256']==sha(c['input'])
        for arm in ('previous','new'):assert sha(d/(arm+'.png'))==rec[arm+'_sha256']
        if group=='artefact' and c['role']=='train':continue
        if group=='artefact':base=None;expected=None
        elif group=='real':
            dest=REAL/'outputs'/c['source'];base=dest/'new_auto.png';expected=read(dest/'new_auto.json')
            assert np.array_equal(core.mask(dest/'new_auto_mask.png'),core.mask(d/'previous.png'))
        elif group=='line':
            base=INTEGRATED/'line_candidate'/(cid+'_sdxl.png');saved=lines[cid]
            expected=dict(input_sha256=saved['input_sha256'],output_sha256=saved['base_sha256'])
        else:
            base=RED/'repair'/cid/'candidate.png';expected=read(base.with_suffix('.json'))
            assert expected['protocol_sha256']==sha(RED/'repair_protocol_v2.json')
        if expected:
            assert sha(base)==expected['output_sha256'] and rec['input_sha256']==expected['input_sha256']
            if group!='real':assert np.array_equal(core.mask(RED/'detection'/cid/'candidate_mask.png'),core.mask(d/'previous.png'))
        cases.append(dict(c,previous_base=str(base) if base else None,previous_hash=expected['output_sha256'] if expected else None))
    # Run real diagnostics first; all paired examples remain in the same comparison.
    cases.sort(key=lambda r:(r['group'] not in ('real','artefact'),r['group']!='line',r['id']))
    manifest=dict(cases=cases,settings=old['settings'],adapter_sha256=old['adapter_sha256'],endpoint=read(OUT/'training_complete.json')['sha256'],calibration=sha(OUT/'calibration.json'))
    dst=OUT/'repair_protocol.json'
    if dst.exists():assert read(dst)==manifest
    else:write(dst,manifest)
    return parent,cases

def main():
    core.torch.set_num_threads(4);core.torch.backends.cuda.matmul.allow_tf32=False;core.torch.backends.cudnn.allow_tf32=False
    parent,cases=prepare();pipe,emb=core.load(parent,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    ph=sha(OUT/'repair_protocol.json')
    for cid in ['material_tex037_v00_light','material_tex056_v00_dark']:
        c=next(c for c in cases if c['id']==cid);out,_=core.infer(pipe,emb,c,core.mask(OUT/'detection'/cid/'previous.png'),observed)
        assert np.array_equal(out,core.rgb(c['previous_base']))
    write(OUT/'repair_probes.json',dict(exact_previous=True,cases=2))
    start=time.monotonic()
    for i,c in enumerate(cases,1):
        cid=c['id'];d=OUT/'repair'/cid;d.mkdir(exist_ok=True,parents=True);md=OUT/'detection'/cid
        y=core.rgb(c['input']);prior=c['previous_base']
        for arm in (('new',) if prior else ('previous','new')):
            out=d/(arm+'.png');record=d/(arm+'.json');maskpath=md/(arm+'.png');m=core.mask(maskpath)
            if record.exists():
                r=read(record);assert r['protocol']==ph and sha(out)==r['sha256'] and sha(maskpath)==r['mask_sha256']
            else:
                reuse=arm=='new' and np.array_equal(m,core.mask(md/'previous.png'))
                if reuse:
                    source=Path(prior or d/'previous.png');shutil.copyfile(source,out);mode='identical_mask_reuse'
                else:
                    output,meta=core.infer(pipe,emb,c,m,observed);expected=28 if meta['working_selected_pixels'] else 0
                    assert meta['actual_steps']==expected
                    Image.fromarray(output).save(out);mode='fresh_sdxl' if expected else 'empty_passthrough'
                assert np.array_equal(core.rgb(out)[~m],y[~m])
                write(record,dict(protocol=ph,id=cid,arm=arm,mode=mode,sha256=sha(out),mask_sha256=sha(maskpath),input_sha256=sha(c['input'])))
        write(OUT/'repair_progress.json',dict(completed=i,total=len(cases),last=cid,seconds=time.monotonic()-start))
    hook.remove();write(OUT/'repair_done.json',dict(cases=len(cases),protocol=ph))
if __name__=='__main__':main()
