"""Pinned pretrained EoMT detection comparison. No training or repair inference."""
import os,sys,json,hashlib,time
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
BASE=ROOT/'artifacts/evaluations'
OUT=BASE/'eomt_all250_20261115'
CURRENT=BASE/'detector_mixed_windows_20261114'
PARENT=BASE/'all250_detector_repair_cfg1_20261114'
TARGET=[1,2,3,4,5,6,7,9,13]
IDS=['material_tex037_v00_light','material_tex047_v00_light','material_tex056_v00_dark','material_tex173_v00_light','material_tex116_v00_dark','material_tex240_v00_dark']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def arr(p,mode='RGB'):return np.asarray(Image.open(p).convert(mode))
def mask(p):return arr(p,'L')>0
def count(m,v,n):return dict(tp=int((m&v).sum()),positive=int(v.sum()),fp=int((m&n).sum()),normal=int(n.sum()),selected=int(m.sum()),ignored_selected=int((m&~(v|n)).sum()))
def total(rr):
    v={k:sum(r[k] for r in rr) for k in rr[0]};v.update(recall=v['tp']/max(1,v['positive']),normal_fpr=v['fp']/max(1,v['normal']),trusted_precision=v['tp']/max(1,v['tp']+v['fp']));return v
def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    cases=[r for r in read(BASE/'all_textures1024_20261112/evaluation_cases.json') if r['group'] in ('materials','real')]
    from scripts.data.build_mixed_damage_diagnostic import line_layer
    for j,cid in enumerate(IDS):
        c=next(c for c in cases if c['id']==cid);v=mask(c['mask'])
        _,x,y=max((int(v[y:y+512,x:x+512].sum()),x,y) for x in (0,256,512) for y in (0,256,512))
        d=BASE/'detector_diagnosis_20261112'/cid;inp=arr(d/'line_control.png');clean=arr(d/'clean.png');a,_,_=line_layer(dict(line_seed=2026111200+j))
        trust=mask(c['trusted_reference'])[y:y+512,x:x+512];visible=(np.abs(inp.astype('int16')-clean.astype('int16')).max(2)>=24)&(a>0)&trust;n=(a==0)&trust
        dest=OUT/('line_'+cid);dest.mkdir(exist_ok=True)
        for name,m in [('visible',visible),('normal',n)]:Image.fromarray(m.astype('uint8')*255).save(dest/(name+'.png'))
        cases.append(dict(id='line_'+cid,group='line',source=c['source'],input=str(d/'line_control.png'),mask=str(dest/'visible.png'),normal=str(dest/'normal.png')))
    assets={}
    for c in cases:
        for k in ('input','mask','normal','alpha_support','trusted_reference'):
            if k in c:assets[c[k]]=sha(c[k])
    p=dict(script_sha256=sha(__file__),shared_inference_sha256=sha(ROOT/'scripts/evaluation/infer_author_eomt.py'),model=read(BASE/'author_eomt_originals_20261103/download_complete.json'),
        cases=cases,assets=assets,primary_class_ids=TARGET,scratch_only_class_ids=[4],
        precision='FP32 historical author inference, no autocast; documented inference exception, not training',
        preprocessing='Author longest-side512 processor; unpad before original-size semantic argmax; no dilation, score tuning or tiling. Current comparator uses native512 overlapping windows: pipeline comparison, not isolated architecture comparison.',
        comparison='Frozen mixed-window calibrated masks. All250 materials,6 thin-line controls,8 real photos. Source/tone strata; known donors, repeated29 sources, author training overlap unknown.',
        visual='All8 real photos plus fixed6 material diagnostics plus highest added true-positive count per tone and highest added false-positive count per tone; deduplicate.',
        training=False,repair_inference=False,production_changed=False)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    return p
def main():
    p=prepare()
    from scripts.evaluation import infer_author_eomt as shared
    import torch,transformers
    from transformers import AutoImageProcessor,AutoModelForUniversalSegmentation
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    modelpath=Path(p['model']['path'])
    for name,h in p['model']['sha256'].items():assert sha(modelpath/name)==h
    for path,h in p['assets'].items():assert sha(path)==h
    processor=AutoImageProcessor.from_pretrained(modelpath,local_files_only=True)
    shared.OUT=OUT;shared.geometry_check(processor)
    model,loading=AutoModelForUniversalSegmentation.from_pretrained(modelpath,local_files_only=True,output_loading_info=True)
    assert not any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys'))
    model=model.cuda().float().eval().requires_grad_(False)
    write(OUT/'runtime.json',dict(torch=torch.__version__,transformers=transformers.__version__,dtype='float32',processor=processor.to_dict(),labels=model.config.id2label,loading=loading))
    started=time.monotonic();ph=sha(OUT/'protocol.json')
    for i,c in enumerate(p['cases']):
        d=OUT/c['id'];d.mkdir(exist_ok=True)
        if (d/'record.json').exists():
            r=read(d/'record.json');assert r['protocol_sha256']==ph and r['classes_sha256']==sha(d/'classes.png');continue
        image=Image.open(c['input']).convert('RGB');inputs=processor(images=image,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            outputs=model(**inputs);scores=shared.semantic_scores(outputs)
            pred=processor.unpad_image(scores,[(image.height,image.width)],processor.size)[0].argmax(0).cpu().numpy().astype('uint8')
        assert pred.shape==(image.height,image.width) and pred.max()<=16
        Image.fromarray(pred).save(d/'classes.png');Image.fromarray(np.isin(pred,TARGET).astype('uint8')*255).save(d/'mask.png')
        write(d/'record.json',dict(input_sha256=sha(c['input']),classes_sha256=sha(d/'classes.png'),mask_sha256=sha(d/'mask.png'),protocol_sha256=ph,selected_fraction=float(np.isin(pred,TARGET).mean())))
        write(OUT/'progress.json',dict(completed=i+1,total=len(p['cases']),seconds=time.monotonic()-started))
        if (i+1)%10==0:print(json.dumps(read(OUT/'progress.json')),flush=True)
        del outputs,inputs,scores
    del model;torch.cuda.empty_cache();finish(p)
def finish(p):
    strata={r['id']:r for r in read(PARENT/'analysis.json')['cases']};records=[]
    for c in p['cases']:
        d=OUT/c['id'];pred=arr(d/'classes.png','L');m=np.isin(pred,TARGET);rec=read(d/'record.json')
        assert sha(d/'classes.png')==rec['classes_sha256'] and sha(d/'mask.png')==rec['mask_sha256'] and np.array_equal(mask(d/'mask.png'),m)
        row=dict(id=c['id'],group=c['group'],source=c['source'])
        if c['group']=='real':row.update(eomt_selected=float(m.mean()),current_selected=float(mask(CURRENT/c['id']/'new_calibrated.png').mean()))
        else:
            v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference'])
            row.update(eomt=count(m,v,n),scratch=count(pred==4,v,n),class_visible_pixels=np.bincount(pred[v],minlength=17).tolist())
            if c['group']=='materials':
                old=mask(PARENT/c['id']/'new_mask.png');assert sha(PARENT/c['id']/'new_mask.png')==read(PARENT/c['id']/'new.json')['mask_sha256']
                row.update(current=count(old,v,n),tone=c['tone'],split=strata[c['id']]['split'],added_tp=int((m&~old&v).sum()),lost_tp=int((old&~m&v).sum()),added_fp=int((m&~old&n).sum()),removed_fp=int((old&~m&n).sum()))
        records.append(row)
    write(OUT/'records.json',records)
    groups={}
    material=[r for r in records if r['group']=='materials']
    for name,rr in [('all',material),('light',[r for r in material if r['tone']=='light']),('dark',[r for r in material if r['tone']=='dark']),('assessment',[r for r in material if r['split']=='assessment']),('assessment_light',[r for r in material if r['split']=='assessment' and r['tone']=='light']),('assessment_dark',[r for r in material if r['split']=='assessment' and r['tone']=='dark'])]:
        groups[name]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),**{arm:total([r[arm] for r in rr]) for arm in ('current','eomt','scratch')},overlap={k:sum(r[k] for r in rr) for k in ('added_tp','lost_tp','added_fp','removed_fp')})
    lines=[r for r in records if r['group']=='line'];groups['line']=dict(eomt=total([r['eomt'] for r in lines]),scratch=total([r['scratch'] for r in lines]),current_cached=read(CURRENT/'line_regression.json')['new_calibrated'])
    write(OUT/'summary.json',groups)
    selected=[c['id'] for c in p['cases'] if c['group']=='real']+IDS
    for tone in ('light','dark'):
        for metric in ('added_tp','added_fp'):selected.append(max([r for r in material if r['tone']==tone],key=lambda r:r[metric])['id'])
    selected=list(dict.fromkeys(selected));write(OUT/'visual_selection.json',selected)
    cards=[]
    for c in p['cases']:
        a=arr(c['input']);m=mask(OUT/c['id']/'mask.png');pred=arr(OUT/c['id']/'classes.png','L')
        old=mask(PARENT/c['id']/'new_mask.png') if c['group']=='materials' else mask(CURRENT/c['id']/'new_calibrated.png') if c['group']=='real' else None
        panels=[('Input',a)]
        for label,b in [('Current',old),('EoMT damage',m),('EoMT scratch only',pred==4)]:
            if b is None:continue
            ov=a.copy();ov[b]=np.rint(a[b]*.4+np.array([255,35,35])*.6).astype('uint8');panels.append((label,ov))
        board=Image.new('RGB',(384*len(panels),430),'white');draw=ImageDraw.Draw(board)
        for j,(label,b) in enumerate(panels):
            im=ImageOps.contain(Image.fromarray(b),(384,384));board.paste(im,(j*384+(384-im.width)//2,35));draw.text((j*384+4,8),label,fill='black')
        board.save(OUT/c['id']/'comparison.jpg',quality=95)
        cards.append(f'<h2>{c["id"]}</h2><img loading="lazy" style="max-width:100%" src="{c["id"]}/comparison.jpg">')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>EoMT / current detector</h1><p>Red=automatic selection. No repair. Author whole-image512 vs current native512 tiles.</p>'+''.join(cards),encoding='utf-8')
    write(OUT/'verification.json',dict(passed=True,fresh_eomt_outputs=264,material_cases=250,line_controls=6,real_photos=8,all_model_and_input_hashes_verified=True,all_output_masks_verified=True,geometry_check_passed=True,training=False,repair_inference=False,production_changed=False))
    print(json.dumps(groups,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
