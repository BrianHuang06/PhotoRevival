"""Native512/stride384 EoMT; frozen weights/classes, no repair or training."""
import os,sys,time,json
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.try_eomt_all250_20261115 import read,write,sha,arr,mask,count,total,TARGET,IDS,BASE,CURRENT,PARENT
PREV=BASE/'eomt_all250_20261115';OUT=BASE/'eomt_tiles_20261115'
def positions(n):return [0] if n<=512 else sorted({*range(0,n-512+1,384),n-512})
def main():
    OUT.mkdir(parents=True,exist_ok=True);old=read(PREV/'protocol.json')
    assert sha(ROOT/'scripts/evaluation/try_eomt_all250_20261115.py')==old['script_sha256']
    p=dict(script_sha256=sha(__file__),parent_protocol_sha256=sha(PREV/'protocol.json'),model=old['model'],cases=old['cases'],assets=old['assets'],
        prior_classes={c['id']:sha(PREV/c['id']/'classes.png') for c in old['cases']},
        primary_class_ids=TARGET,precision=old['precision'],shared_inference_sha256=old['shared_inference_sha256'],
        sampling=dict(tile=512,stride=384,resize=False,small_image_padding='reflect bottom/right to512 (edge if dimension1)',fusion='17 semantic scores averaged with max(outer(hanning512,hanning512),0.05), then argmax; single tile direct argmax'),
        scope='Same264 inputs as previous author whole512. Only spatial inference strategy changes, including context, scale and overlap fusion; not isolated proof of downsampling causality.',
        visual='8 real +fixed6material +per-tone highest gained TP and highest added FP versus whole512, deduplicated. All264 boards published.',
        training=False,repair_inference=False,production_changed=False)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    for path,h in p['assets'].items():assert sha(path)==h
    for name,h in p['model']['sha256'].items():assert sha(Path(p['model']['path'])/name)==h
    from scripts.evaluation import infer_author_eomt as shared
    import torch,transformers
    from transformers import AutoImageProcessor,AutoModelForUniversalSegmentation
    assert sha(ROOT/'scripts/evaluation/infer_author_eomt.py')==p['shared_inference_sha256']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    processor=AutoImageProcessor.from_pretrained(p['model']['path'],local_files_only=True)
    model,loading=AutoModelForUniversalSegmentation.from_pretrained(p['model']['path'],local_files_only=True,output_loading_info=True)
    assert not any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys'))
    model=model.cuda().float().eval().requires_grad_(False)
    write(OUT/'runtime.json',dict(transformers=transformers.__version__,torch=torch.__version__,processor=processor.to_dict(),labels=model.config.id2label,dtype='float32',loading=loading))
    window=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype('float32');started=time.monotonic();ph=sha(OUT/'protocol.json');tiles_done=0
    # Single-tile controls first: byte equality with prior is an implementation guard.
    cases=sorted(p['cases'],key=lambda c:0 if c['group']=='line' else 1)
    for i,c in enumerate(cases):
        d=OUT/c['id'];d.mkdir(exist_ok=True)
        if (d/'record.json').exists():
            rec=read(d/'record.json');assert rec['protocol_sha256']==ph and rec['classes_sha256']==sha(d/'classes.png');continue
        a=arr(c['input']);h,w=a.shape[:2];a=np.pad(a,((0,max(0,512-h)),(0,max(0,512-w)),(0,0)),mode='reflect' if min(h,w)>1 else 'edge')
        hh,ww=a.shape[:2];coords=[(x,y) for y in positions(hh) for x in positions(ww)]
        acc=np.zeros((17,hh,ww),np.float32);weights=np.zeros((hh,ww),np.float32)
        with torch.inference_mode():
            for x,y in coords:
                tile=a[y:y+512,x:x+512];assert tile.shape==(512,512,3)
                inputs=processor(images=Image.fromarray(tile),return_tensors='pt').to('cuda');assert tuple(inputs['pixel_values'].shape)==(1,3,512,512)
                outputs=model(**inputs);score=shared.semantic_scores(outputs)[0].cpu().numpy();assert score.shape==(17,512,512) and np.isfinite(score).all()
                if len(coords)==1:acc[:]=score;weights[:]=1
                else:acc[:,y:y+512,x:x+512]+=score*window;weights[y:y+512,x:x+512]+=window
                tiles_done+=1;del inputs,outputs,score
        assert weights.min()>0
        pred=(acc/weights[None]).argmax(0)[:h,:w].astype('uint8')
        if c['group']=='line':assert np.array_equal(pred,arr(PREV/c['id']/'classes.png','L')),'Native512 one-tile mismatch'
        Image.fromarray(pred).save(d/'classes.png');Image.fromarray(np.isin(pred,TARGET).astype('uint8')*255).save(d/'mask.png')
        write(d/'record.json',dict(input_sha256=sha(c['input']),protocol_sha256=ph,classes_sha256=sha(d/'classes.png'),mask_sha256=sha(d/'mask.png'),tiles=coords,original_size=[w,h],padding=[ww-w,hh-h],minimum_fusion_weight=float(weights.min()),single_tile_matches_prior=c['group']=='line'))
        del acc,weights,a,pred
        write(OUT/'progress.json',dict(completed=i+1,total=264,tiles=tiles_done,seconds=time.monotonic()-started))
        if (i+1)%10==0 or i==5:print(json.dumps(read(OUT/'progress.json')),flush=True)
    del model;torch.cuda.empty_cache();finish(p)
def finish(p):
    oldrows={r['id']:r for r in read(PREV/'records.json')};rows=[]
    for c in p['cases']:
        d=OUT/c['id'];r=oldrows[c['id']];pred=arr(d/'classes.png','L');m=np.isin(pred,TARGET);rec=read(d/'record.json')
        assert sha(PREV/c['id']/'classes.png')==p['prior_classes'][c['id']]
        assert sha(d/'classes.png')==rec['classes_sha256'] and sha(d/'mask.png')==rec['mask_sha256'] and np.array_equal(mask(d/'mask.png'),m)
        q=dict(id=c['id'],group=c['group'],source=c['source'],tiles=len(rec['tiles']))
        if c['group']=='real':q.update(whole_selected=r['eomt_selected'],tile_selected=float(m.mean()),current_selected=r['current_selected'])
        else:
            v=mask(c['mask']);n=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference']);whole=np.isin(arr(PREV/c['id']/'classes.png','L'),TARGET)
            q.update(whole=r['eomt'],tile=count(m,v,n),class_visible_pixels=np.bincount(pred[v],minlength=17).tolist(),gained_tp=int((m&~whole&v).sum()),lost_tp=int((whole&~m&v).sum()),added_fp=int((m&~whole&n).sum()),removed_fp=int((whole&~m&n).sum()))
            if c['group']=='materials':q.update(current=r['current'],tone=r['tone'],split=r['split'])
        rows.append(q)
    write(OUT/'records.json',rows);materials=[r for r in rows if r['group']=='materials'];groups={}
    for name,rr in [('all',materials),('light',[r for r in materials if r['tone']=='light']),('dark',[r for r in materials if r['tone']=='dark']),('assessment',[r for r in materials if r['split']=='assessment']),('assessment_light',[r for r in materials if r['split']=='assessment' and r['tone']=='light']),('assessment_dark',[r for r in materials if r['split']=='assessment' and r['tone']=='dark'])]:
        groups[name]=dict(cases=len(rr),sources=len({r['source'] for r in rr}),**{arm:total([r[arm] for r in rr]) for arm in ('current','whole','tile')},more_hits_than_whole=sum(r['tile']['tp']>r['whole']['tp'] for r in rr),more_hits_than_current=sum(r['tile']['tp']>r['current']['tp'] for r in rr))
    lines=[r for r in rows if r['group']=='line'];assert all(r['tile']==r['whole'] for r in lines)
    groups['line']=dict(whole=total([r['whole'] for r in lines]),tile=total([r['tile'] for r in lines]),current=read(PREV/'summary.json')['line']['current_cached'])
    write(OUT/'summary.json',groups)
    selected=[c['id'] for c in p['cases'] if c['group']=='real']+IDS
    for tone in ('light','dark'):
        for key in ('gained_tp','added_fp'):selected.append(max([r for r in materials if r['tone']==tone],key=lambda r:r[key])['id'])
    selected=list(dict.fromkeys(selected));write(OUT/'visual_selection.json',selected);cards=[]
    for c in p['cases']:
        a=arr(c['input']);whole=mask(PREV/c['id']/'mask.png');tile=mask(OUT/c['id']/'mask.png')
        current=mask(PARENT/c['id']/'new_mask.png') if c['group']=='materials' else mask(CURRENT/c['id']/'new_calibrated.png') if c['group']=='real' else None
        panels=[('Input',a)]
        for label,m in [('Current SegFormer',current),('EoMT whole512',whole),('EoMT native512 tiles',tile)]:
            if m is None:continue
            ov=a.copy();ov[m]=np.rint(a[m]*.4+np.array([255,35,35])*.6).astype('uint8');panels.append((label,ov))
        board=Image.new('RGB',(384*len(panels),430),'white');draw=ImageDraw.Draw(board)
        for j,(label,b) in enumerate(panels):
            im=ImageOps.contain(Image.fromarray(b),(384,384));board.paste(im,(384*j+(384-im.width)//2,35));draw.text((384*j+4,8),label,fill='black')
        board.save(OUT/c['id']/'comparison.jpg',quality=95);cards.append(f'<h2>{c["id"]}</h2><img loading="lazy" style="max-width:100%" src="{c["id"]}/comparison.jpg">')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>EoMT原生分块对照</h1><p>红色为检测选区。未运行修复。</p>'+''.join(cards),encoding='utf-8')
    write(OUT/'verification.json',dict(passed=True,cases=264,fresh_outputs=264,source_and_model_hashes_verified=True,nonempty_fusion_coverage=True,all6_native512_controls_pixel_identical=True,mask_class_consistency=True,training=False,repair_inference=False,production_changed=False))
    print(json.dumps({k:{arm:dict(recall=g[arm]['recall'],normal_fpr=g[arm]['normal_fpr']) for arm in ('current','whole','tile')} for k,g in groups.items()},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
