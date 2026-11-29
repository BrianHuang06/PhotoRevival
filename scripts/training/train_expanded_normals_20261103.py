"""Data-expansion experiment with the preceding optimizer, loss and budget frozen.

Only previously accepted TRAIN clean photos and labelled TRAIN photo regions
provide negative supervision. Mining predictions rank existing labels; predictions
never become labels. Historical comparison images are evaluation-only.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import sys,argparse,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2,torch
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.training import train_single_multiscale_20261103 as base
from scripts.training.train_artefact_real import fingerprints
from photo_revival.native_zoo_detection import _load
from photo_revival import detector_zoo_models as models

OLD=base.OUT;OUT=ROOT/'artifacts/evaluations/expanded_normals_20261103'
AUDIT=ROOT/'artifacts/dataset_audits/clean_texture_20260917/inspection.json'
read,write,sha=base.read,base.write,base.sha
original_patches=base.patches

def rgb(path):
    with Image.open(path) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))

def crops(a,y):
    h,w=y.shape;pad=((0,max(0,512-h)),(0,max(0,512-w)))
    a=np.pad(a,(*pad,(0,0)),mode='reflect');y=np.pad(y,pad,constant_values=255)
    ph,pw=y.shape
    coords=sorted({(0,0),(0,pw-512),(ph-512,0),(ph-512,pw-512),((ph-512)//2,(pw-512)//2)})
    for top,left in coords:yield a[top:top+512,left:left+512].copy(),y[top:top+512,left:left+512].copy(),[left,top,512,512]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);old=read(OLD/'protocol.json')
    if (OUT/'protocol.json').exists():return read(OUT/'protocol.json')
    held=[]
    for r in old['comparison']:held.append((r['id'],{'image':r['path']}))
    for r in old['validation']:held.append((r['review_id'],r))
    for k,r in old['heldout_normal_sources'].items():held.append(('normal_'+k,{'image':r['path']}))
    heldfps=[(name,fingerprints(row)) for name,row in held]
    existing={r['sha256'] for r in old['normal_sources'].values()}
    candidates=[r for r in read(AUDIT)['records'] if r['accepted'] and r['split']=='train']
    selected=[];excluded=[];seen=set()
    for r in candidates:
        assert sha(r['path'])==r['sha256']
        f=fingerprints({'image':r['path']})
        matches=[name for name,hf in heldfps if min((a^b).bit_count() for a in f for b in hf)<=10]
        if matches:excluded.append(dict(name=r['name'],matches=matches));continue
        if r['decoded_sha256'] in seen:continue
        seen.add(r['decoded_sha256']);selected.append(r)
    assert existing.issubset({r['sha256'] for r in selected})
    # The original 97/33 split and initialization are unchanged, not continuation
    # from the 1800-step candidate (which would confound data and extra training).
    p={**old,'experiment':'expanded_normal_training_data',
       'clean_training_sources':selected,'excluded_clean_sources':excluded,
       'previous_experiment':str(OLD),'previous_protocol_sha256':sha(OLD/'protocol.json'),
       'training_engine_sha256':sha(base.__file__),'runner_sha256':sha(__file__),
       'mining_config':str(OLD/'trained/detector.json'),'mining_config_sha256':sha(OLD/'trained/detector.json'),
       'data_expansion':'All eligible reviewed train clean photos, up to three native crops each; two high-false-positive labelled crops per real TRAIN photo; 640 synthetic line pairs across accepted clean crops.',
       'normal_label_source':'Clean photos: existing audit. Real TRAIN crops: original annotation 0 only; other valid damage labels retained, ignored classes and 3px clean/damage boundary ignored. Detector scores only rank crops.',
       'sample_schedule':'Same as previous: one real crop plus one replay crop per step; replay alternates lines and expanded normals; 1800 steps from original hard010.',
       'controlled_factors':['initial checkpoint','1800 steps','seed','loss','optimizer','auxiliary head','batch size','97/33 split','36 historical comparison photos','thresholds 0.1 and 0.5'],
       'limitations':['Clean-photo labels inherit historical crop/photo review, not independent dense gold annotations.',
          'pHash filtering cannot prove absence of all same-scene variants.',
          '97 real damaged training photos unchanged; expansion mainly adds normal-image diversity and labelled hard regions, not new real damaged photographs.',
          'Previously viewed validation and historical cases; not a blind benchmark.',
          'Only one seed and fixed training budget; outcome is not a causal guarantee for other datasets.'],
       'default_changed':False}
    write(OUT/'protocol.json',p)
    print('FROZEN normal sources',len(selected),'excluded',excluded,flush=True)
    return p

def mine(p):
    folder=OUT/'training_crops';folder.mkdir(exist_ok=True)
    if (OUT/'mining.json').exists():return read(OUT/'mining.json')
    detector,_=_load(p['mining_config'],'cuda');records=[]
    def score(x,y):
        with torch.inference_mode():s=detector(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
        normal=y==0
        return float(np.mean(np.sort(s[normal])[-max(1,int(normal.sum())//20):])) if normal.any() else -1
    def retain(source,options,kind,number):
        ordered=sorted(options,key=lambda r:r[0],reverse=True)[:number]
        for value,x,y,box in ordered:
            key=f'{kind}_{len(records):04d}';xp=folder/(key+'.png');yp=folder/(key+'_labels.png')
            Image.fromarray(x).save(xp);Image.fromarray(y).save(yp)
            records.append(dict(id=key,kind=kind,source=source['path'] if kind=='clean' else str(ROOT/source['image']),
                source_id=source['name'] if kind=='clean' else source['review_id'],
                source_sha256=source['sha256'] if kind=='clean' else source['image_sha256'],box=box,
                image=str(xp),image_sha256=sha(xp),labels=str(yp),labels_sha256=sha(yp),
                mining_top5_mean=value,normal_fraction=float((y==0).mean()),damage_fraction=float(((y>0)&(y!=255)).mean())))
    for i,row in enumerate(p['clean_training_sources']):
        a=rgb(row['path']);prefix=f'{a.shape[1]}x{a.shape[0]}:RGB:'.encode()
        assert hashlib.sha256(prefix+a.tobytes()).hexdigest()==row['decoded_sha256']
        options=[(score(x,y),x,y,box) for x,y,box in crops(a,np.zeros(a.shape[:2],np.uint8))]
        retain(row,options,'clean',3)
        if (i+1)%15==0:print('MINE CLEAN',i+1,flush=True)
    for i,row in enumerate(p['train']):
        assert sha(ROOT/row['image'])==row['image_sha256'];assert sha(ROOT/row['annotation'])==row['annotation_sha256']
        a=rgb(ROOT/row['image'])
        with Image.open(ROOT/row['annotation']) as im:gt=np.array(im)
        y=base.grouped(gt)
        interior=cv2.erode((gt==0).astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        y[(y==0)&~interior]=255
        options=[]
        for x,labels,box in crops(a,y):
            if (labels==0).mean()<.5:continue
            options.append((score(x,labels),x,labels,box))
        retain(row,options,'real',2)
        if (i+1)%20==0:print('MINE REAL',i+1,flush=True)
    summary=dict(records=records,clean_sources=len(p['clean_training_sources']),clean_crops=sum(r['kind']=='clean' for r in records),real_crops=sum(r['kind']=='real' for r in records),
        real_sources=len({r['source_id'] for r in records if r['kind']=='real'}),mining_predictions_used_as_labels=False)
    write(OUT/'mining.json',summary)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    for kind in ['clean','real']:
        selected=sorted([r for r in records if r['kind']==kind],key=lambda r:-r['mining_top5_mean'])[:24]
        canvas=Image.new('RGB',(6*220,4*250),'#f8f7f0');d=ImageDraw.Draw(canvas)
        for i,r in enumerate(selected):
            x,y=i%6*220,i//6*250
            with Image.open(r['image']) as im:canvas.paste(im.resize((212,212)),(x+4,y+32))
            d.text((x+4,y+2),r['id']+' '+r['source_id'],font=font,fill='#24332e')
        canvas.save(OUT/('mined_'+kind+'.jpg'),quality=95)
    print('MINING_COMPLETE', {k:v for k,v in summary.items() if k!='records'},flush=True)
    return summary

def expanded_patches(p,rng):
    real,oldclean,oldsynthetic=original_patches(p,rng)
    mining=read(OUT/'mining.json');clean=[];backgrounds=[]
    for row in mining['records']:
        assert sha(row['image'])==row['image_sha256'];assert sha(row['labels'])==row['labels_sha256']
        x=rgb(row['image'])
        with Image.open(row['labels']) as im:y=np.array(im)
        clean.append((x,y))
        if row['kind']=='clean':backgrounds.append((x,y))
    synthetic=[]
    for i in range(640):
        a,valid=backgrounds[i%len(backgrounds)];alpha,paint,_=base.line_layer({'line_seed':base.SEED*1000+i})
        x=base.apply_layer(a,alpha,paint);visible=(np.max(np.abs(x.astype(np.int16)-a.astype(np.int16)),axis=2)>=3)&(alpha>0)
        y=valid.copy();y[(alpha>0)&~visible]=255;y[visible&(valid==0)]=1
        synthetic.append((x,y))
    return real,clean,synthetic

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train']);args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=prepare();assert p['runner_sha256']==sha(__file__);assert p['training_engine_sha256']==sha(base.__file__)
    assert p['mining_config_sha256']==sha(p['mining_config'])
    if args.stage=='prepare':mine(p)
    else:
        assert (OUT/'mining.json').exists();base.OUT=OUT;base.patches=expanded_patches;base.train(p)
