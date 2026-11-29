"""Same detector, protected structures and true-positive replay; frozen A repair.

Training-only baseline teacher. Export remains one unchanged SegFormerLine.
No historical regression photo or mask is used for training or model selection.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import sys,time,collections,argparse,math
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2,torch
import torch.nn.functional as F
from PIL import Image
from scripts.training.train_single_multiscale_20261103 import read,write,sha,TARGET
from scripts.training.train_artefact_real import fingerprints
from scripts.data.build_mixed_damage_diagnostic import line_layer,apply_layer
from photo_revival import detector_zoo_models as models
from photo_revival.native_zoo_detection import _load
from photo_revival.current_restoration import CONFIG,HEAD
OUT=ROOT/'artifacts/evaluations/structure_preserve_20261104'
SEED=2026110417
# Reviewed image-coordinate rectangles on separate training/development sources.
# These are partial normal-region supervision, not inference masks or dense gold.
REGIONS={
 'S01':[(220,15,420,470),(30,175,460,280)],
 'S03':[(20,20,485,95)],
 'S06':[(340,100,410,370)],
 'S07':[(55,90,415,425)],
 'S10':[(165,135,460,390)],
 'S11':[(115,65,455,405)],
 'S12':[(230,385,380,425),(165,20,315,330)],
 'S17':[(10,165,390,220)],
 'S18':[(55,30,465,465)],
 'S20':[(120,375,340,410),(150,25,420,165)],
 'S25':[(30,140,470,390)],
 'S29':[(30,40,440,420)],
 'S31':[(80,135,380,380)],
 'S33':[(310,90,375,355)],
 'S34':[(340,25,495,375)],
 'S35':[(170,65,495,215)],
 'S37':[(120,180,230,410)],
 'S39':[(120,30,425,340)],
 'S41':[(230,130,430,380)],
 'S43':[(75,75,425,430)],
 'S44':[(235,70,490,175)]}

def rgb(p):
    with Image.open(p) as im:return np.array(im.convert('RGB'))

def binary(g):
    y=np.full(g.shape,255,np.uint8)
    interior=cv2.erode((g==0).astype('uint8'),np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    y[interior]=0;y[np.isin(g,TARGET)]=1
    # Writing/stamps deliberately protected; staining/unknown remain ignored.
    protected=cv2.erode(np.isin(g,[8,11]).astype('uint8'),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    y[protected]=0
    return y

def prepare():
    if (OUT/'data_manifest.json').exists():return read(OUT/'protocol.json')
    OUT.mkdir(exist_ok=True);folder=OUT/'patches';folder.mkdir(exist_ok=True)
    old=read(ROOT/'artifacts/evaluations/targeted_pairs_20261103/protocol.json')
    candidates={r['review_id']:r for r in read(OUT/'structure_candidates.json')['candidates']}
    val=sorted(old['validation'],key=lambda r:r['review_id'])
    selection=val[::2];confirmation=val[1::2]
    regression=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/records.json')
    protected=[r['source'] for r in regression]+[str(ROOT/r['image']) for r in val]+[candidates[k]['path'] for k in REGIONS if candidates[k]['split']=='development']
    held=[fingerprints({'image':p}) for p in sorted(set(protected))]
    approved={};exclusions=[]
    def allowed(path):
        path=str(path)
        if path not in approved:
            fp=fingerprints({'image':path});approved[path]=not any(min((a^b).bit_count() for a in fp for b in h)<=10 for h in held)
        return approved[path]
    samples=[]
    def add(key,x,y,split,kind,source,**extras):
        assert x.shape==(512,512,3) and y.shape==(512,512)
        assert set(np.unique(y))<={0,1,255}
        path=folder/(key+'.npz');np.savez_compressed(path,image=x,label=y)
        samples.append(dict(id=key,path=str(path),sha256=sha(path),split=split,kind=kind,source=str(source),**extras))
    rng=np.random.default_rng(SEED)
    for i,row in enumerate(old['train']):
        source=ROOT/row['image']
        if not allowed(source):exclusions.append(str(source));continue
        assert sha(source)==row['image_sha256'];assert sha(ROOT/row['annotation'])==row['annotation_sha256']
        a=rgb(source);g=np.array(Image.open(ROOT/row['annotation']));y=binary(g);h,w=g.shape
        for si,scale in enumerate([1.,.5]):
            hh,ww=max(1,round(h*scale)),max(1,round(w*scale));x=cv2.resize(a,(ww,hh),interpolation=cv2.INTER_AREA);lab=cv2.resize(y,(ww,hh),interpolation=cv2.INTER_NEAREST)
            padding=((0,max(0,512-hh)),(0,max(0,512-ww)));x=np.pad(x,(*padding,(0,0)),mode='reflect');lab=np.pad(lab,padding,constant_values=255)
            # Four context crops: lines, other damage, protected/clean and random.
            raw=cv2.resize(g,(ww,hh),interpolation=cv2.INTER_NEAREST);raw=np.pad(raw,padding,constant_values=255)
            choices=[np.isin(raw,[4,5,7,9]),lab==1,np.isin(raw,[8,11]) if np.isin(raw,[8,11]).any() else lab==0,lab!=255]
            for j,choice in enumerate(choices):
                loc=np.flatnonzero(choice)
                if not loc.size:continue
                cy,cx=divmod(int(rng.choice(loc)),lab.shape[1]);top=int(np.clip(cy-rng.integers(120,393),0,lab.shape[0]-512));left=int(np.clip(cx-rng.integers(120,393),0,lab.shape[1]-512))
                add(f'AR_{i:03d}_{si}_{j}',x[top:top+512,left:left+512],lab[top:top+512,left:left+512],'train','real',source)
        if (i+1)%20==0:print('REAL',i+1,flush=True)
    mining=read(ROOT/'artifacts/evaluations/expanded_normals_20261103/mining.json')['records']
    clean=[]
    for r in mining:
        if r['kind']!='clean' or not allowed(r['source']):continue
        # Existing crop labels have already ignored padding.
        assert sha(r['image'])==r['image_sha256'];assert sha(r['labels'])==r['labels_sha256']
        x=rgb(r['image']);y=np.array(Image.open(r['labels']));clean.append((x,y,r['source']))
        add('old_'+r['id'],x,y,'train','normal',r['source'])
    for i,(x,normal,source) in enumerate(clean):
        for v in range(4):
            alpha,paint,_=line_layer({'line_seed':SEED*10000+i*4+v});damaged=apply_layer(x,alpha,paint)
            visible=(np.max(np.abs(damaged.astype('int16')-x.astype('int16')),axis=2)>=3)&(alpha>0)
            y=normal.copy();y[(alpha>0)&~visible]=255;y[visible&(normal==0)]=1
            add(f'replay_{i:03d}_{v}',damaged,y,'train','line',source)
    structure=[]
    for rid,boxes in REGIONS.items():
        r=candidates[rid]
        assert sha(r['crop_path'])==r['crop_sha256']
        with np.load(r['crop_path']) as z:x=z['image'];valid=z['valid']
        y=np.full((512,512),255,np.uint8)
        for x1,y1,x2,y2 in boxes:y[y1:y2,x1:x2]=0
        y[valid==0]=255
        split='train' if r['split']=='train' else 'selection'
        if split=='train':assert allowed(r['path']),rid
        add(rid+'_normal',x,y,split,'structure_normal',r['path'],boxes=boxes)
        structure.append(dict(id=rid,source=r['path'],split=split,boxes=boxes,normal_review='Assistant reviewed no obvious photographic damage within these rectangles; not independent dense gold. Physical cracks/fasteners/writing belong to scene content. Other pixels ignored.'))
        for v in range(4):
            rr=np.random.default_rng(SEED+i+int(rid[1:])*100+v);alpha=np.zeros((512,512),np.uint8);color=245 if v%2==0 else 12
            for box in boxes:
                x1,y1,x2,y2=box;cx=rr.uniform(x1+3,x2-3);cy=rr.uniform(y1+3,y2-3);angle=rr.uniform(0,np.pi);length=max(x2-x1,y2-y1)*1.1
                ends=[(round(cx+s*length*np.cos(angle)),round(cy+s*length*np.sin(angle))) for s in [-.5,.5]]
                cv2.line(alpha,*ends,220 if v<2 else 150,1+v,cv2.LINE_AA)
            alpha[y!=0]=0;aa=alpha.astype('float32')[...,None]/255
            damaged=np.rint(x*(1-aa)+color*aa).astype('uint8');yy=y.copy();visible=(np.max(np.abs(damaged.astype('int16')-x.astype('int16')),axis=2)>=3)&(alpha>0)
            yy[(alpha>0)&~visible]=255;yy[visible]=1
            assert np.array_equal(damaged[yy==0],x[yy==0])
            add(rid+f'_line{v}',damaged,yy,split,'structure_line',r['path'],polarity='bright' if v%2==0 else 'dark',clean=rid+'_normal')
    # Existing held-out accessory pairs: no training use of their source.
    data=ROOT/'artifacts/datasets/targeted_normal_pairs_20261103'
    for r in old['targeted_development']:
        x=rgb(data/r['image']);y=np.array(Image.open(data/r['labels']))
        add('held_'+r['id'],x,y,'selection','held_normal' if r['kind']=='normal_control' else 'held_line',f'lrp_img{r["source_id"]}',polarity=r.get('polarity'))
    p=dict(seed=SEED,steps=600,checkpoints=[200,400,600],threshold=.1,
        model='unchanged SegFormerLine; encoder frozen; existing decoder trained; A frozen',
        initial_config=str(CONFIG),initial_config_sha256=sha(CONFIG),A_sha256=sha(HEAD),
        encoder_lr=0.,decoder_lr=1e-5,
        loss='valid BCE positive_weight2 + .15 Dice + .30 hardest5% known-normal BCE + .25 mean squared logit shortfall beyond .15 on baseline-detected ground-truth damage; teacher used only in training',
        schedule='One real-labelled crop and one replay per step; replay cycles structure normal, structure line, old normal, old line. Same random crop transforms applied to image/label; teacher sees exact transformed image.',
        labels='0 original clean plus eroded writing/stamp;1 damage classes1,2,3,4,5,6,7,9,13;255 uncertain/non-target. Known damage overrides teacher. No output mask manually edited.',
        selection_photos=selection,confirmation_photos=confirmation,
        selection_rule='Select only checkpoints with selection real linear recall>=.95 baseline, each present linear class recall>=.90 baseline, all damage recall>=.95 baseline, structure+accessory dark/bright synthetic recall>=.95 baseline, real clean FPR<=baseline, and partial-normal FPR<=.80 baseline. Among eligible choose lowest normal FPR; otherwise exploratory best recall-constrained candidate only, never promote.',
        repair_acceptance='After selection, held-out confirmation must retain>=.95 baseline linear recall and reduce clean changes; actual paired scratch MSE must not exceed1.05 baseline. Historical whole-photo review must show lower structure harm without important scratch regression; failure prevents default replacement.',
        historical_evaluation='All60 previous audit photos; no training or checkpoint selection on their outputs',
        limitations=['Historical and AR validation photos previously inspected; not blind.','ROI normal labels assistant-screened and partial; synthetic paired scratch is not proof of real-damage realism.','New archive structure sources had previous repair-experiment exposure; source-separated for this detector run only.','Hash/pHash filtering does not establish exhaustive independent scenes.','Single seed; this is a targeted combined-data/objective trial, not a causal component ablation.'],
        exclusions=exclusions,structure_regions=structure,runner_sha256=sha(__file__),default_changed=False)
    write(OUT/'protocol.json',p);write(OUT/'data_manifest.json',dict(samples=samples,counts=dict(collections.Counter((s['split']+'_'+s['kind']) for s in samples)),train_sources=len({s['source'] for s in samples if s['split']=='train'})))
    print('DATA_READY',read(OUT/'data_manifest.json')['counts'],flush=True);return p

def load_samples():
    manifest=read(OUT/'data_manifest.json');pools=collections.defaultdict(list)
    for r in manifest['samples']:
        with np.load(r['path']) as z:item=(z['image'],z['label'],r)
        pools[(r['split'],r['kind'])].append(item)
    return pools

def seal_split(p):
    """Remove any old replay source near accessory/normal development sources."""
    if p.get('split_sealed'):return p
    assert not list(OUT.glob('step*/endpoint.pt'))
    data=read(ROOT/'artifacts/datasets/targeted_normal_pairs_20261103/protocol.json')
    normal=read(ROOT/'artifacts/evaluations/normal_texture_pilot_20261102/protocol.json')
    heldpaths=[r['path'] for r in data['sources'] if r['split']=='development']
    heldpaths += [normal['sources'][str(k)]['path'] for k in normal['heldout_from_this_finetune']]
    held=[fingerprints({'image':s}) for s in heldpaths]
    manifest=read(OUT/'data_manifest.json');excluded=[]
    for source in sorted({r['source'] for r in manifest['samples'] if r['split']=='train'}):
        fp=fingerprints({'image':source})
        if any(min((a^b).bit_count() for a in fp for b in h)<=10 for h in held):excluded.append(source)
    manifest['samples']=[r for r in manifest['samples'] if not (r['split']=='train' and r['source'] in excluded)]
    manifest['counts']=dict(collections.Counter(r['split']+'_'+r['kind'] for r in manifest['samples']))
    manifest['train_sources']=len({r['source'] for r in manifest['samples'] if r['split']=='train'})
    write(OUT/'data_manifest.json',manifest)
    p.update(split_sealed=True,additional_held_paths=heldpaths,additional_excluded_sources=excluded,data_manifest_sha256=sha(OUT/'data_manifest.json'),runner_sha256=sha(__file__))
    write(OUT/'protocol.json',p);print('SPLIT_SEALED',manifest['train_sources'],'sources',len(excluded),'additional exclusions',flush=True)
    return p

def train(p):
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);rng=np.random.default_rng(SEED)
    pools=load_samples();cfg=read(CONFIG);assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    teacher,_=_load(str(CONFIG),'cuda');model=models.build('segformer_b0',pretrained=False).cuda()
    model.load_state_dict(teacher.state_dict());models.training_mode(model)
    model.encoder.requires_grad_(False).eval()
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=p['decoder_lr'],weight_decay=1e-4)
    replay=['structure_normal','structure_line','normal','line'];logs=[];start=time.monotonic()
    for step in range(p['steps']):
        xs=[];ys=[]
        for kind in ['real',replay[step%4]]:
            pool=pools['train',kind];x,y,_=pool[int(rng.integers(len(pool)))];rotation=int(rng.integers(4));x=np.rot90(x,rotation);y=np.rot90(y,rotation)
            if rng.random()<.5:x=np.fliplr(x);y=np.fliplr(y)
            xs.append(np.clip(x.astype('float32')*rng.uniform(.95,1.05),0,255));ys.append(y.copy())
        x=torch.from_numpy(np.stack(xs)).permute(0,3,1,2).cuda()/255;y=torch.from_numpy(np.stack(ys)).cuda()
        with torch.no_grad():tz=teacher(x)[:,0]
        opt.zero_grad(set_to_none=True);z=model(x)[:,0];loss=z.sum()*0;anchor=z.sum()*0
        for i in range(2):
            valid=y[i]!=255;pos=y[i]==1;normal=y[i]==0
            part=F.binary_cross_entropy_with_logits(z[i][valid],pos[valid].float(),pos_weight=z.new_tensor(2.))
            if pos.any():
                prob=z[i].sigmoid()*valid
                part+=.15*(1-(2*(prob*pos).sum()+1)/(prob.sum()+pos.sum()+1))
            if normal.any():
                nl=F.softplus(z[i][normal]);part+=.30*nl.topk(max(1,nl.numel()//20)).values.mean()
            retained=pos&(tz[i]>=math.log(.1/.9))
            if retained.any():
                a=F.relu(tz[i][retained]-z[i][retained]-.15).square().mean();part+=.25*a;anchor+=a/2
            loss+=part/2
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.,error_if_nonfinite=True);opt.step()
        logs.append(dict(step=step+1,loss=float(loss.detach()),anchor=float(anchor.detach())))
        if (step+1)%50==0:
            progress=dict(step=step+1,loss=float(np.mean([r['loss'] for r in logs[-50:]])),seconds=time.monotonic()-start);write(OUT/'training_progress.json',progress);print('TRAIN',progress,flush=True)
        if step+1 in p['checkpoints']:
            folder=OUT/f'step{step+1:04d}';folder.mkdir(exist_ok=True)
            state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            assert all(torch.equal(v,teacher.state_dict()[k].cpu()) for k,v in state.items() if k.startswith('encoder.'))
            torch.save(dict(state_dict=state,arm='segformer_b0',protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt')
            new={**cfg,'checkpoint':str(folder/'endpoint.pt'),'checkpoint_sha256':sha(folder/'endpoint.pt'),'protocol':str(OUT/'protocol.json'),'protocol_sha256':sha(OUT/'protocol.json'),'experiment_arm':'protected_structures_true_positive_replay','threshold':.1,'real_validation':'pending'}
            write(folder/'detector.json',new)
    write(OUT/'training.json',dict(steps=p['steps'],seconds=time.monotonic()-start,logs=logs,encoder_unchanged=True,parameters=sum(v.numel() for v in model.parameters()),trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),single_detector_export=True))
    print('TRAINING_COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train']);args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=seal_split(prepare());assert p['runner_sha256']==sha(__file__);assert p['data_manifest_sha256']==sha(OUT/'data_manifest.json')
    if args.stage=='train':train(p)
