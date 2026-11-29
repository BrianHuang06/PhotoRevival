"""Bounded2500-step partial-supervision EoMT adaptation, final endpoint only."""
import os,sys,json,hashlib,time,argparse,copy,gc
os.environ['HF_HUB_OFFLINE']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import infer_author_eomt as author
import torch
import torch.nn.functional as F
from transformers import AutoModelForUniversalSegmentation,AutoImageProcessor
from photo_revival.training.precision import training_autocast,validate_precision
BASE=ROOT/'artifacts/evaluations';OUT=BASE/'eomt_finetune_20261115';WEIGHTS=Path('D:/PhotoRevivalData/experiments/eomt_finetune_20261115');PRIOR=BASE/'detector_mixed_windows_20261114';TARGET=[1,2,3,4,5,6,7,9,13]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def arr(p,mode='RGB'):return np.asarray(Image.open(p).convert(mode))
def setup():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;validate_precision()
def load_model(source):
    m,info=AutoModelForUniversalSegmentation.from_pretrained(source,local_files_only=True,output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys'))
    return m.cuda().float().eval().requires_grad_(False)
def trainable(m):
    names=[]
    for name,param in m.named_parameters():
        active=(name.startswith(('query.','layernorm.','upscale_block.','mask_head.','class_predictor.')) or any(name.startswith(f'layers.{i}.') for i in range(20,24)))
        param.requires_grad_(active)
        if active:names.append(name)
    return names
def sample(item):
    r=item['row'];sl=np.s_[item['y']:item['y']+512,item['x']:item['x']+512]
    if item['kind']=='replay':
        with np.load(item['cache']) as z:a=z['image'].copy();pos=z['positive'].astype(bool);neg=z['negative'].astype(bool)
    else:
        target=arr(r['target'])[sl];trust=arr(r['trusted_reference'],'L')[sl]>0
        if item['kind']=='material':
            a=arr(r['input'])[sl];support=arr(r['alpha_support'],'L')[sl]>0
            pos=(np.abs(a.astype('int16')-target.astype('int16')).max(2)>=24)&support&trust;neg=~support&trust
            assert np.array_equal(pos,arr(r['full_coverage_condition'],'L')[sl]>0) and pos.any()
        else:a=target;pos=np.zeros(trust.shape,bool);neg=trust
    assert a.shape==(512,512,3) and not (pos&neg).any() and neg.any()
    return a,pos,neg
def semantic(out,size):
    # Do all reductions/probability arithmetic in FP32, retain gradients.
    masks=F.interpolate(out.masks_queries_logits.float(),size=(size,size),mode='bilinear',align_corners=False).sigmoid()
    cl=out.class_queries_logits.float().softmax(-1)[...,:-1]
    s=torch.einsum('bqc,bqhw->bchw',cl,masks)
    return s/s.sum(1,keepdim=True).clamp_min(1e-8)
def batch_tensor(a):
    x=torch.from_numpy(a.copy()).cuda().permute(2,0,1).unsqueeze(0).float()/255
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std
def step(m,teacher,opt,item,scale):
    a,pos,neg=sample(item);x=batch_tensor(a);pm=torch.from_numpy(pos).cuda();nm=torch.from_numpy(neg).cuda()
    # Frozen teacher is only a soft retention constraint on unchanged trusted pixels.
    # Never distill its missed material pixels as negative targets.
    with torch.no_grad(),training_autocast():to=teacher(pixel_values=x)
    with torch.no_grad():tp=semantic(to,128).detach();del to
    opt.zero_grad(set_to_none=True)
    with training_autocast():out=m(pixel_values=x)
    prob=semantic(out,512)[0,TARGET].sum(0).clamp(1e-6,1-1e-6)
    positive=-prob[pm].log().mean() if pm.any() else prob.sum()*0
    negative=-torch.log1p(-prob[nm]).mean();supervised=positive+negative
    sp=semantic(out,128);valid=F.avg_pool2d(nm[None,None].float(),4,4)[0,0]==1
    distill=((tp*(tp.clamp_min(1e-8).log()-sp.clamp_min(1e-8).log())).sum(1)[0][valid].mean() if valid.any() else sp.sum()*0)
    loss=supervised+.1*distill;assert loss.dtype==torch.float32 and torch.isfinite(loss)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_([v for v in m.parameters() if v.requires_grad],1.,error_if_nonfinite=True)
    for pg in opt.param_groups:pg['lr']=pg['base_lr']*scale
    opt.step()
    return dict(loss=float(loss.detach()),positive=float(positive.detach()),negative=float(negative.detach()),distill=float(distill.detach()),gradient=float(norm),positive_pixels=int(pos.sum()),negative_pixels=int(neg.sum()))
def optimizer(m):
    a=[];b=[]
    for n,v in m.named_parameters():
        if v.requires_grad:(a if n.startswith('layers.') else b).append(v)
    return torch.optim.AdamW([dict(params=a,lr=3e-6,base_lr=3e-6),dict(params=b,lr=3e-5,base_lr=3e-5)],weight_decay=.01)
def prepare():
    OUT.mkdir(parents=True,exist_ok=True);WEIGHTS.mkdir(parents=True,exist_ok=True)
    prior=read(PRIOR/'protocol.json');schedule=read(PRIOR/'schedule.json');assert sha(PRIOR/'schedule.json')==prior['schedule_sha256'] and len(schedule)==2500
    sources=set();assets={}
    from collections import Counter
    assert Counter(x['kind'] for x in schedule)==dict(material=1000,replay=1000,clean=500)
    assert Counter(x['row']['tone'] for x in schedule if x['kind']=='material')==dict(light=500,dark=500)
    for item in schedule:
        r=item['row'];sources.add(r['source'])
        if item['kind']=='replay':assets[item['cache']]=item['cache_sha256']
        else:
            for k in ['target','trusted_reference']+(['input','alpha_support','full_coverage_condition'] if item['kind']=='material' else []):assets[r[k]]=r['hashes'][k]
    assert not sources.intersection(prior['calibration_sources']+prior['assessment_sources'])
    for path,h in assets.items():assert sha(path)==h
    source=read(BASE/'author_eomt_originals_20261103/download_complete.json')
    for name,h in source['sha256'].items():assert sha(Path(source['path'])/name)==h
    eval_script=ROOT/'scripts/evaluation/evaluate_eomt_finetune_20261115.py'
    p=dict(date='2026-11-15',authorization='User explicitly authorizes EoMT finetune2500steps and all250 comparison including thin scratches and normal false positives.',
        train_script_sha256=sha(__file__),eval_script_sha256=sha(eval_script),precision_script_sha256=sha(ROOT/'src/photo_revival/training/precision.py'),author_helper_sha256=sha(ROOT/'scripts/evaluation/infer_author_eomt.py'),
        model_implementation_sha256=sha(Path(author.RUNTIME)/'transformers/models/eomt_dinov3/modeling_eomt_dinov3.py'),
        source=source,assets=assets,schedule_path=str(PRIOR/'schedule.json'),schedule_sha256=sha(PRIOR/'schedule.json'),training_sources=sorted(sources),
        calibration_sources=prior['calibration_sources'],assessment_sources=prior['assessment_sources'],eval_parent_protocol=str(BASE/'eomt_tiles_20261115/protocol.json'),eval_parent_protocol_sha256=sha(BASE/'eomt_tiles_20261115/protocol.json'),
        updates=2500,batch_size=1,seed=2026111501,trainable='layers20-23,query,layernorm,upscale_block,mask_head,class_predictor; rest frozen',
        precision='CUDA BF16 autocast; FP32 all master params/AdamW states/semantic normalization/loss, no GradScaler',
        mode='eval mode with gradients enabled on selected parameters, fixed pretrained attention-mask behavior; deterministic dropout disabled',
        lr_layers=3e-6,lr_heads=3e-5,weight_decay=.01,gradient_clip=1.,warmup='linear50 updates, then constant',
        supervision='BCE on sum of9 damage semantic channels normalized by sum17; positive/negative independently averaged, ignore uncertain/faint pixels; do not fabricate damage subclass labels',
        retention='0.1*KL frozen author17-class distribution on128 grid cells all16pixels trusted unchanged, for each training input; no teacher loss on injected/unknown pixels',
        primary_class_ids=TARGET,evaluation='Same native512 stride384 Hann semantic-score fusion. Primary fixed argmax of17class then9class union; supplementary normalized9class score>=0.5 and train-independent calibration10sources to current normalFPR, report19assessment separately. Final endpoint only; no extension or production replacement.',
        smoke='3steps material/replay/clean from training schedule; verify changes, finite gradients, precision, peak VRAM; reload original weights and new optimizer/seed before formal2500',
        eval_precision='FP32 for exact comparison with frozen author inference; explicitly inference-only exception',production_changed=False)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    write(OUT/'preparation.json',dict(assets_verified=len(assets),sources=len(sources),source_disjoint=True,exact_previous2500rows=True))
    print('PREPARED',len(assets),'assets',len(sources),'sources',flush=True)
def run(smoke=False):
    setup();p=read(OUT/'protocol.json');assert sha(__file__)==p['train_script_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_eomt_finetune_20261115.py')==p['eval_script_sha256']
    assert sha(p['schedule_path'])==p['schedule_sha256']
    torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed']);torch.cuda.reset_peak_memory_stats()
    m=load_model(p['source']['path']);names=trainable(m);teacher=load_model(p['source']['path']);opt=optimizer(m)
    a,_,_=sample(read(p['schedule_path'])[0]);proc=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    assert torch.allclose(batch_tensor(a).cpu(),proc(images=Image.fromarray(a),return_tensors='pt')['pixel_values'],atol=1e-6)
    schedule=read(p['schedule_path'])
    if smoke:schedule=[next(x for x in schedule if x['kind']==k) for k in ('material','replay','clean')]
    else:
        assert read(OUT/'implementation_check.json')['passed'] and not (WEIGHTS/'endpoint.pt').exists()
    logs=[];start=time.monotonic();before={n:v.detach().cpu().clone() for n,v in m.named_parameters() if v.requires_grad} if smoke else None
    frozen_hash=hashlib.sha256(m.embeddings.patch_embeddings.weight.detach().cpu().numpy().tobytes()).hexdigest() if smoke else None
    for i,item in enumerate(schedule):
        v=step(m,teacher,opt,item,min((i+1)/50,1.));logs.append(dict(step=i+1,kind=item['kind'],**v))
        if (i+1)%25==0 or smoke:
            progress=dict(stage='smoke' if smoke else 'training',step=i+1,total=len(schedule),seconds=time.monotonic()-start,loss=v['loss'],peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            write(OUT/('smoke_progress.json' if smoke else 'progress.json'),progress);print(json.dumps(progress),flush=True)
            if not smoke:write(OUT/'training_logs.json',logs)
    assert all(v.dtype==torch.float32 for v in m.parameters())
    assert all(v.dtype==torch.float32 for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
    if smoke:
        changed=sum(not torch.equal(before[n],v.detach().cpu()) for n,v in m.named_parameters() if v.requires_grad)
        assert changed>0 and frozen_hash==hashlib.sha256(m.embeddings.patch_embeddings.weight.detach().cpu().numpy().tobytes()).hexdigest()
        write(OUT/'implementation_check.json',dict(passed=True,steps=3,trainable_parameters=sum(v.numel() for v in m.parameters() if v.requires_grad),changed_tensors=changed,frozen_patch_embedding_unchanged=True,fp32_master_optimizer=True,bf16_autocast=True,normalization_matches_author=True,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,logs=logs))
    else:
        torch.save(dict(state_dict={n:v.detach().cpu() for n,v in m.named_parameters() if v.requires_grad},protocol_sha256=sha(OUT/'protocol.json'),updates=2500,trainable_names=names),WEIGHTS/'endpoint.pt')
        write(OUT/'training_complete.json',dict(updates=2500,endpoint=str(WEIGHTS/'endpoint.pt'),endpoint_sha256=sha(WEIGHTS/'endpoint.pt'),seconds=time.monotonic()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,trainable_parameters=sum(v.numel() for v in m.parameters() if v.requires_grad),final_loss=logs[-1]['loss']))
    del m,teacher,opt;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','train']);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:run(args.stage=='smoke')
