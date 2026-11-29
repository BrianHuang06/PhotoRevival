"""One frozen-budget real-label finetune with whole-photo validation and repair."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import sys,json,random,time,collections,hashlib,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
import torch.nn.functional as F
from PIL import Image,ImageOps
from photo_revival import detector_zoo_models as models
from photo_revival.current_restoration import CurrentRestorationPipeline,CONFIG,HEAD
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.evaluation.evaluate_artefact_current import board
OUT=ROOT/'artifacts/evaluations/artefact_real_training_20261103'
DATA=ROOT/'data/datasets/artefact'
TARGET=[1,2,3,4,5,6,7,9,13]
SEED=2026110301
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fingerprints(row):
 with Image.open(ROOT/row['image']) as im:im=im.convert('L');w,h=im.size;out=[]
 for margin in [0,.08]:
  crop=im.crop((int(w*margin),int(h*margin),int(w*(1-margin)),int(h*(1-margin))))
  for x in [crop,ImageOps.mirror(crop)]:
   v=cv2.dct(np.array(x.resize((32,32)),np.float32))[:8,:8].ravel()[1:]
   out.append(sum(int(b)<<i for i,b in enumerate(v>np.median(v))))
 return out
def prepare():
 rows=read(DATA/'photo_inventory.json')['photos'];fps=[fingerprints(r) for r in rows];parent=list(range(len(rows)))
 def find(a):
  while parent[a]!=a:a=parent[a]
  return a
 for i in range(len(rows)):
  for j in range(i):
   if rows[i]['image_sha256']==rows[j]['image_sha256'] or min((a^b).bit_count() for a in fps[i] for b in fps[j])<=10:parent[find(i)]=find(j)
 groups=collections.defaultdict(list)
 for i,r in enumerate(rows):groups[find(i)].append(r)
 pinned={'AF001','AF005','AF015','AF041','AF044','AF056','AF114'}
 valgroups={k for k,g in groups.items() if any(r['review_id'] in pinned for r in g)}
 rng=random.Random(SEED);keys=list(groups);rng.shuffle(keys)
 for material in ['Paper','Glass','Film emulsion']:
  goal=round(sum(r['material']==material for r in rows)*.25)
  for k in keys:
   if sum(r['material']==material for v in valgroups for r in groups[v])>=goal:break
   if any(r['material']==material for r in groups[k]):valgroups.add(k)
 train=[r for k,g in groups.items() if k not in valgroups for r in g];val=[r for k,g in groups.items() if k in valgroups for r in g]
 cfg=read(CONFIG)
 protocol=dict(seed=SEED,steps=1200,batch_size=2,patch=512,patches_per_training_photo=8,scales=[.5,1.0],
  targets=TARGET,clean=0,ignored=[8,10,11,12,14,15,255],loss='valid-pixel BCE pos_weight=2 + 0.5 soft Dice',
  encoder_lr=3e-5,decoder_lr=3e-4,initial_config=str(CONFIG),initial_sha256=cfg['checkpoint_sha256'],
  repair_checkpoint=str(HEAD),repair_sha256=sha(HEAD),thresholds=[.1,.5],selection='final fixed 1200-step checkpoint; no best-epoch or validation tuning',
  train=train,validation=val,groups=[[r['review_id'] for r in g] for g in groups.values()],
  split_method='Whole-image pHash full/inset/mirror connected groups Hamming<=10; material-stratified ~25% validation including seven predeclared case studies',
  limits=['All 130 images have already been evaluated by baseline; validation is held out from this finetune, not blind or independently sourced.',
  'Approximate perceptual grouping cannot guarantee all same-scene/source variants are grouped.','Ignored text/stamps are not supervised as damage, but are not guaranteed preserved.'],
  runner_sha256=sha(__file__),default_changed=False)
 write(OUT/'protocol.json',protocol);print('SPLIT',len(train),len(val),'groups',len(groups),flush=True)
 return protocol
def train(p):
 if (OUT/'trained/detector.json').exists():return
 rng=np.random.default_rng(SEED);patches=[]
 for index,row in enumerate(p['train']):
  assert sha(ROOT/row['image'])==row['image_sha256'];assert sha(ROOT/row['annotation'])==row['annotation_sha256']
  with Image.open(ROOT/row['image']) as im:a=np.array(im.convert('RGB'))
  with Image.open(ROOT/row['annotation']) as im:g=np.array(im).astype(np.uint8)
  for scale in [.5,1.]:
   h,w=g.shape;w=max(1,round(w*scale));h=max(1,round(h*scale))
   x=cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA) if scale!=1 else a
   y=cv2.resize(g,(w,h),interpolation=cv2.INTER_NEAREST) if scale!=1 else g
   pad=((0,max(0,512-h)),(0,max(0,512-w)));x=np.pad(x,(*pad,(0,0)),mode='reflect');y=np.pad(y,pad,constant_values=255)
   present=[c for c in TARGET if (y==c).any()]
   for k in range(4):
    if k<3 and present:
     c=present[int(rng.integers(len(present)))];locations=np.flatnonzero(y==c);pos=int(rng.choice(locations));cy,cx=divmod(pos,y.shape[1]);top=int(np.clip(cy-rng.integers(64,449),0,y.shape[0]-512));left=int(np.clip(cx-rng.integers(64,449),0,y.shape[1]-512))
    else:top=int(rng.integers(y.shape[0]-511));left=int(rng.integers(y.shape[1]-511))
    patches.append((x[top:top+512,left:left+512].copy(),y[top:top+512,left:left+512].copy()))
  if (index+1)%20==0:print('Prepared training photos',index+1,flush=True)
 torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 cfg=read(CONFIG);assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
 model=models.build('segformer_b0',pretrained=False).cuda();model.load_state_dict(torch.load(cfg['checkpoint'],weights_only=True,map_location='cpu')['state_dict'])
 models.training_mode(model);opt=models.optimizer(model);logs=[];start=time.monotonic()
 for step in range(p['steps']):
  xs=[];ys=[]
  for _ in range(2):
   x,y=patches[int(rng.integers(len(patches)))];turn=int(rng.integers(4));x=np.rot90(x,turn);y=np.rot90(y,turn)
   if rng.random()<.5:x=np.fliplr(x);y=np.fliplr(y)
   xs.append(np.clip(x.astype(np.float32)*rng.uniform(.9,1.1),0,255));ys.append(y.copy())
  x=torch.from_numpy(np.stack(xs)).permute(0,3,1,2).cuda()/255
  labels=np.stack(ys);target=torch.from_numpy(np.isin(labels,TARGET)).cuda();valid=torch.from_numpy((labels==0)|np.isin(labels,TARGET)).cuda()
  opt.zero_grad(set_to_none=True);z=model(x)[:,0];t=target.float()
  bce=F.binary_cross_entropy_with_logits(z[valid],t[valid],pos_weight=z.new_tensor(2.))
  probability=z.sigmoid()*valid;dice=1-(2*(probability*t).sum()+1)/(probability.sum()+(t*valid).sum()+1)
  loss=bce+.5*dice;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
  logs.append(float(loss.detach()))
  if (step+1)%100==0:print('TRAIN',step+1,'loss',round(float(np.mean(logs[-100:])),4),'seconds',round(time.monotonic()-start),flush=True);write(OUT/'training_progress.json',dict(step=step+1,loss=logs[-1]))
 folder=OUT/'trained';folder.mkdir(exist_ok=True)
 torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm='segformer_b0',protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt')
 new={**cfg,'checkpoint':str(folder/'endpoint.pt'),'checkpoint_sha256':sha(folder/'endpoint.pt'),'protocol':str(OUT/'protocol.json'),'protocol_sha256':sha(OUT/'protocol.json'),'threshold':.1,'real_validation':'held-out from this finetune; evaluation pending'}
 write(folder/'detector.json',new);write(OUT/'training.json',dict(steps=1200,loss=logs,seconds=time.monotonic()-start,patch_count=len(patches)))
 del model,opt,patches;torch.cuda.empty_cache()
def evaluate(p):
 pipeline=CurrentRestorationPipeline();detector=NativeZooScratchDetector(OUT/'trained/detector.json','cuda');records=[];cards=[]
 for i,row in enumerate(p['validation']):
  folder=OUT/'validation'/row['review_id'];folder.mkdir(parents=True,exist_ok=True)
  if (folder/'record.json').exists():records.append(read(folder/'record.json'));continue
  with Image.open(ROOT/row['image']) as im:a=np.array(im.convert('RGB'))
  with Image.open(ROOT/row['annotation']) as im:g=np.array(im)
  target=np.isin(g,TARGET);clean=g==0
  oldfolder=ROOT/'artifacts/evaluations/artefact_current_20261103/images'/row['id']
  old=np.array(Image.open(oldfolder/'mask.png'));oldrepair=np.array(Image.open(oldfolder/'own_A.png'))
  score=detector.detect_with_details(a).score
  outputs=[a,oldrepair];overlays=[a];metrics={}
  for name,mask in [('baseline',old),('trained010',(score>=.1).astype(np.uint8)*255),('trained050',(score>=.5).astype(np.uint8)*255)]:
   if name=='baseline':repair=oldrepair
   else:repair,_=pipeline.repair(a,mask);Image.fromarray(repair).save(folder/(name+'.png'));Image.fromarray(mask).save(folder/(name+'_mask.png'));outputs.append(repair)
   selected=mask>0;tp=int((selected&target).sum());fp=int((selected&clean).sum());fn=int((~selected&target).sum())
   changed=np.any(repair!=a,axis=2);assert not changed[~selected].any()
   metrics[name]=dict(tp=tp,fp=fp,fn=fn,clean=int(clean.sum()),clean_changed=int((changed&clean).sum()),
    text_selected=int((selected&np.isin(g,[8,11])).sum()),text_pixels=int(np.isin(g,[8,11]).sum()),
    classes={str(c):dict(pixels=int((g==c).sum()),detected=int((selected&(g==c)).sum())) for c in TARGET})
   overlay=a.copy();overlay[selected]=np.rint(a[selected]*.4+np.array([255,35,20])*.6).astype(np.uint8);overlays.append(overlay)
  board(outputs,['原图','训练前 + A','真实标注训练后 0.1 + A','真实标注训练后 0.5 + A'],folder/'comparison.jpg')
  board(overlays,['原图','训练前检测','训练后检测 0.1','训练后检测 0.5'],folder/'detection.jpg')
  record=dict(id=row['review_id'],source_id=row['id'],metrics=metrics);write(folder/'record.json',record);records.append(record)
  print('VALIDATION',i+1,'/',len(p['validation']),row['review_id'],flush=True)
 summary={}
 for name in ['baseline','trained010','trained050']:
  totals={k:sum(r['metrics'][name][k] for r in records) for k in ['tp','fp','fn','clean','clean_changed','text_selected','text_pixels']}
  totals.update(precision=totals['tp']/max(1,totals['tp']+totals['fp']),recall=totals['tp']/max(1,totals['tp']+totals['fn']),f1=2*totals['tp']/max(1,2*totals['tp']+totals['fp']+totals['fn']),clean_fpr=totals['fp']/max(1,totals['clean']),clean_changed_rate=totals['clean_changed']/max(1,totals['clean']))
  totals['classes']={str(c):dict(pixels=sum(r['metrics'][name]['classes'][str(c)]['pixels'] for r in records),detected=sum(r['metrics'][name]['classes'][str(c)]['detected'] for r in records)) for c in TARGET};summary[name]=totals
 write(OUT/'summary.json',summary)
 for r in records:
  rid=r['id'];cards.append(f'<article><h2>{rid}</h2><a href="validation/{rid}/comparison.jpg"><img src="validation/{rid}/comparison.jpg" loading="lazy"></a><details><summary>自动检测对照</summary><img src="validation/{rid}/detection.jpg" loading="lazy"></details></article>')
 table=''.join(f'<tr><td>{name}</td><td>{s["precision"]:.1%}</td><td>{s["recall"]:.1%}</td><td>{s["clean_changed_rate"]:.2%}</td></tr>' for name,s in summary.items())
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ARTeFACT 真实标注训练</title><style>body{background:#f4f3ed;font:17px/1.6 system-ui;color:#243a32;margin:24px}article{background:white;padding:20px;margin:24px 0}img{width:100%}td,th{padding:8px 20px}</style><h1>真实标注训练：整图修复对照</h1><p>相同 A 修复模型，只有检测器变化。无温和增强，便于看清修复本身。验证照片未参加本次训练，但此前均被看过，不是盲测。</p><p>训练目标排除题字、印章、污渍、漏光等非本轮清理类别；指标也使用同一目标集合，不与此前全15类汇总直接比较。</p><table><tr><th>方案</th><th>精确率</th><th>检出率</th><th>正常像素实际改动</th></tr>'+table+'</table>'+''.join(cards),encoding='utf-8')
 write(OUT/'completion.json',dict(training_complete=True,validation_photos=len(records),default_changed=False,visual_review='pending'))
 print(json.dumps(summary),flush=True)
def main():
 OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 p=read(OUT/'protocol.json') if (OUT/'protocol.json').exists() else prepare();assert p['runner_sha256']==sha(__file__)
 train(p);evaluate(p)
if __name__=='__main__':main()
