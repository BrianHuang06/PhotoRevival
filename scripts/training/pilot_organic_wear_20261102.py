import os,sys,math
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
import torch.nn.functional as F
from PIL import Image
from scripts.evaluation.repair_auto_real50 import read,write,sha,rgb,board
from scripts.data.build_mixed_damage_diagnostic import line_layer,apply_layer
from photo_revival import detector_zoo_models as models
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.data.organic_wear_20261102 import render as organic
PREV=ROOT/'artifacts/evaluations/normal_texture_pilot_20261102'
OUT=ROOT/'artifacts/evaluations/organic_wear_pilot_20261102';OUT.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
START=ROOT/'artifacts/evaluations/large_damage_mixed_pilot_20261102/hard/detector.json'
cfg=read(START);assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
rows={r['name']:r for r in read(PREV/'candidates.json')}
ordinary=[13,17,121,42];hard=[72];held=[19,73,194]
# Fixed whole-crop review only; no real-image damage annotations or repair masks.
chosen={n:rows[f'lrp_img{n}.jpg'] for n in ordinary+hard+held}
for r in chosen.values():assert sha(r['crop'])==r['crop_sha256']
arrays={n:rgb(r['crop']) for n,r in chosen.items()}
p={'initial_checkpoint':cfg,'steps_each':256,'seed':2026110202,'threshold':.1,'ordinary':ordinary,'hard':hard,'heldout_from_this_finetune':held,'sources':chosen,'scope':'single hard portrait-source feasibility pilot; not full B/C or realistic-crack synthesis experiment','shared_positive_data':'same 64 existing synthetic line examples on ordinary backgrounds; every second step is clean-only','arms':{'control':'clean slots cycle ordinary crops','hard':'clean slots use reviewed pleated-shirt crop72'},'limitations':['assistant visual crop-level review, not independent gold','heldout crops may have appeared in historical pretraining','one hard source, no architectural texture coverage','existing synthetic renderer unchanged to isolate negative replacement'],'real_review':['R02','R08','R14','R19','R21','R49'],'default_changed':False}
p.update({'scope':'large-damage synthetic feasibility from retained hard checkpoint','steps_each':256,'arms':{'control':'128 line examples +128 shared clean examples','hard':'64 line examples +64 irregular abrasion/peeling examples +128 shared clean examples'},'limitations':['four training backgrounds; three heldout sources only','synthetic large damage not validated as representative of real wear','hard name denotes large-damage arm in this experiment'], 'shared_positive_data':'line slots and clean slots matched; half positive slots replaced in large-damage arm'})
p.update({'scope':'paired old-versus-organic wear renderer, same training budget and source schedule','seed':2026110203,'arms':{'control':'old polygon/blurred-noise renderer','hard':'organic continuous wear plus grains, scuffs and peeling remnants'},'large_cases_per_arm':64,'kinds_per_arm':{'abrasion':32,'peeling':32},'renderer_sha256':sha(ROOT/'scripts/data/organic_wear_20261102.py'),'source_schedule':'rotated cycles distribute large examples over all four backgrounds','label_semantics':'All changed pixels >=3 intensity are positive; generated but imperceptible support ignored; untouched clean pixels negative','limitations':['Procedural approximation, realism not established by generated previews','four backgrounds only','source-heldout for this run, not necessarily historical-pretraining-heldout','No manual real damage masks']})
write(OUT/'protocol.json',p)
def large(clean,seed):
 rng=np.random.default_rng(seed);mask=np.zeros((512,512),np.uint8)
 for _ in range(int(rng.integers(1,4))):
  cx,cy=rng.integers(40,472,2);rx,ry=rng.integers(25,120,2);ang=np.linspace(0,2*np.pi,32,endpoint=False);rad=rng.uniform(.65,1.2,32)
  pts=np.stack([cx+np.cos(ang)*rx*rad,cy+np.sin(ang)*ry*rad],1).astype(np.int32);cv2.fillPoly(mask,[pts],255)
 noise=cv2.resize(rng.random((64,64)).astype(np.float32),(512,512),interpolation=cv2.INTER_LINEAR)
 peeling=(seed//2)%2==0
 alpha=(mask.astype(np.float32)/255)*(rng.uniform(.65,1.) if peeling else np.clip((noise-.25)*1.5,.0,.85))
 if not peeling:alpha=cv2.GaussianBlur(alpha,(3,3),.6)
 paint=rng.uniform(190,250) if seed%3 else rng.uniform(5,65)
 x=np.rint(clean*(1-alpha[...,None])+paint*alpha[...,None]).clip(0,255).astype(np.uint8)
 target=np.max(np.abs(x.astype('int16')-clean.astype('int16')),axis=2)>=3
 return x,target,(alpha==0)|target

state=torch.load(cfg['checkpoint'],map_location='cpu',weights_only=True)['state_dict'];metrics=[]
for arm in ['control','hard']:
 torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed']);m=models.build('segformer_b0',pretrained=False).cuda();m.load_state_dict(state);opt=models.optimizer(m);logs=[]
 for step in range(256):
  idx=step//2;clean=arrays[ordinary[(idx//4+idx%4)%len(ordinary)]]
  if step%2==0:
   la,lp,_=line_layer({'line_seed':202611020000+idx});x=apply_layer(clean,la,lp);target=(np.max(np.abs(x.astype('int16')-clean.astype('int16')),axis=2)>=3)&(la>0);valid=(la==0)|target
  else:x=clean;target=np.zeros((512,512),bool);valid=np.ones_like(target)
  if step%2==0 and idx%2==0:
   if arm=='control':x,target,valid=large(clean,202611020000+idx)
   else:x,target,valid,_=organic(clean,202611020000+idx,'abrasion' if (idx//2)%2 else 'peeling')
  models.training_mode(m);opt.zero_grad(set_to_none=True)
  z=m(models.tensor(x,'cuda'))[0,0];t=torch.from_numpy(target).cuda();v=torch.from_numpy(valid).cuda();loss=F.softplus(z[v&~t]).mean()
  if target.any():loss=loss+F.softplus(-z[t]).mean()
  assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();logs.append(float(loss.detach()))
  if (step+1)%32==0:print(arm,step+1,flush=True)
 folder=OUT/arm;folder.mkdir(exist_ok=True);torch.save({'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'arm':'segformer_b0','protocol_sha256':sha(OUT/'protocol.json')},folder/'endpoint.pt');write(folder/'training.json',{'steps':256,'loss':logs})
 c={**cfg,'checkpoint':str(folder/'endpoint.pt'),'checkpoint_sha256':sha(folder/'endpoint.pt'),'protocol':str(OUT/'protocol.json'),'protocol_sha256':sha(OUT/'protocol.json'),'threshold':.1};write(folder/'detector.json',c);del m,opt
for arm in ['baseline','control','hard']:
 cpath=START if arm=='baseline' else OUT/arm/'detector.json'
 from photo_revival.native_zoo_detection import _load
 model,_=_load(str(cpath),'cuda')
 for n in ordinary+hard+held:
  clean=arrays[n]
  for kind in ['clean','lines','large','abrasion','peeling']:
   la,lp,_=line_layer({'line_seed':990000+n});x=clean if kind=='clean' else apply_layer(clean,la,lp)
   if kind=='large':x,_,_=large(clean,880000+n);la=(np.max(np.abs(x.astype('int16')-clean.astype('int16')),axis=2)>0).astype(np.uint8)
   if kind in ('abrasion','peeling'):x,_,_,_=organic(clean,770000+n,kind);la=(np.max(np.abs(x.astype('int16')-clean.astype('int16')),axis=2)>0).astype(np.uint8)
   delta=x.astype('int16').mean(2)-clean.astype('int16').mean(2);dark=delta<=-3;bright=delta>=3;normal=la==0
   with torch.inference_mode():s=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
   mask=s>=.1
   metrics.append({'arm':arm,'source':n,'kind':kind,'selected':float(mask.mean()),'dark_recall':float(mask[dark].mean()) if dark.any() else None,'bright_recall':float(mask[bright].mean()) if bright.any() else None,'outside_fpr':float(mask[normal].mean())})
 d=NativeZooScratchDetector(cpath,device='cuda')
 for rid in p['real_review']:
  item=next(r for r in read(ROOT/'artifacts/evaluations/auto_real50_20261029/protocol.json')['items'] if r['review_id']==rid);src=ROOT/'MarkedImages'/item['export_path'];assert sha(src)==item['export_sha256'];a=rgb(src);s=d.detect_with_details(a).score;mask=s>=.1;v=a.copy();v[mask]=np.rint(a[mask]*.4+np.array([255,35,20])*.6).astype(np.uint8);folder=OUT/rid;folder.mkdir(exist_ok=True);Image.fromarray(v).save(folder/(arm+'.png'));Image.fromarray(mask.astype(np.uint8)*255).save(folder/(arm+'_mask.png'));np.savez_compressed(folder/(arm+'_score.npz'),score=s)
  print(arm,rid,flush=True)
for rid in p['real_review']:board([rgb(OUT/rid/(k+'.png')) for k in ['baseline','control','hard']],['上一轮保留模型','旧合成样本对照','新磨损剥落样本'],OUT/rid/'comparison.jpg',width=600)
write(OUT/'metrics.json',metrics)
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>磨损与剥落样本真实性对照</h1><p>每组256步；红色为自动检测选区。上一轮保留模型 / 旧合成样本对照 / 新磨损剥落样本。不改变默认模型。</p>'+''.join(f'<h2>{r}</h2><img style="width:100%" src="{r}/comparison.jpg">' for r in p['real_review']),encoding='utf-8')
print('DONE',flush=True)
