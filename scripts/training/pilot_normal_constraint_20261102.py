import os,sys,math
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
from scripts.evaluation.repair_auto_real50 import read,write,sha,rgb,board
from scripts.data.build_mixed_damage_diagnostic import line_layer,apply_layer
from photo_revival import detector_zoo_models as models
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.data.r14_scuff_renderer import render as scuff
from scripts.data.thick_white_flake_renderer import render as thick
PREV=ROOT/'artifacts/evaluations/normal_texture_pilot_20261102'
OUT=ROOT/'artifacts/evaluations/normal_constraint_pilot_20261102';OUT.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
START=ROOT/'artifacts/evaluations/r14_scuff_training_20261102/hard/detector.json'
cfg=read(START);assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
rows={r['name']:r for r in read(PREV/'candidates.json')}
ordinary=[13,17,121,42];hard=[72];held=[19,73,194]
# Fixed whole-crop review only; no real-image damage annotations or repair masks.
chosen={n:rows[f'lrp_img{n}.jpg'] for n in ordinary+hard+held}
for r in chosen.values():assert sha(r['crop'])==r['crop_sha256']
arrays={n:rgb(r['crop']) for n,r in chosen.items()}
p={'initial_checkpoint':cfg,'steps_each':128,'seed':2026110201,'threshold':.1,'ordinary':ordinary,'hard':hard,'heldout_from_this_finetune':held,'sources':chosen,'scope':'single hard portrait-source feasibility pilot; not full B/C or realistic-crack synthesis experiment','shared_positive_data':'same 64 existing synthetic line examples on ordinary backgrounds; every second step is clean-only','arms':{'control':'clean slots cycle ordinary crops','hard':'clean slots use reviewed pleated-shirt crop72'},'limitations':['assistant visual crop-level review, not independent gold','heldout crops may have appeared in historical pretraining','one hard source, no architectural texture coverage','existing synthetic renderer unchanged to isolate negative replacement'],'real_review':['R02','R08','R14','R19','R21','R49'],'default_changed':False}
p.update({'steps_each':256,'seed':2026110204,'scope':'matched line replay versus approved fragmented-scuff samples','arms':{'control':'128 line +128 clean','hard':'64 line +64 fragmented scuff +128 same clean'},'shared_positive_data':'64 common line slots; remaining64 line slots replaced with scuff in experimental arm','renderer_sha256':sha(ROOT/'scripts/data/r14_scuff_renderer.py'),'limitations':['four background sources; one seed','R14 guided morphology; R14 is diagnostic, not blind test','no manual damage masks on real photographs','no rejected checkpoint used','only left-edge-cluster morphology in this first test']})
p.update({'seed':2026110205,'scope':'paired addition of thick opaque white flakes on top of approved scuffs','arms':{'control':'64 scuff +64 line +128 clean','hard':'32 scuff +32 scuff-with-thick-white +64 line +128 clean'},'renderer_sha256':sha(ROOT/'scripts/data/thick_white_flake_renderer.py'),'learning_rates':[1e-5,5e-5],'limitations':['four backgrounds one seed','R14/R21 guided morphology, not blind evaluation','inherited scuff model has face false positives; no face-safety claim','no manually selected real repair masks']})
p.update({'steps_each':128,'seed':2026110206,'scope':'same data, loss-only hard-normal constraint ablation from scuff checkpoint','arms':{'control':'standard mean normal loss','hard':'half mean normal loss plus half top5percent normal loss'},'shared_positive_data':'32 line +32 scuff +64 clean, identical across arms','learning_rates':[1e-5,5e-5],'limitations':['four clean backgrounds, no semantic hand segmenter','R02 hand rectangles for viewing only, never training or mask editing','hand/face protection must be visually checked, not assumed','one seed small pilot']})
write(OUT/'protocol.json',p)
state=torch.load(cfg['checkpoint'],map_location='cpu',weights_only=True)['state_dict'];metrics=[]
for arm in ['control','hard']:
 torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed']);m=models.build('segformer_b0',pretrained=False).cuda();m.load_state_dict(state);opt=models.optimizer(m);logs=[]
 for group,lr in zip(opt.param_groups,[1e-5,5e-5]):group['lr']=lr
 for step in range(128):
  idx=step//2;clean=arrays[ordinary[(idx//4+idx%4)%len(ordinary)]]
  if step%2==0:
   la,lp,_=line_layer({'line_seed':202611020000+idx});x=apply_layer(clean,la,lp);target=(np.max(np.abs(x.astype('int16')-clean.astype('int16')),axis=2)>=3)&(la>0);valid=(la==0)|target
  else:x=clean;target=np.zeros((512,512),bool);valid=np.ones_like(target)
  if step%2==0 and idx%2==0:
   x,target,valid=scuff(clean,400000+idx)
  models.training_mode(m);opt.zero_grad(set_to_none=True)
  z=m(models.tensor(x,'cuda'))[0,0];t=torch.from_numpy(target).cuda();v=torch.from_numpy(valid).cuda();normal_loss=F.softplus(z[v&~t]);loss=normal_loss.mean()
  if arm=='hard':loss=.5*loss+.5*normal_loss.topk(max(1,normal_loss.numel()//20)).values.mean()
  if target.any():loss=loss+F.softplus(-z[t]).mean()
  assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();logs.append(float(loss.detach()))
  if (step+1)%32==0:print(arm,step+1,flush=True)
 folder=OUT/arm;folder.mkdir(exist_ok=True);torch.save({'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'arm':'segformer_b0','protocol_sha256':sha(OUT/'protocol.json')},folder/'endpoint.pt');write(folder/'training.json',{'steps':128,'loss':logs})
 c={**cfg,'checkpoint':str(folder/'endpoint.pt'),'checkpoint_sha256':sha(folder/'endpoint.pt'),'protocol':str(OUT/'protocol.json'),'protocol_sha256':sha(OUT/'protocol.json'),'threshold':.1};write(folder/'detector.json',c);del m,opt
for arm in ['baseline','control','hard']:
 cpath=START if arm=='baseline' else OUT/arm/'detector.json'
 from photo_revival.native_zoo_detection import _load
 model,_=_load(str(cpath),'cuda')
 for n in ordinary+hard+held:
  clean=arrays[n]
  for kind in ['clean','lines','scuff','thick']:
   la,lp,_=line_layer({'line_seed':990000+n});x=clean if kind=='clean' else apply_layer(clean,la,lp)
   if kind=='scuff':x,_,_=scuff(clean,900000+n);la=(np.max(np.abs(x.astype('int16')-clean.astype('int16')),axis=2)>0).astype(np.uint8)
   if kind=='thick':x,_,_=thick(clean,910000+n);la=(np.max(np.abs(x.astype('int16')-clean.astype('int16')),axis=2)>0).astype(np.uint8)
   delta=x.astype('int16').mean(2)-clean.astype('int16').mean(2);dark=delta<=-3;bright=delta>=3;normal=la==0
   with torch.inference_mode():s=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
   mask=s>=.1
   metrics.append({'arm':arm,'source':n,'kind':kind,'selected':float(mask.mean()),'dark_recall':float(mask[dark].mean()) if dark.any() else None,'bright_recall':float(mask[bright].mean()) if bright.any() else None,'outside_fpr':float(mask[normal].mean())})
 d=NativeZooScratchDetector(cpath,device='cuda')
 for rid in p['real_review']:
  item=next(r for r in read(ROOT/'artifacts/evaluations/auto_real50_20261029/protocol.json')['items'] if r['review_id']==rid);src=ROOT/'MarkedImages'/item['export_path'];assert sha(src)==item['export_sha256'];a=rgb(src);s=d.detect_with_details(a).score;mask=s>=.1;v=a.copy();v[mask]=np.rint(a[mask]*.4+np.array([255,35,20])*.6).astype(np.uint8);folder=OUT/rid;folder.mkdir(exist_ok=True);Image.fromarray(v).save(folder/(arm+'.png'));Image.fromarray(mask.astype(np.uint8)*255).save(folder/(arm+'_mask.png'));np.savez_compressed(folder/(arm+'_score.npz'),score=s)
  print(arm,rid,flush=True)
for rid in p['real_review']:board([rgb(OUT/rid/(k+'.png')) for k in ['baseline','control','hard']],['细擦痕模型','普通损失对照','加强正常区域约束'],OUT/rid/'comparison.jpg',width=600)
write(OUT/'metrics.json',metrics)
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>正常区域误检约束试验</h1><p>每组128步；阈值0.1；全自动选区。细擦痕模型 / 普通损失 / 加强正常区域约束。默认模型未改变。</p>'+''.join(f'<h2>{r}</h2><img style="width:100%" src="{r}/comparison.jpg">' for r in p['real_review']),encoding='utf-8')
print('DONE',flush=True)
