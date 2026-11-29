"""Prepare paired recipe comparison without modifying frozen trainers."""
from pathlib import Path
import sys,json,hashlib,csv
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation')]
from evaluate_sdxl_legacy_repro_20261110 import read,write,sha
OUT=ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110'

def main():
 import numpy as np
 from PIL import Image
 from photo_revival.training.manifest import load_manifest
 from photo_revival.native_zoo_detection import NativeZooScratchDetector
 source=ROOT/'data/work/markedimages_v1/releases/texture_v3_512/manifest.csv'
 split=load_manifest(source,allow_assistant_visual=True)
 detector=read(ROOT/'artifacts/evaluations/sdxl_legacy_repro_20261110/protocol.json')['detector']
 assert sha(detector['checkpoint'])==detector['checkpoint_sha256']
 model=NativeZooScratchDetector(detector['config'],'cuda')
 rows=[];seen=set()
 for r in split['train']:
  rows.append(dict(id=r.sample_id,source=r.source_id,input=str(r.degraded_path),target=str(r.clean_path),damage=str(r.mask_path),kind='degraded'))
  if r.source_id not in seen:
   seen.add(r.source_id);empty=OUT/'zero_masks'/f'{r.source_id.replace("/","_").replace(":","_")}.png'
   empty.parent.mkdir(parents=True,exist_ok=True)
   if not empty.exists():Image.new('L',(r.width,r.height),0).save(empty)
   rows.append(dict(id=r.sample_id+'_identity',source=r.source_id,input=str(r.clean_path),target=str(r.clean_path),damage=str(empty),kind='identity'))
 for i,row in enumerate(rows,1):
  dest=OUT/'detector_masks'/f'{row["id"]}.png';dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():Image.fromarray(model.detect(np.array(Image.open(row['input']).convert('RGB')))).save(dest)
  row['automatic']=str(dest)
  row['hashes']={k:sha(row[k]) for k in ('input','target','damage','automatic')}
  m=np.array(Image.open(dest))>0;d=np.array(Image.open(row['damage']))>0
  row['selected_damage_pixels']=int((m&d).sum());row['selected_normal_pixels']=int((m&~d).sum())
  if i%50==0:print(f'Detector {i}/{len(rows)}',flush=True)
 write(OUT/'train_rows.json',rows)
 assert len(rows)==2284 and len(seen)==571
 config=read(ROOT/'artifacts/evaluations/sdxl_legacy_repro_20261110/training_config.json')
 config.update(base_model='D:/PhotoRevivalData/models/RealVisXL_V4.0_inpainting',max_train_steps=571,checkpoint_steps=[150,300,450],eval_every=100,save_every=100)
 for arm in ('control','improved'):
  c=dict(config,output_dir=f'D:/PhotoRevivalData/experiments/realvis_lora_recipe_20261110/{arm}')
  write(OUT/f'{arm}_config.json',c)
 protocol=dict(detector=detector,training_rows_sha256=sha(OUT/'train_rows.json'),samples=len(rows),sources=len(seen),
  baseline='Original mask-normalized noise loss plus0.05 context; identity rows use full-image noise loss',
  improved='Automatic conditioning mask; area-weighted selected damage and selected normal noise loss, equal initial weights;0.05 boundary context',
  common='Same2284 pairs including571 identity rows, rank4/alpha4, BF16,256 legacy square preprocessing,571 updates,seed42',
  precision='BF16 autocast; FP32 trainable parameters, optimizer, VAE and loss',
  limitations=['Assistant-visual near-clean targets; protection means preserving reference content, not proving absence of old damage','Recipe bundle comparison, cannot isolate conditioning-mask effect from loss effect'],
  configs={a:sha(OUT/f'{a}_config.json') for a in ('control','improved')})
 write(OUT/'protocol.json',protocol)
 print('Prepared paired recipes; no training started',flush=True)

if __name__=='__main__':main()
