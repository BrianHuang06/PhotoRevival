"""Saved-output checks for the project A-head batch."""
from pathlib import Path
import sys,json,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,numpy as np
from PIL import Image
from scripts.evaluation.preview_real_photo_own_model import sha,read,write,rgb,tiled_prediction
from photo_revival.telea_residual_pilot import load_head
BASE=ROOT/'artifacts/evaluations/expanded_real150_20261102'
OUT=ROOT/'artifacts/evaluations/expanded_real150_own_A_20261102'
def main():
 p=read(OUT/'protocol.json');items=read(BASE/'protocol.json')['items'];records=read(OUT/'results.json')
 assert len(records)==len(items)==150
 assert sha(BASE/'protocol.json')==p['base_protocol_sha256']
 assert sha(ROOT/p['checkpoint']['path'])==p['checkpoint']['sha256']
 assert sha(ROOT/'scripts/evaluation/repair_expanded150_own.py')==p['script_sha256']
 assert sha(ROOT/'src/photo_revival/telea_residual_pilot.py')==p['head_sha256']
 for item,r in zip(items,records):
  rid=item['review_id'];assert rid==r['id'];old=read(BASE/rid/'record.json')
  assert sha(ROOT/'MarkedImages'/item['export_path'])==item['export_sha256']
  for name in ['mask.png','telea.png','lama.png']:assert sha(BASE/rid/name)==old['hashes'][name]
  for name,digest in r['hashes'].items():assert sha(OUT/rid/name)==digest
  a=rgb(ROOT/'MarkedImages'/item['export_path']);m=np.array(Image.open(BASE/rid/'mask.png'));out=rgb(OUT/rid/'own_A.png');t=rgb(BASE/rid/'telea.png')
  assert np.array_equal(out[m==0],a[m==0])
  assert np.abs(out.astype(np.int16)-t.astype(np.int16)).max()<=64
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 model=load_head(ROOT/p['checkpoint']['path'],'cpu').requires_grad_(False)
 item=items[33];rid=item['review_id'];assert rid=='E034'
 a=rgb(ROOT/'MarkedImages'/item['export_path']);t=rgb(BASE/rid/'telea.png');m=np.array(Image.open(BASE/rid/'mask.png'))
 expected,_=tiled_prediction(model,a,t,m);expected=np.clip(np.rint(expected*255),0,255).astype(np.uint8)
 actual=rgb(OUT/rid/'own_A.png');error=int(np.abs(expected[m>0].astype(np.int16)-actual[m>0].astype(np.int16)).max());assert error<=1
 html=(OUT/'index.html').read_text(encoding='utf-8');refs=re.findall(r'(?:href|src)="([^"]+)"',html);assert all((OUT/x).is_file() for x in refs)
 v=dict(photos=150,own_outputs=150,source_and_output_hashes_verified=True,automatic_masks_unchanged=True,all_outside_mask_unchanged=True,all_corrections_bounded=True,cpu_existing_adapter_replay=dict(id=rid,max_uint8_difference=error),local_html_links_verified=len(refs),browser_interaction_tested=False,quality_metrics=False)
 write(OUT/'verification.json',v);print(json.dumps(v))
if __name__=='__main__':main()
