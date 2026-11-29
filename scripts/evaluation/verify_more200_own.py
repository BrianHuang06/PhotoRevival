"""Verify saved additional-photo automatic masks and project model outputs."""
from scripts.evaluation.more200_own import *
import re
def main():
 p=read(OUT/'protocol.json');records=read(OUT/'results.json');assert len(records)==len(p['items'])==200
 assert sha(ROOT/p['checkpoint']['path'])==p['checkpoint']['sha256'];assert sha(CONFIG)==p['config_sha256'];assert sha(ROOT/'scripts/evaluation/more200_own.py')==p['runner_sha256'];assert sha(OUT/'selection.json')==p['selection_sha256']
 old=[]
 for name in ['auto_real50_20261029','expanded_real150_20261102']:old+=read(ROOT/'artifacts/evaluations'/name/'protocol.json')['items']
 old+=read(ROOT/'artifacts/evaluations/more150_own_A_20261102/candidates.json')['items']
 ids={r['source_id'] for r in old};hashes={r['export_sha256'] for r in old}
 for item,r in zip(p['items'],records):
  assert item['review_id']==r['id'];assert item['split']!='test';assert item['source_id'] not in ids and item['export_sha256'] not in hashes
  ids.add(item['source_id']);hashes.add(item['export_sha256']);f=OUT/r['id'];src=ROOT/'MarkedImages'/item['export_path'];assert sha(src)==item['export_sha256']
  for name,digest in r['hashes'].items():assert sha(f/name)==digest
  a=rgb(src);m=np.array(Image.open(f/'mask.png'));h,w=m.shape
  with np.load(f/'score.npz') as z:assert np.isfinite(z['score']).all();assert np.array_equal(m,(z['score']>=.1).astype(np.uint8)*255)
  covered=np.zeros((h,w),bool)
  for l,t,rr,b in r['metadata']['tiles']:covered[t:min(b,h),l:min(rr,w)]=True
  assert covered.all()
  own=rgb(f/'own_A.png');telea=rgb(f/'telea.png');assert np.array_equal(a[m==0],own[m==0]);assert np.array_equal(a[m==0],telea[m==0]);assert np.abs(own.astype(np.int16)-telea.astype(np.int16)).max()<=64
 from scripts.evaluation.preview_real_photo_own_model import tiled_prediction
 torch.set_num_threads(4);model=load_head(ROOT/p['checkpoint']['path'],'cpu').requires_grad_(False)
 item=next(r for r in p['items'] if r['review_id']=='P048');f=OUT/'P048';a=rgb(ROOT/'MarkedImages'/item['export_path']);m=np.array(Image.open(f/'mask.png'));t=rgb(f/'telea.png');expected,_=tiled_prediction(model,a,t,m);expected=np.clip(np.rint(expected*255),0,255).astype(np.uint8);actual=rgb(f/'own_A.png');error=int(np.abs(expected[m>0].astype(np.int16)-actual[m>0].astype(np.int16)).max()) if (m>0).any() else 0;assert error<=1
 refs=re.findall(r'(?:href|src)="([^"]+)"',(OUT/'index.html').read_text(encoding='utf-8'));assert all((OUT/x).is_file() for x in refs)
 v=dict(photos=200,own_model_outputs=200,exact_source_dedup_from_previous350=True,perceptual_dedup='heuristic only',all_source_output_hashes_verified=True,all_masks_match_scores=True,full_native_detector_tile_coverage=True,all_outside_mask_unchanged=True,all_A_corrections_bounded=True,old_CPU_adapter_replay=dict(id='P048',max_uint8_difference=error),html_local_references=len(refs),browser_interaction_tested=False,quality_metrics=False)
 write(OUT/'verification.json',v);print(json.dumps(v))
if __name__=='__main__':main()
