"""Project-trained A repair head on the frozen 150 automatic masks."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.evaluation.preview_real_photo_own_model import sha,read,write,rgb,tensor_input,pad_inputs,predict_patch
from scripts.evaluation.repair_auto_real50 import board,detail_box
from photo_revival.telea_residual_pilot import load_head
BASE=ROOT/'artifacts/evaluations/expanded_real150_20261102'
OUT=ROOT/'artifacts/evaluations/expanded_real150_own_A_20261102'
def main():
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 OUT.mkdir(exist_ok=True)
 source=read(BASE/'protocol.json');cp=read(ROOT/'artifacts/evaluations/real_photo_own_model_20261022/protocol.json')['checkpoint']
 assert sha(ROOT/cp['path'])==cp['sha256']
 protocol=dict(model='Project trained Telea residual A, original seed42 checkpoint',checkpoint=cp,photos=150,base_protocol_sha256=sha(BASE/'protocol.json'),script_sha256=sha(__file__),head_sha256=sha(ROOT/'src/photo_revival/telea_residual_pilot.py'),automatic_masks_unchanged=True,manual_masks=False,training=False,default_changed=False,device='cuda float32',tile=512,halo=64,core=384,telea_input='Exact prior cached native output (longest1024 Telea then native mask-only composition); this is an input-scale extension from prior native-Telea A evaluations.',writeback='Only original frozen mask; outside pixels exact original',limits='Same weak labels, near-duplicate scene and unsuitable-source limitations as base150; not blind validation; no repair accuracy without ground truth')
 if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
 else:write(OUT/'protocol.json',protocol)
 cpu=load_head(ROOT/cp['path'],'cpu').requires_grad_(False)
 model=load_head(ROOT/cp['path'],'cuda').requires_grad_(False)
 records=[]
 for i,item in enumerate(source['items'],1):
  rid=item['review_id'];f=OUT/rid;f.mkdir(exist_ok=True);old=BASE/rid;r=read(old/'record.json')
  assert sha(ROOT/'MarkedImages'/item['export_path'])==item['export_sha256']
  for name in ['mask.png','telea.png','lama.png']:assert sha(old/name)==r['hashes'][name]
  if (f/'record.json').exists():
   rec=read(f/'record.json')
   for name,digest in rec['hashes'].items():assert sha(f/name)==digest
   records.append(rec);continue
  a=rgb(ROOT/'MarkedImages'/item['export_path']);t=rgb(old/'telea.png');m=np.array(Image.open(old/'mask.png'));h,w=m.shape
  assert np.array_equal(a[m==0],t[m==0]);po,pt,pm=pad_inputs(a,t,m)
  if i==1:
   arrays=[v[:512,:512] for v in [po,pt,pm]]
   ref,_=predict_patch(cpu,*arrays)
   with torch.inference_mode():test=model(tensor_input(*arrays).cuda())[0].permute(1,2,0).cpu().numpy()
   error=float(np.max(np.abs(ref-test)));assert error<1e-5
   write(OUT/'adapter_verification.json',dict(cpu_gpu_max_difference=error,passed=True));del cpu
  result=a.copy();calls=0;maximum=0.;started=time.monotonic()
  for y in range(0,h,384):
   for x in range(0,w,384):
    rh,rw=min(384,h-y),min(384,w-x);support=m[y:y+rh,x:x+rw]>0
    if not support.any():continue
    region=np.s_[y:y+512,x:x+512]
    with torch.inference_mode():pred,delta=model(tensor_input(po[region],pt[region],pm[region]).cuda(),return_delta=True)
    assert torch.isfinite(pred).all() and torch.isfinite(delta).all()
    maximum=max(maximum,float(delta.abs().max()));assert maximum<=64/255+1e-7
    pixels=np.clip(np.rint(pred[0,:,64:64+rh,64:64+rw].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
    result[y:y+rh,x:x+rw][support]=pixels[support];calls+=1
  assert np.array_equal(result[m==0],a[m==0])
  diff=np.abs(result.astype(np.int16)-t.astype(np.int16));assert diff.max()<=64
  Image.fromarray(result).save(f/'own_A.png');lama=rgb(old/'lama.png')
  arrays=[a,rgb(old/'overlay.png'),t,result,lama]
  board(arrays,['原图','自动检测0.1','Telea','我们训练的A','LaMa对照'],f/'comparison.jpg',width=360)
  l,top,rr,b=detail_box(m)
  board([v[top:b,l:rr] for v in arrays],['原图局部','自动选区','Telea','我们训练的A','LaMa对照'],f/'detail.jpg',width=360)
  rec=dict(id=rid,model_calls=calls,seconds=time.monotonic()-started,outside_mask_changed_pixels=0,maximum_difference_from_telea=int(diff.max()),different_from_telea_pixels=int(np.any(diff>0,axis=2).sum()),statistics='Difference is not quality',hashes={name:sha(f/name) for name in ['own_A.png','comparison.jpg','detail.jpg']})
  write(f/'record.json',rec);records.append(rec);print(f'{i}/150 {rid} A complete ({calls} tiles)',flush=True)
 write(OUT/'results.json',records)
 cards=[]
 for r in records:
  rid=r['id'];cards.append(f'<article><h2>{rid}</h2><a href="{rid}/comparison.jpg"><img loading="lazy" src="{rid}/comparison.jpg"></a><details><summary>局部</summary><img loading="lazy" src="{rid}/detail.jpg"></details><a href="{rid}/own_A.png">我们模型的原尺寸结果</a></article>')
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>150张我们模型A修复</title><style>body{max-width:1800px;margin:auto;padding:20px;background:#f5f4ef;font:16px system-ui}img{width:100%}article{margin:30px 0;background:white}</style><h1>150张：我们训练的A修复模型</h1><p>相同自动选区，无人工标注。A以Telea结果为输入，学习局部修正；与Telea、LaMa并排。源数据存在弱标签错误和同照片不同版本，不是独立盲测。</p>'+''.join(cards),encoding='utf-8')
 font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
 for start in range(0,150,10):
  canvas=Image.new('RGB',(1200,2450),'#faf9f6');d=ImageDraw.Draw(canvas)
  for j,item in enumerate(source['items'][start:start+10]):
   rid=item['review_id']
   for k,(path,label) in enumerate([(ROOT/'MarkedImages'/item['export_path'],'原图'),(BASE/rid/'lama.png','LaMa'),(OUT/rid/'own_A.png','我们模型A')]):
    im=ImageOps.contain(Image.open(path).convert('RGB'),(390,213));canvas.paste(im,(k*400,j*245+30));d.text((k*400,j*245+4),rid+' '+label,font=font,fill='#223c35')
  canvas.save(OUT/f'overview_{start+1:03d}.jpg',quality=93)
 write(OUT/'completion.json',dict(photos=150,own_model_outputs=150,checkpoint=cp,manual_masks=False,default_changed=False,all_outside_mask_unchanged=True,visual_review='pending'))
 print('COMPLETE 150 own-model repairs',flush=True)
if __name__=='__main__':main()
