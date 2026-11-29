"""Expanded automatic end-to-end evaluation; no manual masks or training."""
from pathlib import Path
import sys,os,csv,random,collections,gc
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.repair_auto_real50 import read,write,sha,rgb,compose,board,detail_box,MODEL,OUT as OLD
from photo_revival.native_zoo_detection import NativeZooScratchDetector
import torch,numpy as np,cv2
from PIL import Image,ImageOps,ImageDraw,ImageFont
OUT=ROOT/'artifacts/evaluations/expanded_real150_20261102'
CONFIG=ROOT/'artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json'
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 cfg=read(CONFIG);assert cfg['threshold']==.1
 if not (OUT/'protocol.json').exists():
  old=read(OLD/'protocol.json')['items'];excluded={r['source_id'] for r in old};seenhash={r['export_sha256'] for r in old}
  rows=list(csv.DictReader((ROOT/'MarkedImages/indexes/dataset_index.csv').open(encoding='utf-8-sig')))
  rng=random.Random(2026110207);rng.shuffle(rows);items=[]
  for cls,n in [('damaged_obvious',120),('clean_near',30)]:
   groups=collections.defaultdict(list)
   for r in rows:
    if r['dataset_class']==cls and r['split']!='test' and r['source_id'] not in excluded and r['content_type'] in ['single_portrait','group_portrait','architecture','outdoor_scene','indoor_scene']:
     groups[(r['content_type'],r['provider'])].append(r)
   chosen=[]
   while len(chosen)<n:
    progress=False
    for k in sorted(groups):
     while groups[k]:
      r=groups[k].pop()
      if r['source_id'] in excluded or r['export_sha256'] in seenhash:continue
      excluded.add(r['source_id']);seenhash.add(r['export_sha256']);chosen.append(r);progress=True;break
     if len(chosen)==n:break
    assert progress
   items+=chosen
  for i,r in enumerate(items,1):r['review_id']=f'E{i:03d}';assert sha(ROOT/'MarkedImages'/r['export_path'])==r['export_sha256']
  write(OUT/'protocol.json',dict(items=items,detector=cfg,script_sha256=sha(__file__),config_sha256=sha(CONFIG),lama_sha256=sha(MODEL),selection='Seed2026110207; round-robin content/provider;120 damaged+30 near-clean;source/hash dedup; exclude previous50 and test split. Other historical exposure not audited, not blind validation.',labels='Existing weak content/damage labels, not severity or pixel ground truth. Near-clean is not guaranteed clean.',manual_masks=False,training_updates=0,default_changed=False,repair='Telea radius3 and LaMa longest1024; native-mask-only composition; no dilation',limits={'photos':150,'repair_outputs':300}))
 p=read(OUT/'protocol.json');assert sha(__file__)==p['script_sha256'];assert sha(CONFIG)==p['config_sha256'];assert sha(MODEL)==p['lama_sha256']
 torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 detector=NativeZooScratchDetector(CONFIG,'cuda');lama=torch.jit.load(MODEL,map_location='cuda').eval();records=[];cards=[]
 for i,item in enumerate(p['items'],1):
  rid=item['review_id'];folder=OUT/rid;folder.mkdir(exist_ok=True);src=ROOT/'MarkedImages'/item['export_path'];assert sha(src)==item['export_sha256'];a=rgb(src)
  if (folder/'record.json').exists():
   rec=read(folder/'record.json')
   for f,d in rec['hashes'].items():assert sha(folder/f)==d
  else:
   result=detector.detect_with_details(a);m=(result.score>=.1).astype(np.uint8)*255;assert np.array_equal(m,result.mask)
   np.savez_compressed(folder/'score.npz',score=result.score);Image.fromarray(m).save(folder/'mask.png')
   work=Image.fromarray(a);work.thumbnail((1024,1024),Image.Resampling.LANCZOS);work=np.array(work);h,w=work.shape[:2];mw=np.array(Image.fromarray(m).resize((w,h),Image.Resampling.NEAREST))
   tw=cv2.inpaint(work,mw,3,cv2.INPAINT_TELEA)
   x=np.pad(work.astype(np.float32)/255,((0,(-h)%8),(0,(-w)%8),(0,0)),mode='reflect');mm=np.pad((mw>0).astype(np.float32),((0,(-h)%8),(0,(-w)%8)))
   with torch.inference_mode():y=lama(torch.from_numpy(x.transpose(2,0,1).copy())[None].cuda(),torch.from_numpy(mm)[None,None].cuda())
   assert torch.isfinite(y).all();lw=np.clip(np.rint(y[0,:,:h,:w].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
   outputs=[compose(a,v,m) for v in [tw,lw]]
   for n,v in zip(['telea','lama'],outputs):assert np.array_equal(v[m==0],a[m==0]);Image.fromarray(v).save(folder/(n+'.png'))
   overlay=a.copy();overlay[m>0]=np.rint(a[m>0]*.4+np.array([255,35,20])*.6).astype(np.uint8);Image.fromarray(overlay).save(folder/'overlay.png')
   board([a,overlay,*outputs],['原图','自动检测0.1','Telea','LaMa'],folder/'comparison.jpg',width=400)
   l,t,r,b=detail_box(m);board([v[t:b,l:r] for v in [a,overlay,*outputs]],['原图局部','自动选区','Telea','LaMa'],folder/'detail.jpg',width=400)
   rec=dict(id=rid,coverage=float((m>0).mean()),metadata=result.metadata,source_sha256=sha(src),outside_mask_unchanged=True,hashes={f.name:sha(f) for f in folder.iterdir() if f.is_file()});write(folder/'record.json',rec)
  records.append(rec)
  cards.append(f'<article id="{rid}"><h2>{rid} · {item["dataset_class"]} · {item["content_type"]}</h2><p>自动选中 {rec["coverage"]:.2%}，不是召回率</p><a href="{rid}/comparison.jpg"><img loading="lazy" src="{rid}/comparison.jpg"></a><details><summary>局部放大</summary><img loading="lazy" src="{rid}/detail.jpg"></details><a href="{rid}/lama.png">LaMa原尺寸</a> · <a href="{rid}/telea.png">Telea原尺寸</a></article>')
  print(f'{i}/150 {rid} {rec["coverage"]:.2%}',flush=True)
 write(OUT/'results.json',records)
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>150张完整自动修复测试</title><style>body{max-width:1600px;margin:auto;padding:25px;background:#f5f4ef;font:16px/1.6 system-ui}article{background:white;padding:18px;margin:20px 0}img{width:100%}a{color:#17614b}</style><h1>150张完整自动修复测试</h1><p>120张破损、30张相对完好；均不在上一批50张中。保留的SegFormer裂痕版本0.1 → Telea/LaMa。全部自动选区，无训练、无人工修改。照片类别是弱标签，近似完好不是正常像素真值；不报告准确率。</p>'+''.join(cards),encoding='utf-8')
 for item,rec in zip(p['items'],records):
  a=rgb(ROOT/'MarkedImages'/item['export_path']);f=OUT/rec['id'];m=np.array(Image.open(f/'mask.png'))
  with np.load(f/'score.npz') as z:assert np.array_equal(m,(z['score']>=.1).astype(np.uint8)*255)
  for name,digest in rec['hashes'].items():assert sha(f/name)==digest
  for name in ['telea','lama']:assert np.array_equal(rgb(f/(name+'.png'))[m==0],a[m==0])
 write(OUT/'verification.json',dict(photos=len(records),repairs=2*len(records),all_masks_match_scores=True,all_outputs_outside_mask_unchanged=True,hashes_verified=True,default_changed=False,visual_review='pending'))
 font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
 for start in range(0,150,10):
  canvas=Image.new('RGB',(1200,10*245),'#faf9f6');draw=ImageDraw.Draw(canvas)
  for j,item in enumerate(p['items'][start:start+10]):
   rid=item['review_id'];a=rgb(ROOT/'MarkedImages'/item['export_path'])
   for k,(im,label) in enumerate(zip([Image.fromarray(a),Image.open(OUT/rid/'overlay.png'),Image.open(OUT/rid/'lama.png')],['原图','自动选区','LaMa'])):
    im=ImageOps.contain(im,(390,213));canvas.paste(im,(k*400,j*245+30));draw.text((k*400,j*245+4),rid+' '+label,font=font,fill='#223c35')
  canvas.save(OUT/f'overview_{start+1:03d}.jpg',quality=93)
 print('COMPLETE150/300;verification passed;overview ready',flush=True)
if __name__=='__main__':main()
