"""Additional source-screened photographs, automatic detection and project A repair."""
from pathlib import Path
import sys,os,json,csv,random,collections,argparse
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2,torch
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.evaluation.preview_real_photo_own_model import sha,read,write,rgb,pad_inputs,tensor_input
from scripts.evaluation.repair_auto_real50 import board,detail_box,compose
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival.telea_residual_pilot import load_head
OUT=ROOT/'artifacts/evaluations/more200_own_A_20261102'
CONFIG=ROOT/'artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json'
def fingerprints(path):
 im=Image.open(path).convert('L');w,h=im.size;values=[]
 for inset in [0,.08]:
  crop=im.crop((int(w*inset),int(h*inset),int(w*(1-inset)),int(h*(1-inset))))
  for v in [crop,ImageOps.mirror(crop)]:
   z=cv2.dct(np.asarray(v.resize((32,32)),dtype=np.float32))[:8,:8].ravel()[1:];values.append(sum(int(b)<<k for k,b in enumerate(z>np.median(z))))
 return values
def prepare():
 OUT.mkdir(exist_ok=True);old=[]
 for directory in ['auto_real50_20261029','expanded_real150_20261102']:old+=read(ROOT/'artifacts/evaluations'/directory/'protocol.json')['items']
 old+=read(ROOT/'artifacts/evaluations/more150_own_A_20261102/candidates.json')['items']
 ids={r['source_id'] for r in old};hashes={r['export_sha256'] for r in old};seen=[]
 for r in old:seen+=fingerprints(ROOT/'MarkedImages'/r['export_path'])
 rows=list(csv.DictReader((ROOT/'MarkedImages/indexes/dataset_index.csv').open(encoding='utf-8-sig')));random.Random(2026110211).shuffle(rows)
 groups=collections.defaultdict(list)
 for r in rows:
  if r['split']!='test' and r['dataset_class']=='damaged_obvious' and r['content_type'] in ['single_portrait','group_portrait','architecture','outdoor_scene','indoor_scene'] and r['source_id'] not in ids and r['export_sha256'] not in hashes:groups[(r['content_type'],r['provider'])].append(r)
 items=[];rejected=[]
 while len(items)<240:
  progress=False
  for key in sorted(groups):
   while groups[key]:
    r=groups[key].pop();fp=fingerprints(ROOT/'MarkedImages'/r['export_path'])
    if r['source_id'] in ids or r['export_sha256'] in hashes:continue
    if any((a^b).bit_count()<=6 for a in fp for b in seen):rejected.append(r['dataset_id']);continue
    ids.add(r['source_id']);hashes.add(r['export_sha256']);seen+=fp;r['review_id']=f'P{len(items)+1:03d}';items.append(r);progress=True;break
   if len(items)==240:break
  assert progress,'Insufficient distinct candidates'
 write(OUT/'candidates.json',dict(items=items,perceptual_rejected=rejected,rule='Exclude old50+150+previous180 candidate IDs/hashes and pHash Hamming<=6; full/8percent inset and mirror. Imperfect heuristic, not independent-source proof. Seed2026110211. Non-test damaged_obvious weak label.'))
 font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
 for start in range(0,240,30):
  canvas=Image.new('RGB',(1500,1560),'#faf9f6');d=ImageDraw.Draw(canvas)
  for j,r in enumerate(items[start:start+30]):
   x=j%6*250;y=j//6*312;im=ImageOps.contain(Image.open(ROOT/'MarkedImages'/r['export_path']).convert('RGB'),(244,275));canvas.paste(im,(x,y+32));d.text((x+3,y+3),r['review_id'],font=font,fill='black')
  canvas.save(OUT/f'candidates_{start+1:03d}.jpg',quality=93)
 print('240 candidates prepared',flush=True)
def run():
 selection=read(OUT/'selection.json');items=selection['items'];assert len(items)==200
 cp=read(ROOT/'artifacts/evaluations/real_photo_own_model_20261022/protocol.json')['checkpoint'];assert sha(ROOT/cp['path'])==cp['sha256']
 protocol=dict(items=items,checkpoint=cp,detector=read(CONFIG),config_sha256=sha(CONFIG),runner_sha256=sha(__file__),selection_sha256=sha(OUT/'selection.json'),manual_masks=False,training=False,default_changed=False,repair='Telea longest1024 radius3 -> native mask-only composition -> own A native512/halo64/core384 -> exact same mask writeback',limitations='Weak labels, imperfect perceptual dedup, historical exposure not audited. Input visual screening is not mask annotation. No accuracy or blind-test claim.')
 if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
 else:write(OUT/'protocol.json',protocol)
 torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 detector=NativeZooScratchDetector(CONFIG,'cuda');model=load_head(ROOT/cp['path'],'cuda').requires_grad_(False);records=[]
 for i,item in enumerate(items,1):
  rid=item['review_id'];f=OUT/rid;f.mkdir(exist_ok=True);src=ROOT/'MarkedImages'/item['export_path'];assert sha(src)==item['export_sha256']
  if (f/'record.json').exists():
   r=read(f/'record.json')
   for n,hsh in r['hashes'].items():assert sha(f/n)==hsh
   records.append(r);continue
  a=rgb(src);detection=detector.detect_with_details(a);m=detection.mask;assert np.array_equal(m,(detection.score>=.1).astype(np.uint8)*255)
  np.savez_compressed(f/'score.npz',score=detection.score);Image.fromarray(m).save(f/'mask.png')
  work=Image.fromarray(a);work.thumbnail((1024,1024),Image.Resampling.LANCZOS);mw=np.array(Image.fromarray(m).resize(work.size,Image.Resampling.NEAREST));t=compose(a,cv2.inpaint(np.array(work),mw,3,cv2.INPAINT_TELEA),m)
  po,pt,pm=pad_inputs(a,t,m);h,w=m.shape;result=a.copy();calls=0
  for y in range(0,h,384):
   for x in range(0,w,384):
    rh,rw=min(384,h-y),min(384,w-x);support=m[y:y+rh,x:x+rw]>0
    if not support.any():continue
    region=np.s_[y:y+512,x:x+512]
    with torch.inference_mode():pred=model(tensor_input(po[region],pt[region],pm[region]).cuda())
    assert torch.isfinite(pred).all()
    pixels=np.clip(np.rint(pred[0,:,64:64+rh,64:64+rw].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8);result[y:y+rh,x:x+rw][support]=pixels[support];calls+=1
  assert np.array_equal(result[m==0],a[m==0]);assert np.abs(result.astype(np.int16)-t.astype(np.int16)).max()<=64
  overlay=a.copy();overlay[m>0]=np.rint(a[m>0]*.4+np.array([255,35,20])*.6).astype(np.uint8)
  for name,v in [('own_A',result),('telea',t),('overlay',overlay)]:Image.fromarray(v).save(f/(name+'.png'))
  arrays=[a,overlay,t,result];labels=['原图','自动检测0.1','Telea输入','我们训练的A'];board(arrays,labels,f/'comparison.jpg',width=400);l,top,r,b=detail_box(m);board([v[top:b,l:r] for v in arrays],labels,f/'detail.jpg',width=400)
  rec=dict(id=rid,coverage=float((m>0).mean()),metadata=detection.metadata,head_calls=calls,outside_mask_changed_pixels=0,hashes={p.name:sha(p) for p in f.iterdir() if p.is_file()});write(f/'record.json',rec);records.append(rec);print(f'{i}/200 {rid} done',flush=True)
 write(OUT/'results.json',records)
 cards=''.join(f'<article><h2>{r["id"]}</h2><a href="{r["id"]}/comparison.jpg"><img loading="lazy" src="{r["id"]}/comparison.jpg"></a><details><summary>局部对照</summary><img loading="lazy" src="{r["id"]}/detail.jpg"></details><a href="{r["id"]}/own_A.png">A模型原尺寸结果</a></article>' for r in records)
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>新增200张自己的模型修复</title><style>body{max-width:1600px;margin:auto;padding:24px;background:#f5f4ef;font:16px system-ui}img{width:100%}article{background:white;margin:24px 0}</style><h1>新增200张：自动检测 → 我们训练的A修复</h1><p>原图筛查，排除此前350张及上一批未采用候选相同来源/文件并进行感知相似筛查；仍不能保证完全独立。全部自动选区，无人工补画、无训练。P编号沿用240张候选，因此不连续。</p>'+cards,encoding='utf-8')
 font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
 for start in range(0,200,10):
  canvas=Image.new('RGB',(1200,2450),'#faf9f6');draw=ImageDraw.Draw(canvas)
  for j,item in enumerate(items[start:start+10]):
   rid=item['review_id']
   for k,(path,label) in enumerate([(ROOT/'MarkedImages'/item['export_path'],'原图'),(OUT/rid/'overlay.png','自动选区'),(OUT/rid/'own_A.png','我们模型A')]):
    im=ImageOps.contain(Image.open(path).convert('RGB'),(390,213));canvas.paste(im,(k*400,j*245+30));draw.text((k*400,j*245+4),rid+' '+label,font=font,fill='#223c35')
  canvas.save(OUT/f'overview_{start+1:03d}.jpg',quality=93)
 write(OUT/'completion.json',dict(photos=200,own_model_repairs=200,default_changed=False,manual_masks=False,visual_review='pending'));print('COMPLETE additional200',flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);args=parser.parse_args();prepare() if args.action=='prepare' else run()
