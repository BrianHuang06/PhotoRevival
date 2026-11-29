import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
"""Same verified automatic pipeline as prior200, new50 selection only."""
from scripts.evaluation.more200_own import *
OUT=ROOT/"artifacts/evaluations/new_real50_own_A_20261103"
def run():
 selection=read(OUT/'selection.json');items=selection['items'];assert len(items)==50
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
  rec=dict(id=rid,coverage=float((m>0).mean()),metadata=detection.metadata,head_calls=calls,outside_mask_changed_pixels=0,hashes={p.name:sha(p) for p in f.iterdir() if p.is_file()});write(f/'record.json',rec);records.append(rec);print(f'{i}/50 {rid} done',flush=True)
 write(OUT/'results.json',records)
 cards=''.join(f'<article><h2>{r["id"]}</h2><a href="{r["id"]}/comparison.jpg"><img loading="lazy" src="{r["id"]}/comparison.jpg"></a><details><summary>局部对照</summary><img loading="lazy" src="{r["id"]}/detail.jpg"></details><a href="{r["id"]}/own_A.png">A模型原尺寸结果</a></article>' for r in records)
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>新增50张自己的模型修复</title><style>body{max-width:1600px;margin:auto;padding:24px;background:#f5f4ef;font:16px system-ui}img{width:100%}article{background:white;margin:24px 0}</style><h1>新增50张：自动检测 → 我们训练的A修复</h1><p>从100张新候选中选出50张；已核对586份本地实验记录并做来源、文件指纹和感知相似筛查。全部自动选区，无人工补画、无训练。Q编号沿用候选编号；并非50张重度破损照片。</p>'+cards,encoding='utf-8')
 font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
 for start in range(0,50,10):
  canvas=Image.new('RGB',(150,2450),'#faf9f6');draw=ImageDraw.Draw(canvas)
  for j,item in enumerate(items[start:start+10]):
   rid=item['review_id']
   for k,(path,label) in enumerate([(ROOT/'MarkedImages'/item['export_path'],'原图'),(OUT/rid/'overlay.png','自动选区'),(OUT/rid/'own_A.png','我们模型A')]):
    im=ImageOps.contain(Image.open(path).convert('RGB'),(390,213));canvas.paste(im,(k*400,j*245+30));draw.text((k*400,j*245+4),rid+' '+label,font=font,fill='#223c35')
  canvas.save(OUT/f'overview_{start+1:03d}.jpg',quality=93)
 write(OUT/'completion.json',dict(photos=50,own_model_repairs=50,default_changed=False,manual_masks=False,visual_review='pending'));print('COMPLETE additional50',flush=True)

if __name__=="__main__":run()
