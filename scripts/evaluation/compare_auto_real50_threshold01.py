from pathlib import Path
import sys,os,json
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.repair_auto_real50 import read,write,sha,rgb,compose,board,OUT as OLD,MODEL
import numpy as np,cv2,torch
from PIL import Image
OUT=ROOT/'artifacts/evaluations/auto_real50_threshold01_20261102';OUT.mkdir(exist_ok=True)
TS=[.1,.3,.95]
p=read(OLD/'protocol.json');oldrecords={r['review_id']:r for r in read(OLD/'results.json')}
write(OUT/'protocol.json',{'thresholds':TS,'photos':50,'manual_masks':False,'detector_inference':0,'source_protocol_sha256':sha(OLD/'protocol.json'),'repair_geometry':p['repair_geometry'],'new_lama_calls_limit':50,'default_changed':False})
torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
assert sha(MODEL)==p['lama']['sha256']
model=torch.jit.load(MODEL,map_location='cuda').eval();records=[];cards=[]
for item in p['items']:
 rid=item['review_id'];old=OLD/'images'/rid
 assert sha(old/'response.npz')==oldrecords[rid]['hashes']['response.npz']
 assert sha(ROOT/'MarkedImages'/item['export_path'])==item['export_sha256']
 assert sha(old/'input_work.png')==oldrecords[rid]['hashes']['input_work.png']
 native=rgb(ROOT/'MarkedImages'/item['export_path']);a=rgb(old/'input_work.png');h,w=a.shape[:2]
 with np.load(old/'response.npz') as z:score=z['score']
 sections=[]
 for t in TS:
  folder=OUT/rid/str(t);folder.mkdir(parents=True,exist_ok=True);m=(score>=t).astype(np.uint8)*255
  if t in (.3,.95):
   prior=old if t==.95 else ROOT/'artifacts/evaluations/auto_real50_thresholds_20261030'/rid/str(t)
   paths={k:prior/(k+'.png') for k in ['telea','lama']};comp=prior/'comparison.jpg'
  else:
   paths={k:folder/(k+'.png') for k in ['telea','lama']};comp=folder/'comparison.jpg'
   if not comp.exists():
    mw=np.array(Image.fromarray(m).resize((w,h),Image.Resampling.NEAREST));tw=cv2.inpaint(a,mw,3,cv2.INPAINT_TELEA)
    x=np.pad(a.astype(np.float32)/255,((0,(-h)%8),(0,(-w)%8),(0,0)),mode='reflect');mm=np.pad((mw>0).astype(np.float32),((0,(-h)%8),(0,(-w)%8)))
    with torch.inference_mode():y=model(torch.from_numpy(x.transpose(2,0,1).copy())[None].cuda(),torch.from_numpy(mm)[None,None].cuda())
    assert torch.isfinite(y).all();lw=np.clip(np.rint(y[0,:,:h,:w].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
    outputs=[compose(native,z,m) for z in [tw,lw]]
    for k,z in zip(['telea','lama'],outputs):
     assert np.array_equal(z[m==0],native[m==0]);Image.fromarray(z).save(paths[k])
    Image.fromarray(m).save(folder/'mask.png')
    overlay=native.copy();overlay[m>0]=np.rint(native[m>0]*.4+np.array([255,35,20])*.6).astype(np.uint8)
    board([native,overlay,*outputs],['原图',f'自动检测 {t}','Telea','LaMa'],comp)
  for k,path in paths.items():assert np.array_equal(rgb(path)[m==0],native[m==0])
  rec={'id':rid,'threshold':t,'coverage':float((m>0).mean()),'hashes':{k:sha(v) for k,v in paths.items()}};records.append(rec)
  rel=lambda path:Path(os.path.relpath(path,OUT)).as_posix()
  sections.append(f'<section data-t="{t}"><h3>阈值 {t} · 选中 {rec["coverage"]:.3%}</h3><a href="{rel(comp)}"><img loading="lazy" src="{rel(comp)}"></a><a href="{rel(paths["telea"])}">Telea 原尺寸</a> · <a href="{rel(paths["lama"])}">LaMa 原尺寸</a></section>')
 cards.append(f'<article><h2>{rid} · {item["dataset_id"]}</h2>'+''.join(sections)+'</article>')
 print(rid+' completed 0.1 with references',flush=True)
write(OUT/'results.json',records)
write(OUT/'verification.json',{'photos':50,'threshold_cases':len(records),'repair_outputs':300,'new_outputs':100,'reused_outputs':200,'outside_predicted_mask_unchanged':True,'score_hashes_verified':True,'visual_review':'not yet systematically reviewed','default_changed':False})
page='''<!doctype html><meta charset="utf-8"><title>50张照片 · 0.1 自动阈值实验</title><style>body{font:16px/1.7 system-ui;background:#f2f3ef;color:#243936;margin:25px auto;max-width:1400px;padding:20px}article{background:white;padding:20px;margin:25px 0;border-radius:14px}img{width:100%}select{font:inherit;padding:8px}nav{position:sticky;top:0;background:#f2f3ef;padding:12px}a{color:#216853}section{border-top:1px solid #ddd;margin:20px 0}</style><h1>50 张照片，0.1 / 0.3 / 0.95 自动检测阈值对比</h1><p>固定同一检测器分数，比较 0.1 / 0.3 / 0.95。无人工选区。原图、自动选区、Telea、LaMa。0.3和0.95复用原结果，0.1的100张修复结果新生成。选中面积不是召回率；尚未逐张完成三档视觉评级，不宣布最佳阈值。修复最长边1024，细线缩放损失与此前一致。</p><nav>显示阈值 <select onchange="document.querySelectorAll('section').forEach(s=>s.hidden=this.value!='all'&&s.dataset.t!=this.value)"><option value="all">全部并排往下比较</option>'''+''.join(f'<option>{t}</option>' for t in TS)+ '</select></nav>'+''.join(cards)
(OUT/'index.html').write_text(page,encoding='utf-8')
print('DONE',flush=True)
