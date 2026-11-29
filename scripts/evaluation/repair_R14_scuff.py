from pathlib import Path
import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,numpy as np,cv2
from PIL import Image
from scripts.evaluation.repair_auto_real50 import read,write,rgb,sha,compose,board,MODEL,OUT as OLD
P=ROOT/'artifacts/evaluations/r14_scuff_training_20261102';OUT=ROOT/'artifacts/evaluations/R14_scuff_repair_20261102';OUT.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
p=read(OLD/'protocol.json');item=next(r for r in p['items'] if r['review_id']=='R14');src=ROOT/'MarkedImages'/item['export_path'];assert sha(src)==item['export_sha256'];assert sha(MODEL)==p['lama']['sha256']
a=rgb(src);work=rgb(OLD/'images/R14/input_work.png');h,w=work.shape[:2];model=torch.jit.load(MODEL,map_location='cuda').eval();records=[]
for arm in ['baseline','control','hard']:
 with np.load(P/'R14'/(arm+'_score.npz')) as z:s=z['score']
 m=(s>=.1).astype(np.uint8)*255;mw=np.array(Image.fromarray(m).resize((w,h),Image.Resampling.NEAREST));tw=cv2.inpaint(work,mw,3,cv2.INPAINT_TELEA)
 x=np.pad(work.astype(np.float32)/255,((0,(-h)%8),(0,(-w)%8),(0,0)),mode='reflect');mm=np.pad((mw>0).astype(np.float32),((0,(-h)%8),(0,(-w)%8)))
 with torch.inference_mode():y=model(torch.from_numpy(x.transpose(2,0,1).copy())[None].cuda(),torch.from_numpy(mm)[None,None].cuda())
 assert torch.isfinite(y).all();lw=np.clip(np.rint(y[0,:,:h,:w].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
 outputs=[compose(a,v,m) for v in [tw,lw]]
 for name,v in zip(['telea','lama'],outputs):
  assert np.array_equal(v[m==0],a[m==0]);Image.fromarray(v).save(OUT/(arm+'_'+name+'.png'))
 board([a,rgb(P/'R14'/(arm+'.png')),*outputs],['原图',arm+' 自动选区','Telea','LaMa'],OUT/(arm+'.jpg'),width=500)
 # Viewing boxes only, never used as detector inputs or repair masks.
 for label,box in [('right_crack',(0,0,int(a.shape[1]*.4),a.shape[0])),('faces',(int(a.shape[1]*.3),int(a.shape[0]*.2),int(a.shape[1]*.8),int(a.shape[0]*.65)))]:
  l,t,r,b=box;board([v[t:b,l:r] for v in [a,*outputs]],['原图','Telea','LaMa'],OUT/(arm+'_'+label+'.jpg'),width=650)
 records.append({'arm':arm,'mask_sha256':sha(P/'R14'/(arm+'_mask.png')),'outside_mask_unchanged':True,'outputs':{n:sha(OUT/(arm+'_'+n+'.png')) for n in ['telea','lama']}})
write(OUT/'verification.json',{'source_sha256':sha(src),'threshold':.1,'manual_masks':False,'repair_long_edge':1024,'records':records})
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>R14 细擦痕样本训练后实际修复</h1>'+''.join(f'<h2>{a}</h2><img style="width:100%" src="{a}.jpg"><img style="width:100%" src="{a}_right_crack.jpg"><img style="width:100%" src="{a}_faces.jpg">' for a in ['baseline','control','hard']),encoding='utf-8')
print('DONE')
