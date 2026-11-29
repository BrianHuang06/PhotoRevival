"""Public example replay, not a reproduction of unavailable author detector."""
from pathlib import Path
import sys,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image
from photo_revival.lama_preserve_research import BASE,BASE_SHA,OUT as PREV,read,write,sha,tensor,tiled
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.evaluation.evaluate_artefact_current import board
from scripts.evaluation.evaluate_lama_preserve_20261104 import rgb,overlay
DATA=Path('D:/PhotoRevivalData/datasets/film_replay_20261104');OUT=ROOT/'artifacts/evaluations/film_replay_20261104'
CONFIG=ROOT/'artifacts/evaluations/targeted_pairs_20261103/trained/detector.json'
CASES=[('F01','damaged input.jpg','our_mask.png','restoration_gt.jpg','restoration_lama.png')]+[(f'F{i+2:02}',f'input_{n}.jpg',f'{n}_mask.png',f'target_{n}.jpg',f'lama_{n}_mask.jpg') for i,n in enumerate(['cinestill50d_half_1','cinestill800t_half_1','cinestill800t_half_5'])]
IDS=['D038','D071','D072','D021','D070','D073','D074','D005']
def save(p,a):Image.fromarray(a).save(p)
def global_repair(model,a,m):
    # Entire image provides context. max1024 changes scale as well as context;
    # this is our inference variant, not claimed to match the author's settings.
    h,w=m.shape;scale=min(1,1024/max(h,w));ww,hh=round(w*scale),round(h*scale)
    x=cv2.resize(a,(ww,hh),interpolation=cv2.INTER_AREA) if scale<1 else a
    mm=cv2.resize((m>0).astype(np.float32),(ww,hh),interpolation=cv2.INTER_AREA)>0
    pad=((0,(-hh)%8),(0,(-ww)%8));xx=np.pad(x,(*pad,(0,0)),mode='reflect');mask=np.pad(mm,pad,mode='constant')
    with torch.inference_mode():z=model(tensor(xx),torch.from_numpy(mask.astype(np.float32))[None,None].cuda())[0,:,:hh,:ww].permute(1,2,0).cpu().numpy()
    z=cv2.resize(z,(w,h),interpolation=cv2.INTER_LINEAR) if scale<1 else z
    result=a.copy();result[m>0]=np.clip(np.rint(z[m>0]*255),0,255).astype(np.uint8)
    assert np.array_equal(result[m==0],a[m==0]);return result
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert sha(BASE)==BASE_SHA
    protocol=dict(cases=CASES,own_ids=IDS,base_sha256=BASE_SHA,detector_config_sha256=sha(CONFIG),detector_checkpoint_sha256=read(CONFIG)['checkpoint_sha256'],script_sha256=sha(__file__),mask_policy='Published automatic mask image luminance>=128; nearest resize to input if required. Own detector native512 threshold0.1. No hand edits. References never used for inference.',limits=['Author-selected website examples only; assets are 800/1024px high, not original4K files.','Author detector weights unavailable in public repository; this is a mask replay, not full replication.','Author mask visualization resampling and our checkpoint/inference can differ from original paper.','Expert-reference JPEG files can differ in compression/resizing; whole-image MAE is descriptive only, not damage recall or exact clean-ground-truth accuracy.','Full-image1024 and native512 change both context and scale, so effects cannot be attributed solely to context.'],default_changed=False,training=False)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:write(OUT/'protocol.json',protocol)
    detector=NativeZooScratchDetector(CONFIG,'cuda');model=torch.jit.load(str(BASE),map_location='cuda').eval();records=[]
    for rid,inp,maskname,ref,pub in CASES:
        folder=OUT/rid;folder.mkdir(exist_ok=True);a=rgb(DATA/inp);h,w=a.shape[:2]
        maskim=Image.open(DATA/maskname).convert('L');am=(np.array(maskim.resize((w,h),Image.Resampling.NEAREST))>=128).astype(np.uint8)*255
        dm=detector.detect(a);reference=rgb(DATA/ref);refnative=reference.shape[:2]==(h,w);reference=cv2.resize(reference,(w,h),interpolation=cv2.INTER_CUBIC)
        outputs={'author_mask_native512':tiled(model,a,am,np.zeros((h,w),np.float32),False),'own_mask_native512':tiled(model,a,dm,np.zeros((h,w),np.float32),False),'author_mask_global1024':global_repair(model,a,am),'own_mask_global1024':global_repair(model,a,dm)}
        for name,z in outputs.items():save(folder/(name+'.png'),z)
        save(folder/'input.png',a);save(folder/'author_mask.png',am);save(folder/'own_mask.png',dm);save(folder/'reference.png',reference)
        board([a,outputs['author_mask_native512'],outputs['own_mask_native512'],reference],['公开原图','作者自动遮罩＋本地LaMa','我们自动检测＋同一LaMa','专家参考（网页版本）'],folder/'comparison.jpg')
        board([a,overlay(a,am),overlay(a,dm)],['原图','作者公布的自动检测范围','我们的自动检测0.1'],folder/'detection.jpg')
        board([a,outputs['author_mask_native512'],outputs['author_mask_global1024']],['原图','作者遮罩：原尺寸分块','同一遮罩：全图上下文'],folder/'context.jpg')
        if (DATA/pub).exists():
            published=cv2.resize(rgb(DATA/pub),(w,h));board([a,published,outputs['author_mask_native512'],reference],['原图','作者公布的LaMa结果','本地LaMa重算','专家参考'],folder/'published.jpg')
        masks={'author':am,'own':dm};mae=lambda z:float(np.abs(z.astype(np.float32)-reference).mean())
        rec=dict(id=rid,group='public',input=str(DATA/inp),input_sha256=sha(DATA/inp),mask_source=str(DATA/maskname),mask_source_sha256=sha(DATA/maskname),reference_source=str(DATA/ref),reference_sha256=sha(DATA/ref),reference_same_dimensions=refnative,mask_original_size=list(maskim.size),input_size=[w,h],mask_fraction={k:float((m>0).mean()) for k,m in masks.items()},reference_mae={'input':mae(a),**{k:mae(z) for k,z in outputs.items()}},output_sha256={k:sha(folder/(k+'.png')) for k in outputs})
        for k,z in outputs.items():assert np.array_equal(z[masks['author' if k.startswith('author') else 'own']==0],a[masks['author' if k.startswith('author') else 'own']==0])
        write(folder/'record.json',rec);records.append(rec);print('PUBLIC',rid,rec['mask_fraction'],rec['reference_mae'],flush=True)
    for rid in IDS:
        old=PREV/'images'/rid/'recent';r=read(old/'record.json');a=rgb(r['source']);m=np.array(Image.open(old/'mask.png'));assert sha(old/'mask.png')==r['mask_sha256']
        z=global_repair(model,a,m);folder=OUT/rid;folder.mkdir(exist_ok=True);save(folder/'global1024.png',z)
        native=rgb(old/'pretrained.png');balanced=rgb(ROOT/'artifacts/evaluations/repair_balance_20261104/images'/rid/'recent/balanced.png')
        board([a,balanced,native,z],['原图','上一轮平衡方案','已有纯LaMa原尺寸分块','同一自动遮罩：全图LaMa'],folder/'comparison.jpg');board([a,overlay(a,m)],['原图','固定原有自动遮罩'],folder/'detection.jpg')
        rec=dict(id=rid,group='own',source=r['source'],source_sha256=sha(r['source']),mask_path=str(old/'mask.png'),mask_sha256=sha(old/'mask.png'),output_sha256=sha(folder/'global1024.png'),outside_mask_changes=int(np.any(z!=a,2)[m==0].sum()))
        assert rec['outside_mask_changes']==0;write(folder/'record.json',rec);records.append(rec);print('OWN',rid,flush=True)
    write(OUT/'records.json',records)
    body='<h1>公开胶片案例复核与我们的粗划痕对照</h1><p>4个作者公开案例＋8张历史回归照片。没有训练新模型，没有手画推理遮罩。下载文件保存在D盘。</p><p><strong>这是公开自动遮罩复核，不是作者完整检测流程复现，也不是44张数据集评测。</strong>网页资源已缩小且存在JPEG压缩，参考误差不作为准确损伤识别指标。</p><p>作者原项目：<a href="https://daniela997.github.io/FilmDamageSimulator/">FilmDamageSimulator</a></p>'
    for r in records:
        rid=r['id'];body+=f'<article><h2>{rid}</h2><a href="{rid}/comparison.jpg"><img src="{rid}/comparison.jpg"></a><details><summary>自动检测范围</summary><img src="{rid}/detection.jpg"></details>'
        if r['group']=='public':
            body+=f'<details><summary>同一作者遮罩的上下文比较</summary><img src="{rid}/context.jpg"></details>'
            if (OUT/rid/'published.jpg').exists():body+=f'<details><summary>作者公开结果与本地重算</summary><img src="{rid}/published.jpg"></details>'
        body+='</article>'
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>公开胶片案例复核</title><style>body{font:18px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;padding:18px;margin:24px 0}img{width:100%;height:auto}summary{cursor:pointer}</style>'+body,encoding='utf8')
if __name__=='__main__':main()
