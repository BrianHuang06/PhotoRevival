"""Same-mask Telea / big-LaMa review on 50 visually selected existing photos."""
from pathlib import Path
import json,hashlib,sys,time,shutil,collections
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont,ImageOps
from scripts.evaluation.diverse_real50_annotations import ANNOTATIONS
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/diverse_real50_20261029'
MODEL=ROOT/'models/base/lama_review/big-lama.pt'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,v):
    text=json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))
    with p.open('x',encoding='utf8') as f:f.write(text)
def rgb(p):return np.array(Image.open(p).convert('RGB'))
def compose(native,work,mask):
    scaled=np.array(Image.fromarray(work).resize((native.shape[1],native.shape[0]),Image.Resampling.BICUBIC))
    out=native.copy();out[mask>0]=scaled[mask>0];return out
def board(arrays,labels,path,width=300):
    thumbs=[ImageOps.contain(Image.fromarray(a),(width-10,650)) for a in arrays]
    im=Image.new('RGB',(width*len(arrays),max(a.height for a in thumbs)+36),'#faf9f6');d=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    for i,(a,label) in enumerate(zip(thumbs,labels)):im.paste(a,(i*width+5,32));d.text((i*width+5,5),label,font=font,fill='#222')
    im.save(path,quality=94)

def prepare():
    rows=read(OUT/'selected_inputs.json');assert len(rows)==50 and len({r['source_id'] for r in rows})==50
    assert set(ANNOTATIONS)=={r['review_id'] for r in rows}
    assert shutil.disk_usage(ROOT).free>6*2**30
    model_info=read(MODEL.parent/'provenance.json');assert sha(MODEL)==model_info['sha256']
    protocol=dict(question='Across about50 diverse existing damaged photos, what improves with dedicated large-mask completion versus local interpolation?',
      user_request='挑50张左右、涵盖不同破损类型的图片进行修复看效果',
      necessity='Single-image texture-copy trial is not evidence across damage types. This fixed selection tests another repair mechanism under identical assistant selections.',
      evidence=['artifacts/evaluations/manual_left_damage_probe_20261029/findings.json','artifacts/evaluations/texture_patch_repair_probe_20261029/findings.json'],
      selection='Input-only visual screening of140 non-test candidates;50 unique source IDs. Metadata damage labels are weak and visibly error-prone. Detailed input review replaced3 uncertain candidates before any selected-photo outputs.',
      geometry=dict(annotation='512x512 display coordinates, x/y independently mapped back; annotation display stretch only, inference preserves aspect ratio',work='original image fit longest side<=1024, Lanczos RGB, nearest binary mask, no detector',lama_pad='reflect RGB to multiple8, zero mask padding; output unpadded',writeback='bicubic work result back to native size, hard copy only original-size hand mask; outside pixels identical',telea='radius3 on SAME work image and mask as LaMa'),
      scope='Partial assistant intervention masks targeting major visible lesions. Not exhaustive whole-photo labels, not ground truth, not automated detection. Unmarked damage remains; fading/color/blur are not globally corrected.',
      comparison='Unmodified original vs same-selection Telea vs big-LaMa; all50 published, no post-output selection or parameter/seed sweep.',
      labels='Six main visible damage groups assigned by assistant input review; not medical/forensic identification of damage origin.',
      learned_model=model_info,
      limits=dict(photos=50,model_calls=50,variants=2,work_max_side=1024,storage_bytes=1200000000,minimum_free_bytes=5000000000,per_photo_seconds=120),
      script_sha256=sha(Path(__file__)),annotations_sha256=sha(ROOT/'scripts/evaluation/diverse_real50_annotations.py'),selection_sha256=sha(OUT/'selected_inputs.json'),
      validation='Verify source hashes, masks, model hash, finite outputs, exact unchanged outside mask, saved Telea replay, inspect every full comparison and fixed damage crop.',
      success='Qualitative residual damage, unnatural smoothing, structure/identity changes and seams jointly; no clean reference, no objective repair accuracy.',
      decisions='Keep partial gains and failures; no automatic deployment/training or extra matrix.',training_updates=0,product_default_changed=False)
    manifests=[]
    for row in rows:
        rid=row['review_id'];folder=OUT/'images'/rid;folder.mkdir(parents=True,exist_ok=True)
        source=ROOT/'MarkedImages'/row['export_path'];assert sha(source)==row['export_sha256'];a=rgb(source);h,w=a.shape[:2]
        label=ANNOTATIONS[rid];mask=Image.new('L',(512,512));d=ImageDraw.Draw(mask)
        for poly in label['polygons']:d.polygon([tuple(p) for p in poly],fill=255)
        for width,points in label['lines']:d.line([tuple(p) for p in points],fill=255,width=width,joint='curve')
        for ellipse in label['ellipses']:d.ellipse(ellipse,fill=255)
        if rid=='R14':
            previous=ROOT/'artifacts/evaluations/manual_left_damage_probe_20261029'
            assert np.array_equal(a,rgb(previous/'input.png'));mask=Image.open(previous/'manual_mask.png').copy();assert mask.size==(w,h)
        else:mask=mask.resize((w,h),Image.Resampling.NEAREST)
        m=np.array(mask);assert set(np.unique(m))=={0,255};mask.save(folder/'mask.png')
        y,x=np.where(m>0);roi=[max(0,int(x.min())-30),max(0,int(y.min())-30),min(w,int(x.max())+31),min(h,int(y.max())+31)]
        # Fixed detail centered on largest selected component, chosen before any repair.
        n,components,stats,centroids=cv2.connectedComponentsWithStats((m>0).astype(np.uint8),8)
        largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));xx,yy,ww,hh,_=stats[largest]
        cx,cy=xx+ww//2,yy+hh//2;side=min(max(320,int(max(ww,hh))+80),max(w,h),640)
        l=max(0,min(w-side,cx-side//2));t=max(0,min(h-side,cy-side//2));detail=[l,t,min(w,l+side),min(h,t+side)]
        overlay=a.copy();overlay[m>0]=np.rint(a[m>0]*.4+np.array([255,35,20])*.6).astype(np.uint8)
        Image.fromarray(overlay).save(folder/'overlay.jpg',quality=93)
        work=Image.fromarray(a);work.thumbnail((1024,1024),Image.Resampling.LANCZOS);work.save(folder/'input_work.png');mw=mask.resize(work.size,Image.Resampling.NEAREST);mw.save(folder/'mask_work.png')
        preview=Image.fromarray(overlay).resize((512,512));preview.save(folder/'annotation_preview.jpg',quality=93)
        manifests.append(dict(**row,annotation=label,native_size=[w,h],work_size=list(work.size),mask_sha256=sha(folder/'mask.png'),input_work_sha256=sha(folder/'input_work.png'),mask_work_sha256=sha(folder/'mask_work.png'),mask_pixels=int((m>0).sum()),coverage=float((m>0).mean()),display_roi=roi,detail_roi=detail))
    protocol['items']=manifests;protocol['group_counts']=dict(collections.Counter(r['annotation']['group'] for r in manifests));protocol['content_counts']=dict(collections.Counter(r['content_type'] for r in manifests));write(OUT/'protocol.json',protocol)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    for start in range(0,50,10):
        sheet=Image.new('RGB',(1500,660),'#faf9f6');d=ImageDraw.Draw(sheet)
        for k,r in enumerate(manifests[start:start+10]):
            x=k%5*300;y=k//5*330;im=Image.open(OUT/'images'/r['review_id']/'annotation_preview.jpg').resize((300,300));sheet.paste(im,(x,y+28));d.text((x+3,y+2),r['review_id']+' '+r['annotation']['group'],font=font,fill='#222')
        sheet.save(OUT/f'annotation_review_{start//10+1}.jpg',quality=94)
    print(json.dumps(dict(groups=protocol['group_counts'],coverage_min=min(r['coverage'] for r in manifests),coverage_max=max(r['coverage'] for r in manifests)),ensure_ascii=False),flush=True)

def run():
    import torch
    p=read(OUT/'protocol.json');assert read(OUT/'annotation_review.json')['proceed']
    assert sha(Path(__file__))==p['script_sha256'];assert sha(MODEL)==p['learned_model']['sha256']
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(20261029)
    torch.cuda.set_per_process_memory_fraction(.85,0);model=torch.jit.load(MODEL,map_location='cuda').eval()
    records=[];start=time.monotonic()
    for i,r in enumerate(p['items']):
        folder=OUT/'images'/r['review_id'];recordfile=folder/'record.json'
        if recordfile.exists():
            rec=read(recordfile)
            for name,digest in rec['hashes'].items():assert sha(folder/name)==digest
            records.append(rec);continue
        source=ROOT/'MarkedImages'/r['export_path'];assert sha(source)==r['export_sha256']
        for name,key in [('mask.png','mask_sha256'),('input_work.png','input_work_sha256'),('mask_work.png','mask_work_sha256')]:assert sha(folder/name)==r[key]
        native=rgb(source);m=np.array(Image.open(folder/'mask.png'));a=rgb(folder/'input_work.png');mw=np.array(Image.open(folder/'mask_work.png'));h,w=a.shape[:2]
        teleaw=cv2.inpaint(a,mw,3,cv2.INPAINT_TELEA)
        pad_h=(-h)%8;pad_w=(-w)%8
        x=np.pad(a.astype(np.float32)/255,((0,pad_h),(0,pad_w),(0,0)),mode='reflect');mask=np.pad((mw>0).astype(np.float32),((0,pad_h),(0,pad_w)),mode='constant')
        xt=torch.from_numpy(x.transpose(2,0,1).copy())[None].cuda();mt=torch.from_numpy(mask.copy())[None,None].cuda()
        torch.cuda.reset_peak_memory_stats();ts=time.monotonic()
        with torch.inference_mode():y=model(xt,mt)
        assert torch.isfinite(y).all();raw=y[0,:,:h,:w].permute(1,2,0).cpu().numpy();lamaw=np.clip(np.rint(raw*255),0,255).astype(np.uint8)
        seconds=time.monotonic()-ts;assert seconds<p['limits']['per_photo_seconds']
        assert np.array_equal(teleaw[mw==0],a[mw==0])
        # Model may predict outside; native compositor enforces exact protection.
        telea=compose(native,teleaw,m);lama=compose(native,lamaw,m)
        for name,result in [('telea',telea),('lama',lama)]:
            assert np.array_equal(result[m==0],native[m==0]);Image.fromarray(result).save(folder/(name+'.png'))
        Image.fromarray(teleaw).save(folder/'telea_work.png');Image.fromarray(lamaw).save(folder/'lama_raw_work.png')
        overlay=rgb(folder/'overlay.jpg');board([native,overlay,telea,lama],['原图','助手选区（红）','同选区 Telea','同选区 LaMa'],folder/'comparison.jpg',width=340)
        l,t,rr,b=r['detail_roi'];board([z[t:b,l:rr] for z in [native,overlay,telea,lama]],['原图局部','助手选区（红）','Telea','LaMa'],folder/'detail.jpg',width=320)
        rec=dict(review_id=r['review_id'],group=r['annotation']['group'],source_id=r['source_id'],model_seconds=seconds,peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,mask_pixels=r['mask_pixels'],outside_mask_unchanged=True,
          changed_pixels={name:int(np.any(result!=native,axis=2).sum()) for name,result in [('telea',telea),('lama',lama)]},hashes={name:sha(folder/name) for name in ['mask.png','telea.png','lama.png','telea_work.png','lama_raw_work.png','comparison.jpg','detail.jpg']})
        write(recordfile,rec);records.append(rec)
        print(f'{i+1}/50 {r["review_id"]} {seconds:.2f}s GPU {rec["peak_gpu_GiB"]:.2f}GiB',flush=True)
        assert shutil.disk_usage(ROOT).free>p['limits']['minimum_free_bytes']
        del xt,mt,y;torch.cuda.empty_cache()
    write(OUT/'results.json',records);write(OUT/'run_complete.json',dict(status='completed',photos=50,repairs=100,model_calls=50,seconds=time.monotonic()-start,training_updates=0))

def verify():
    p=read(OUT/'protocol.json');records=read(OUT/'results.json');assert len(records)==50
    for r,rec in zip(p['items'],records):
        folder=OUT/'images'/r['review_id'];a=rgb(ROOT/'MarkedImages'/r['export_path']);m=np.array(Image.open(folder/'mask.png'));x=rgb(folder/'input_work.png');mw=np.array(Image.open(folder/'mask_work.png'))
        assert sha(ROOT/'MarkedImages'/r['export_path'])==r['export_sha256']
        for name,digest in rec['hashes'].items():assert sha(folder/name)==digest
        tw=cv2.inpaint(x,mw,3,cv2.INPAINT_TELEA);assert np.array_equal(tw,rgb(folder/'telea_work.png'))
        for name,work in [('telea',tw),('lama',rgb(folder/'lama_raw_work.png'))]:
            result=rgb(folder/(name+'.png'));assert np.array_equal(result,compose(a,work,m));assert np.array_equal(result[m==0],a[m==0])
        assert int((m>0).sum())==r['mask_pixels']
    total=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file());assert total<p['limits']['storage_bytes']
    write(OUT/'verification.json',dict(status='passed',photos=50,saved_repairs_verified=100,telea_exact_replays=50,lama_native_composition_replays=50,outside_mask_unchanged=True,source_hashes_unchanged=True,artifact_bytes=total,model_sha256=sha(MODEL)))
    print('Verified50 photos /100 outputs; source and outside-mask pixels unchanged.',flush=True)

if __name__=='__main__':{'prepare':prepare,'run':run,'verify':verify}[sys.argv[1]]()
