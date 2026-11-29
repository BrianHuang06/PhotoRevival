"""Full-source review workspace. Image morphology proposes candidates, never gold labels."""
from pathlib import Path
import json, hashlib, argparse,sys
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/work/real_whole_red_20261118'
OUT=ROOT/'artifacts/dataset_audits/real_whole_red_20261118'
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def font(n=18):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
def prepare():
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    inv=json.loads((ROOT/'data/work/real_red_batch_20261118/v2/inventory.json').read_text(encoding='utf-8'))['items']
    rows=[]
    for r in inv:
        im=Image.open(r['source_path']).convert('RGB');w,h=im.size
        row=dict(r,whole_size=[w,h],coordinate_system='native full source pixels',review_status='pending')
        rows.append(row)
        thumb=im.copy();thumb.thumbnail((700,900))
        board=Image.new('RGB',(thumb.width+45,thumb.height+35),'white');board.paste(thumb,(45,35));d=ImageDraw.Draw(board)
        d.text((2,2),r['id'],font=font(),fill='black')
        for x in range(0,thumb.width,100):d.text((45+x,10),str(x),fill='black')
        for y in range(0,thumb.height,100):d.text((0,35+y),str(y),fill='black')
        board.save(OUT/(r['id']+'_whole.png'))
        row['overview_scale']=thumb.width/w;row['overview_size']=list(thumb.size)
    write(DATA/'inventory.json',dict(items=rows))
    write(DATA/'protocol.json',dict(scope='All38 full source images, not prior512 crops',status='in_progress',
      user_request='全面标注一下',policy='Only clearly confirmed red regions; uncertain pixels remain255 ignored.',
      method='Source-only full-image/overlapping-tile review, image-morphology candidates plus manual semantic edits and width review. Candidate masks are NOT accepted labels.',
      no_training=True,no_independent_gold_claim=True,prior_v2='partial core draft, not comprehensive annotation'))
    print('38 full sources prepared')

def candidates():
    inv=json.loads((DATA/'inventory.json').read_text(encoding='utf-8'))['items']
    summary=[]
    for r in inv:
        rgb=np.asarray(Image.open(r['source_path']).convert('RGB'));gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        out=DATA/'candidates'/r['id'];out.mkdir(parents=True,exist_ok=True)
        masks=[];records=[]
        for polarity,op in [('bright',cv2.MORPH_TOPHAT),('dark',cv2.MORPH_BLACKHAT)]:
            response=cv2.morphologyEx(gray,op,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
            low=response>=14;high=response>=30
            n,labels,stats,cent=cv2.connectedComponentsWithStats(high.astype('uint8'),8)
            result=np.zeros(gray.shape,bool)
            for i in range(1,n):
                x,y,w,h,area=map(int,stats[i]);length=max(w,h)
                if area<4 or length<6 or area>5000 or area/length>12:continue
                reg=labels[y:y+h,x:x+w]==i
                if np.count_nonzero(high[y:y+h,x:x+w]&reg)<3:continue
                yy,xx=np.where(reg)
                cov=np.cov(np.stack([xx,yy]));ev=np.linalg.eigvalsh(cov)
                ratio=float(ev[-1]/max(ev[0],.25))
                if ratio<3:continue
                result[y:y+h,x:x+w] |= reg
                records.append(dict(polarity=polarity,label=i,box=[x,y,w,h],pixels=area,elongation=ratio))
            result=(cv2.dilate(result.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0)&low
            Image.fromarray(result.astype('uint8')*255).save(out/(polarity+'.png'));masks.append(result)
        write(out/'components.json',dict(status='unreviewed_candidates_not_labels',components=records))
        overlay=rgb.astype(float);overlay[masks[0]]=overlay[masks[0]]*.4+np.array([255,30,50])*.6
        overlay[masks[1]]=overlay[masks[1]]*.4+np.array([20,170,255])*.6
        im=Image.fromarray(np.rint(overlay).astype('uint8'));im.thumbnail((700,900))
        board=Image.new('RGB',(im.width,im.height+32),'white');board.paste(im,(0,32));ImageDraw.Draw(board).text((4,2),r['id']+' 候选，未确认',font=font(),fill='black')
        board.save(OUT/(r['id']+'_candidates.jpg'),quality=95)
        summary.append(dict(id=r['id'],bright_pixels=int(masks[0].sum()),dark_pixels=int(masks[1].sum()),components=len(records)))
    write(DATA/'candidate_summary.json',dict(status='not_annotations',items=summary))
    print(summary)

def ridges():
    from skimage.filters import frangi
    inv=json.loads((DATA/'inventory.json').read_text(encoding='utf-8'))['items']
    for r in inv:
        dest=DATA/'ridge_candidates'/r['id'];dest.mkdir(parents=True,exist_ok=True)
        if (dest/'complete.json').exists():continue
        rgb=np.array(Image.open(r['source_path']).convert('RGB'));gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(float)/255
        masks=[]
        for tone in ['bright','dark']:
            path=dest/(tone+'.png')
            if path.exists():masks.append(np.array(Image.open(path))>0);continue
            f=frangi(gray,sigmas=[.8,1.3,2],black_ridges=tone=='dark')
            seed=f>=.08
            n,lab,stats,_=cv2.connectedComponentsWithStats(seed.astype('uint8'),8)
            good=np.zeros(n,bool)
            for i in range(1,n):
                x,y,w,h,area=stats[i]
                good[i]=area>=4 and max(w,h)>=6 and area/max(w,h)<10
            core=good[lab]
            # Thresholded ridge support supplies visible width; no fixed-width center-line mask.
            support=(f>=.035)&(cv2.dilate(core.astype('uint8'),np.ones((5,5),np.uint8))>0)
            Image.fromarray(support.astype('uint8')*255).save(path);masks.append(support)
        over=rgb.astype(float);over[masks[0]]=over[masks[0]]*.45+np.array([255,35,55])*.55;over[masks[1]]=over[masks[1]]*.45+np.array([30,150,255])*.55
        im=Image.fromarray(np.rint(over).astype('uint8'));im.save(dest/'overlay.png');im.thumbnail((700,900));im.save(OUT/(r['id']+'_ridge.jpg'),quality=95)
        write(dest/'complete.json',dict(status='candidate_not_label',source_sha256=r['source_sha256'],bright=int(masks[0].sum()),dark=int(masks[1].sum())))
        print(r['id'],'ridge candidates ready',flush=True)

def poly_mask(shape,polys,scale):
    out=np.zeros(shape,np.uint8)
    for poly in polys:
        pts=np.rint(np.array(poly)/scale).astype('int32')
        cv2.fillPoly(out,[pts],1)
    return out>0

def draft():
    sys.path.insert(0,str(Path(__file__).parent))
    from real_whole_regions_20261118 import REGIONS,NO_CONFIRMED,RESTORE
    from real_whole_paths_20261118 import apply_paths,erase_normal
    inv=json.loads((DATA/'inventory.json').read_text(encoding='utf-8'))['items']
    prior=json.loads((ROOT/'data/work/real_red_batch_20261118/v2/dataset.json').read_text(encoding='utf-8'))['items'];prior={r['id']:r for r in prior}
    rows=[]
    previous={r['id']:r for r in json.loads((DATA/'draft_manifest.json').read_text(encoding='utf-8'))['items']} if (DATA/'draft_manifest.json').exists() else {}
    for r in inv:
        rid=r['id'];rgb=np.array(Image.open(r['source_path']).convert('RGB'));h,w=rgb.shape[:2];scale=r['overview_scale']
        if SELECT_IDS and rid not in SELECT_IDS:
            rows.append(previous[rid]);continue
        result=np.zeros((h,w),bool);rules=REGIONS.get(rid,{})
        if rid not in NO_CONFIRMED:
            for tone in ['bright','dark']:
                candidate=np.array(Image.open(DATA/'ridge_candidates'/rid/(tone+'.png')))>0
                allowed=poly_mask((h,w),rules[tone],scale) if tone in rules else np.ones((h,w),bool)
                allowed &= ~poly_mask((h,w),rules.get('exclude',[])+rules.get(tone+'_exclude',[]),scale)
                if rid in RESTORE:allowed |= poly_mask((h,w),RESTORE[rid].get(tone,[]),scale)
                result |= candidate&allowed
            # Exclude outer scan border, not an assertion about every margin defect.
            if rid.startswith('R') and int(rid[1:])<=15:
                edge=max(2,round(20/scale));result[:edge]=False;result[-edge:]=False;result[:,:edge]=False;result[:,-edge:]=False
            if rid=='D038':
                from scipy.ndimage import binary_fill_holes
                region=poly_mask((h,w),rules['bright'],scale)
                white=region&(rgb.min(2)>=242)
                result |= binary_fill_holes(white)&region
                cracks=poly_mask((h,w),[
                  [(65,115),(118,120),(124,110),(153,107),(171,113),(187,137),(211,132),(242,153),(277,166),(320,177),(360,185),(421,194),(467,199),(520,210),(600,223),(700,243),(850,269),(1008,285),(1008,293),(850,276),(700,250),(600,230),(520,218),(467,207),(421,202),(360,194),(320,186),(277,175),(242,161),(211,151),(190,145),(171,147),(125,133),(65,125)],
                  [(1725,48),(1745,48),(1950,242),(2047,293),(2047,321),(1938,258)],
                  [(1690,250),(1895,275),(1895,326),(1690,290)]],1.0)
                result |= cracks&(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)<65)
        result |= apply_paths(rgb,rid)
        result = erase_normal(result,rid)
        # Remove the photographic plate outline, not interior abrasion.
        native_inner={'R02':(62,52,761,956),'R03':(39,39,722,937),'R04':(35,45,679,898),
         'R05':(49,35,694,906),'R06':(37,37,701,905),'R07':(30,31,679,873),
         'R08':(29,37,700,917),'R09':(34,33,696,918),'R10':(34,37,709,919),
         'R12':(32,35,698,904),'R13':(46,49,718,918),'R14':(33,39,718,944),
         'R15':(36,33,669,887)}
        if rid in native_inner:
            x0,y0,x1,y1=native_inner[rid];inside=np.zeros((h,w),bool);inside[y0:y1,x0:x1]=True;result &= inside
        old=np.zeros((h,w),bool)
        if rid in prior:
            old=np.array(Image.open(prior[rid]['paths']['full_labels']))==1
            assert old.shape==result.shape
            result |= old
            near=cv2.dilate(old.astype('uint8'),np.ones((7,7),np.uint8))>0
            for tone in ['bright','dark']:
                result |= near&(np.array(Image.open(DATA/'ridge_candidates'/rid/(tone+'.png')))>0)
        if rid=='D021' and old.any():
            # The observed long fracture is continuous; reject isolated nearby dots.
            oy,ox=np.where(old);ux=np.unique(ox);uy=np.array([np.median(oy[ox==x]) for x in ux])
            center=np.interp(np.arange(w),ux,uy)
            slope=np.polyfit(ux[-50:],uy[-50:],1)[0]
            center[ux[-1]+1:]=uy[-1]+slope*(np.arange(ux[-1]+1,w)-ux[-1])
            result &= abs(np.arange(h)[:,None]-center[None,:])<=4
            result |= old
        dest=DATA/'draft'/rid;dest.mkdir(parents=True,exist_ok=True)
        Image.fromarray(result.astype('uint8')*255).save(dest/'scratch.png')
        labels=np.full((h,w),255,np.uint8);labels[result]=1;Image.fromarray(labels).save(dest/'labels.png')
        over=rgb.astype(float);over[result]=over[result]*.45+np.array([255,35,55])*.55;over=Image.fromarray(np.rint(over).astype('uint8'))
        visual=OUT/'draft'/rid;visual.mkdir(parents=True,exist_ok=True)
        over.save(visual/'overlay.png');small=over.copy();small.thumbnail((700,900));small.save(visual/'overview.jpg',quality=95)
        tiles=[]
        for y in range(0,h,448):
            for x in range(0,w,448):
                box=(x,y,min(w,x+512),min(h,y+512));tw,th=box[2]-x,box[3]-y
                tile=Image.new('RGB',(tw*2+12,th+30),'#f5f6f8');d=ImageDraw.Draw(tile)
                d.text((4,2),f'{rid} x={x} y={y} / original | red draft',font=font(16),fill='black')
                tile.paste(Image.fromarray(rgb).crop(box),(0,30));tile.paste(over.crop(box),(tw+12,30))
                name=f'tile_{x}_{y}.png';tile.save(visual/name)
                tiles.append(dict(box=box,file=str(visual/name),review_status='pending'))
        row=dict(r,positive_pixels=int(result.sum()),old_pixels=int(old.sum()),new_pixels=int((result&~old).sum()),
                 status='draft_not_released_pending_native_tile_review',tiles=tiles)
        rows.append(row)
    write(DATA/'draft_manifest.json',dict(status='pending_full_tile_review_not_training_data',items=rows))
    html=['<!doctype html><meta charset="utf-8"><title>整图标注复查中</title><style>body{font:18px system-ui;max-width:1350px;margin:auto;padding:24px}img{max-width:100%}details{margin:20px 0}</style><h1>整图红色标注 · 复查草稿</h1><p>尚未完成逐块核验，不是最终标签。红色为待复查草稿；无色不代表正常。未用于训练。</p>']
    for r in rows:
        rid=r['id'];html.append(f'<h2>{rid} · {r["positive_pixels"]} 候选像素</h2><img loading="lazy" src="draft/{rid}/overview.jpg"><details><summary>原生逐块对照</summary>')
        for tile in r['tiles']:html.append(f'<img loading="lazy" src="draft/{rid}/{Path(tile["file"]).name}">')
        html.append('</details>')
    (OUT/'index.html').write_text('\n'.join(html),encoding='utf-8')
    print('draft images',len(rows),'native tiles',sum(len(r['tiles']) for r in rows),'pixels',sum(r['positive_pixels'] for r in rows))

def local_ridges(rid):
    from skimage.filters import frangi
    import shutil
    r=next(r for r in json.loads((DATA/'inventory.json').read_text(encoding='utf-8'))['items'] if r['id']==rid)
    a=np.array(Image.open(r['source_path']).convert('L'),dtype=float)/255;h,w=a.shape
    dest=DATA/'ridge_candidates'/rid
    for tone in ['bright','dark']:
        shutil.copyfile(dest/(tone+'.png'),dest/(tone+'_global_before_local.png'))
        score=np.zeros(a.shape,np.float32)
        for y in range(0,h,224):
            for x in range(0,w,224):
                y0=max(0,y-16);x0=max(0,x-16);y1=min(h,y+256);x1=min(w,x+256)
                f=frangi(a[y0:y1,x0:x1],sigmas=[.8,1.3,2],black_ridges=tone=='dark',gamma=.025)
                score[y0:y1,x0:x1]=np.maximum(score[y0:y1,x0:x1],f)
        seed=score>=.08;n,lab,stats,_=cv2.connectedComponentsWithStats(seed.astype('uint8'),8);good=np.zeros(n,bool)
        for i in range(1,n):
            x,y,bw,bh,area=stats[i];good[i]=area>=4 and max(bw,bh)>=6 and area/max(bw,bh)<10
        mask=(score>=.035)&(cv2.dilate(good[lab].astype('uint8'),np.ones((5,5),np.uint8))>0)
        Image.fromarray(mask.astype('uint8')*255).save(dest/(tone+'.png'))
    write(dest/'local_alignment_amendment.json',dict(reason='whole-image silhouette contrast suppressed visible clothing scratches',status='candidate_only_pending_review',tile=256,stride=224,gamma=.025))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidates',action='store_true');p.add_argument('--ridges',action='store_true');p.add_argument('--draft',action='store_true');p.add_argument('--ids',nargs='*');p.add_argument('--local');a=p.parse_args();SELECT_IDS=a.ids
    if a.candidates:candidates()
    elif a.ridges:ridges()
    elif a.draft:draft()
    elif a.local:local_ridges(a.local)
    else:prepare()
