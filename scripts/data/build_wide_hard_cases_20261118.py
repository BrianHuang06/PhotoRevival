"""Export partial native supervision from visually selected, source-matched failure examples."""
from collections import Counter
from pathlib import Path
import html,json,os
from mine_wide_failures_20261118 import *
from propose_artefact_wide_20261118 import PROTOCOL

# Coordinates in the native proposal window. Each polygon gates an existing positive
# annotation, or bounds a visibly normal feature for checking the frozen predictions.
WHITE='wide_white_band'
CRACK='wide_crack'
NORMAL='normal_texture'
def pts(s):return [tuple(map(int,x.split(','))) for x in s.split()]
def region(key,cls,sub,coordinates,lo=0,hi=255):
    return dict(key=key,kind=cls,feature=sub,polygon=pts(coordinates),lo=lo,hi=hi)

REVIEWS=[
    region('AF010_crack',CRACK,'贯穿路面的深色裂口','79,0 104,0 111,60 137,93 161,116 169,156 195,223 157,223 136,146 130,113 96,84 83,45',0,53),
    region('AF028_crack',CRACK,'贯穿肖像背景的分叉深裂口','0,67 31,72 89,105 134,122 167,149 191,181 218,181 223,222 185,222 174,178 150,155 119,134 65,117 15,87 0,77',0,52),
    region('AF029_white',WHITE,'纵向乳剂脱落露出浅色底层','26,43 48,44 50,104 46,146 63,209 33,219 29,169',153),
    region('AF059_crack',CRACK,'体育照片竖向撕裂露纸','196,3 207,0 216,82 215,156 203,223 194,223 201,161 201,78',115),
    region('AF068_crack',CRACK,'亮色撕裂贯穿人物旁的暗背景','33,194 100,173 137,166 134,178 98,193 85,205 65,198 39,202',157),
    region('AF071_white',WHITE,'穿过孩子面部的横向纸面露白','10,203 49,199 81,201 119,198 168,198 208,195 210,210 181,215 134,212 94,212 61,216 29,211 9,214',175),
    region('AF076_crack',CRACK,'横向撕口的暗色断面','83,139 153,151 222,182 222,201 151,176 91,157',0,135),
    region('AF082_white',WHITE,'斜穿衣肩的浅色纸基','60,211 98,186 146,166 186,143 216,111 217,159 182,177 131,191 85,209 63,220',140),
    region('AF101_crack',WHITE,'横穿暗背景的白色裂带','0,48 41,55 80,55 111,58 132,58 145,61 140,72 117,71 106,67 53,67 0,63',151),
    region('AF110_crack',CRACK,'嘴角旁竖向亮裂','145,50 152,60 151,111 149,152 142,187 137,189 139,155 142,110',150),
    region('AF111_crack',CRACK,'从黑背景穿至灰背景的亮裂','16,201 39,175 66,137 93,97 118,58 111,79 89,119 68,148 42,190 20,218',170),
    region('AF108_crack',CRACK,'合影中部纵向开裂','120,0 130,0 144,74 148,117 147,167 153,218 143,221 135,157 133,93',0,163),
    region('pos003',CRACK,'玻璃底片斜裂','0,60 57,0 66,0 5,69 0,71'),
    region('pos004',CRACK,'肖像底板右下角斜裂','95,143 112,113 143,77 143,89 123,109 105,143'),
    region('pos006',CRACK,'跨入底片左上角的斜裂','25,141 55,98 98,53 122,33 127,33 94,71 58,107 32,143'),
    region('pos007',CRACK,'肖像背景弯曲暗裂','77,0 85,0 90,24 108,48 113,75 105,75 101,52 84,27'),
    region('pos013',CRACK,'底片底部折裂','0,34 45,76 86,117 95,136 83,130 49,94 0,49'),
    region('pos022',CRACK,'暗色弧形裂纹','12,143 61,89 101,53 120,20 115,48 99,68 68,96 23,143'),
    region('pos026',CRACK,'背景亮色斜向撕痕','38,0 70,12 101,28 134,54 119,48 90,35 68,21 40,10'),
    region('pos036',CRACK,'发际附近亮色分叉撕痕','44,73 71,56 101,42 103,53 81,62 55,79'),
    region('pos037',CRACK,'底边处分叉亮裂','0,67 12,88 33,105 59,113 69,125 74,143 61,143 54,121 30,113 10,102 0,86'),
    region('pos038',CRACK,'横穿肖像上部的亮裂','0,46 67,33 111,23 108,32 67,42 0,58'),
    region('pos039',CRACK,'合影长裂的深色段','0,81 53,50 143,0 143,9 67,51 0,94'),
    region('neg000',NORMAL,'深色衣服的外轮廓','126,0 143,0 143,120 135,105 130,36'),
    region('neg006',NORMAL,'白领口与深色衣服的接缝','1,118 24,104 41,90 39,103 12,127 1,133'),
    region('neg007',NORMAL,'衣服上的椭圆形饰件','4,92 13,88 27,92 25,109 14,128 4,120'),
    region('neg031',NORMAL,'圆形纽扣','102,54 112,51 119,53 120,66 109,71 103,67'),
    region('neg054',NORMAL,'相纸下沿编号笔画','1,91 141,91 141,121 1,121'),
    region('neg056',NORMAL,'建筑墙板表面斑驳纹理','19,15 62,20 71,53 18,52'),
    region('neg061',NORMAL,'设备照片左侧手写编号','0,42 21,49 23,90 18,125 1,132',0,125),
    region('AF010_n0',NORMAL,'人物衣袖的竖向条纹','50,68 69,67 89,104 87,139 69,138 68,97'),
    region('AF104_n0',NORMAL,'连续重复的相纸压纹','27,17 132,17 131,114 31,117'),
    region('AF104_n1',NORMAL,'暗部仍然可见的蜂窝状纸纹','12,15 101,12 101,115 11,115'),
    region('neg064',NORMAL,'支架的白色杆件','19,0 67,0 137,133 124,141 47,21 37,77'),
    region('neg065',NORMAL,'斜向绷紧的支撑线','13,143 45,92 112,0 120,0 64,81 23,143'),
    region('neg067',NORMAL,'纸面手写花体字','3,22 143,22 143,139 3,139'),
    region('neg069',NORMAL,'横书笔画','1,15 143,15 143,75 1,75'),
    region('neg095',NORMAL,'砖墙照片上的数字 327','3,24 120,24 120,75 3,75',0,127),
    region('neg096',NORMAL,'深色书写笔画','7,21 139,8 139,61 65,75 7,66',0,95),
    region('neg097',NORMAL,'砖面内部的灰调颗粒','31,25 117,25 117,115 31,115'),
    region('neg099',NORMAL,'树干边缘','70,32 86,39 104,109 91,115'),
    region('neg100',NORMAL,'店铺招牌印刷字','12,0 131,0 131,34 12,34'),
    region('neg102',NORMAL,'格纹袖子下部与背景的交界','44,141 70,67 74,65 55,132 51,143'),
]

def make_mask(shape,vertices):
    out=np.zeros(shape,'uint8')
    cv2.fillPoly(out,[np.array(vertices,'int32')],1)
    return out.astype(bool)

def frame(x,y,w,h):
    cw=min(512,w);ch=min(512,h)
    x=int(np.clip(x-cw//2,0,w-cw));y=int(np.clip(y-ch//2,0,h-ch))
    return (x,y,x+cw,y+ch)

def tint(a,m,color):
    b=a.copy();b[m]=b[m]*.48+np.array(color)*.52
    return b

def run():
    DATA.mkdir(parents=True,exist_ok=True)
    old={r['id']:r for r in read(ORIG)['items']}
    ap=read(PROTOCOL);af={r['review_id']:r for r in ap['train']}
    props={r['key']:r for path in ['native_proposals.json','af_proposals.json','af_normal.json'] for r in read(AUD/path)}
    decisions=REVIEWS.copy()
    # Five nonoverlapping views of D038's continuous band, in native source coordinates.
    for k in range(5):
        x=k*448;w=min(448,2048-x);key=f'D038_band_{k}'
        props[key]=dict(id='D038',x=x,y=160,side=w,height=426)
        decisions.append(region(key,WHITE,'横贯天空并向下折返的宽白带',f'0,0 {w-1},0 {w-1},425 0,425',224))
    collected=[];skipped=[];boards=[]
    assert not {r['id'] for r in ap['train']}&{r['id'] for r in ap['validation']}
    for cid in dict.fromkeys(props[d['key']]['id'] for d in decisions):
        external=cid in af;r=af[cid] if external else old[cid]
        src=ROOT/r['image'] if external else Path(r['source_path'])
        src_hash=r['image_sha256'] if external else r['source_sha256']
        assert sha(src)==src_hash
        annotation=ROOT/r['annotation'] if external else Path(r['paths']['positive_mask'])
        anno_hash=sha(annotation)
        assert anno_hash==(r['annotation_sha256'] if external else r['hashes']['positive_mask'])
        if external:
            assert cid not in {r['review_id'] for r in ap['validation']}
        md=AUD/'masks'/cid if external else REPAIR/'outputs'/cid
        xx=[]
        for arm in ('old_auto','new_auto'):
            f=md/(arm+'_mask.png')
            expected=read(md/'record.json')['mask_sha256'][arm] if external else read(md/(arm+'.json'))['mask_sha256']
            assert sha(f)==expected
            xx.append(mask(f))
        a=np.asarray(Image.open(src).convert('RGB'));ann=np.array(Image.open(annotation))
        h,w=a.shape[:2];assert a.shape[:2]==ann.shape==xx[0].shape==xx[1].shape
        already=np.zeros((h,w),'uint8')
        for d in [d for d in decisions if props[d['key']]['id']==cid]:
            key=d['key'];p=props[key];x,y=p['x'],p['y'];k=p['side'];ey=min(y+p.get('height',k),h);ex=min(x+k,w)
            s=np.s_[y:ey,x:ex];rgb=a[s];lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            inside=make_mask(lum.shape,d['polygon'])&(lum>=d['lo'])&(lum<=d['hi'])
            normal=d['kind']==NORMAL
            if normal and external:
                ref=(cv2.erode((ann[s]==0).astype('uint8'),np.ones((9,9),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0)&(xx[0][s]|xx[1][s])
            elif external:
                ref=np.isin(ann[s],[1,2,7,9] if d['kind']==WHITE else [7,9])
            elif normal:
                ref=(cv2.dilate((ann[s]>0).astype('uint8'),np.ones((7,7),'uint8'))==0)&(xx[0][s]|xx[1][s])
            else:ref=ann[s]>0
            support=ref&inside
            if not normal:
                # Remove label slivers that cannot contain a native 5px-wide disk locally.
                support=cv2.morphologyEx(support.astype('uint8'),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
            support &= already[s]==0
            oldsel,newsel=[m[s]&support for m in xx]
            count=int(support.sum());errors=[int(m.sum()) if normal else int((support&~m).sum()) for m in (oldsel,newsel)]
            if max(errors)<8:
                skipped.append(dict(key=key,n=count,errors=errors,reason='少于 8 个可确认错误像素'));continue
            already[s][support]=1
            yy,xxx=np.nonzero(support);mid=(int((xxx.min()+xxx.max())//2)+x,int((yy.min()+yy.max())//2)+y)
            box=frame(*mid,w,h);x0,y0,x1,y1=box
            roi=np.zeros((y1-y0,x1-x0),'uint8')+255
            roi[y+yy-y0,x+xxx-x0]=int(not normal)
            assert (roi!=255).sum()==count
            dest=DATA/'patches'/key;dest.mkdir(parents=True,exist_ok=True)
            exports={'input':a[y0:y1,x0:x1],'labels':roi,'old':xx[0][y0:y1,x0:x1].astype('uint8')*255,'new':xx[1][y0:y1,x0:x1].astype('uint8')*255}
            paths={};hashes={}
            for name,img in exports.items():
                file=dest/(name+'.png');Image.fromarray(img).save(file);paths[name]=file.relative_to(DATA).as_posix();hashes[name]=sha(file)
            role='train' if external else r['role']
            row=dict(key=key,id=cid,source_id=r['id'] if external else r['source_id'],role=role,kind=d['kind'],feature=d['feature'],source=str(src),source_sha256=src_hash,source_annotation=str(annotation),annotation_sha256=anno_hash,provenance='ARTeFACT' if external else 'project',bbox_xyxy=list(box),review_xyxy=[x,y,ex,ey],paths=paths,hashes=hashes,labeled_pixels=count,old_error=errors[0],new_error=errors[1],both_error=int((oldsel&newsel if normal else support&~oldsel&~newsel).sum()))
            collected.append(row)
            panels=[rgb,tint(rgb,support,[72,210,97] if normal else [250,65,54]),tint(rgb,xx[0][s],[45,198,235]),tint(rgb,xx[1][s],[45,198,235])]
            board=Image.fromarray(np.hstack(panels));board.thumbnail((1400,360))
            path=AUD/'cases'/(key+'.jpg');path.parent.mkdir(exist_ok=True);board.save(path,quality=93)
            boards.append((key,board))
    write(DATA/'dataset.json',dict(schema={'0':'confirmed normal','1':'confirmed surface damage','255':'ignore'},thresholds=read(AUD/'masks/D038/record.json')['thresholds'],path_base='dataset.json parent',items=collected))
    for role in sorted({r['role'] for r in collected}):
        (DATA/(role+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in collected if r['role']==role),encoding='utf8')
    write(AUD/'discarded.json',skipped)
    image_list(boards,'accepted',2,400,110,12)
    return collected

if __name__=='__main__':run()
