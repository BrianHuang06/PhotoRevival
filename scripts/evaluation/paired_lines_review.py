"""Original-only review focus, followed by anonymized paired display in a separate stage."""
import secrets
from paired_lines_protocol import OUT,read,write,sha,np,cv2,Image,ImageDraw
from pathlib import Path

# Source-only inspection. Indexes are one-based in the original-window sheets.
FOCUS=[
(2,'normal','眼部和帽饰'),(5,'normal','织物花纹'),(2,'other','背景斑点'),(5,'normal','尖拱镂空'),
(3,'normal','岩层边缘'),(2,'other','暗背景细小亮点'),(0,'scratch','右上暗背景内孤立斜细痕'),
(4,'normal','粗糙石墙'),(1,'scratch','左侧灰背景斜向浅痕'),(5,'normal','相框合页'),
(3,'normal','袖褶'),(2,'scratch','肩右方灰背景的斜亮细线'),(3,'normal','人物与桶沿'),
(2,'normal','肩线与衣领'),(3,'other','深色袖子上的浅斑'),(4,'normal','椅背高光'),
(2,'normal','石窗竖线'),(2,'normal','屋顶及烟囱'),(3,'normal','墙板接缝'),
(5,'normal','格裙细线'),(2,'scratch','右侧人像肩上背景的短浅横痕'),(5,'normal','窗棂和砖缝'),
(1,'normal','藤枝与石块'),(4,'normal','栅门细线'),(1,'normal','教堂尖顶'),
(4,'normal','袖褶和流苏'),(5,'normal','细枝分叉'),(3,'normal','雕像基座'),
(2,'normal','马颈和鬃毛'),(3,'other','衣面淡色弧线，来源不确定'),(3,'normal','水面和岩岸'),
(5,'normal','交叠树枝'),(5,'normal','拱门浮雕与文字'),(1,'normal','树枝和山脊'),
(2,'normal','塔顶轮廓'),(3,'normal','服装轮廓'),(4,'normal','衣服与胸针'),
(2,'other','浅色天空中椭圆形暗印'),(2,'normal','神庙柱列')]


def lock():
    rows=read(OUT/'fresh_pool.json')
    cases=read(OUT/'eval_protocol.json')['cases'];fresh=[r for r in cases if r['group']=='fresh']
    assert [r['id'] for r in fresh]==[r['id'] for r in rows] and len(fresh)==len(FOCUS)
    f={}
    for r,(i,kind,feature) in zip(fresh,FOCUS):
        f[r['id']]=dict(kind=kind,feature=feature,box=r['windows'][i-1] if i else [505,30,160])
    for r in cases:
        if r['group']=='artefact_scratch':
            a=np.asarray(Image.open(r['label']))
            u=cv2.boxFilter((a==4).astype('float32'),-1,(160,160))
            u[:80]=0;u[-80:]=0;u[:,:80]=0;u[:,-80:]=0
            y,x=np.unravel_index(u.argmax(),u.shape)
            f[r['id']]=dict(kind='scratch',feature='独立公开划痕标注最密集处',box=[int(x)-80,int(y)-80,160])
    write(OUT/'visual_focus.json',f)
    key={}
    for k in f:
        a=['fusion','candidate'];secrets.SystemRandom().shuffle(a);key[k]=a
    dest=OUT/'blind_key.json'
    if not dest.exists():write(dest,key)


def boards(group=None,strict=False):
    cases=read(OUT/'eval_protocol.json')['cases'];focus=read(OUT/'visual_focus.json');key=read(OUT/'blind_key.json')
    extra=read(OUT/'plate_lock.json');cases=cases+extra['cases'];focus.update(extra['focus'])
    prior=read(OUT/'prior28_lock.json');cases=cases+prior['cases'];focus.update(prior['focus'])
    if strict:key=read(OUT/'strict_visual_key.json')
    rows=[];wholes=[];differences=[]
    for c in cases:
        cid=c['id']
        if cid not in focus or (group and c['group']!=group) or (strict and cid not in key):continue
        d=OUT/'outputs'/cid;arms=key[cid]
        if not all((d/(k+'.json')).exists() for k in arms):continue
        if strict and read(d/'candidate.json')['hash']==read(d/'candidate_fixed.json')['hash']:continue
        ims=[Image.open(c['input']).convert('RGB')]+[Image.open(d/(k+'.png')).convert('RGB') for k in arms]
        a,b,n=[np.asarray(pic).astype('int16') for pic in ims]
        delta=np.maximum(np.abs(a-b).mean(2),np.abs(a-n).mean(2))
        s=160;h,w=delta.shape
        f=cv2.boxFilter(delta.astype('float32'),-1,(s,s));f[:80]=0;f[-80:]=0;f[:,:80]=0;f[:,-80:]=0
        y,x=np.unravel_index(f.argmax(),f.shape)
        x0,y0,s=focus[cid]['box']
        row=Image.new('RGB',(960,180),'white');whole=Image.new('RGB',(660,224),'white')
        for j,im in enumerate(ims):
            thumb=im.copy();thumb.thumbnail((218,202));whole.paste(thumb,(220*j,20));label=cid+' '+['input','A','B'][j]
            ImageDraw.Draw(whole).text((j*220,1),label,fill='black')
            for l,(xx,yy) in enumerate([(x0,y0),(int(np.clip(x-80,0,w-s)),int(np.clip(y-80,0,h-s)))]):
                xx0=(j+3*l)*160;row.paste(im.crop((xx,yy,xx+s,yy+s)),(xx0,20))
                ImageDraw.Draw(row).text((xx0,1),label,fill='black')
        rows.append(row);wholes.append(whole)
        # This supplementary visual panel locates a difference between arms even
        # when their largest common edit is identical.
        dist=np.abs(b-n).mean(2).astype('float32')
        power=cv2.boxFilter(dist,-1,(96,96));power[:48]=0;power[-48:]=0;power[:,:48]=0;power[:,-48:]=0
        yy,xx=np.unravel_index(power.argmax(),power.shape);xx=int(np.clip(xx-48,0,w-96));yy=int(np.clip(yy-48,0,h-96))
        detail=Image.new('RGB',(768,211),'white');pen=ImageDraw.Draw(detail)
        for j,p in enumerate(ims):
            detail.paste(p.crop((xx,yy,xx+96,yy+96)).resize((192,192),Image.Resampling.NEAREST),(192*j,19))
            pen.text((192*j+1,1),cid+' '+['input','A','B'][j],fill='black')
        amp=Image.fromarray(np.clip(dist[yy:yy+96,xx:xx+96]*4,0,255).astype('uint8'))
        detail.paste(amp.resize((192,192),Image.Resampling.NEAREST),(576,19));pen.text((577,1),'|A-B| x4',fill='black')
        differences.append(detail)
    for name,panels in [('blind',rows),('blind_whole',wholes),('blind_detail',differences)]:
        for i in range(0,len(panels),5):
            w,h=panels[i].size;b=Image.new('RGB',(w,h*len(panels[i:i+5])),'white')
            for j,p in enumerate(panels[i:i+5]):b.paste(p,(0,j*h))
            prefix=name+('_strict' if strict else '')+('_'+group if group else '')
            b.save(OUT/f'{prefix}_{i}.jpg',quality=96)


if __name__=='__main__':
    import sys
    boards(sys.argv[2] if len(sys.argv)>2 else None,'strict' in sys.argv) if 'boards' in sys.argv else lock()
