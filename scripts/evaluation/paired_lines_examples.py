"""Illustrative native crops for fixed historical cases and paired improvements/regressions."""
from paired_lines_protocol import OUT,ROOT,BASE,read,write,np,cv2,Image,ImageDraw
from score_paired_lines import im,mask
from PIL import ImageFont


def font(s):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',s)


def generate():
    rr=[read(p) for p in (OUT/'outputs').glob('*/score.json')]
    assert sum(r['group']=='materials' for r in rr)==250 and sum(r['group']=='expanded' for r in rr)==96
    rr.sort(key=lambda r:r['id'])
    cases={c['id']:c for c in read(OUT/'eval_protocol.json')['cases']}
    for c in read(OUT/'plate_lock.json')['cases']:cases[c['id']]=c
    for c in read(OUT/'prior28_lock.json')['cases']:cases[c['id']]=c
    chosen=[]
    for r in rr:
        if r['id'] in {'material_tex037_v00_light','material_tex047_v00_light','material_tex056_v00_dark','material_tex116_v00_dark','material_tex173_v00_light','material_tex240_v00_dark'}:
            chosen.append((r,'visible','历史固定例'))
    for group,title in [('materials','原素材'),('expanded','扩展组')]:
        rows=[r for r in rr if r['group']==group]
        for k,name in [('visible','破损'),('normal','正常区')]:
            order=sorted(rows,key=lambda r:r['candidate'][k]-r['fusion'][k])
            for r,label in [(order[0],'改善最多'),(order[-1],'退步最多')]:chosen.append((r,k,title+name+label))
    pics=[];manifest=[];highlight=[]
    for r,k,description in chosen:
        c=cases[r['id']];d=OUT/'outputs'/r['id'];y=im(c['input']);o=im(d/'fusion.png');a=im(d/'candidate.png');q=im(c['target'])
        v=mask(c['mask'] if c['group']=='materials' else c['visible'])
        n=(im(c['alpha'],'L')==0)&mask(c['trusted_reference'])
        if k=='normal':field=(np.abs(a.astype('int16')-q)-np.abs(o.astype('int16')-q)).mean(2)*n
        else:field=(((a.astype('float32')-q)**2)-((o.astype('float32')-q)**2)).mean(2)*v
        if r['candidate'][k]<r['fusion'][k]:field=-field
        width=144
        f=cv2.boxFilter(field.astype('float32'),-1,(width,width));f[:72]=0;f[-72:]=0;f[:,:72]=0;f[:,-72:]=0
        yy,xx=np.unravel_index(f.argmax(),f.shape);x=int(np.clip(xx-72,0,y.shape[1]-width));z=int(np.clip(yy-72,0,y.shape[0]-width))
        row=Image.new('RGB',(768,242),'white');pen=ImageDraw.Draw(row)
        pen.text((2,0),description+'　'+r['id'],font=font(16),fill='black')
        for j,(image,name) in enumerate(zip([y,o,a,q],['破损输入','旧融合修复','同窗标注修复','合成前参考'])):
            p=Image.fromarray(image[z:z+144,x:x+144]).resize((192,192),Image.Resampling.NEAREST)
            row.paste(p,(j*192,25))
            pen.text((j*192+2,219),name,font=font(13),fill='black')
        pics.append(row)
        if k=='visible' and description!='历史固定例':highlight.append(row)
        manifest.append(dict(id=r['id'],kind=k,selection=description,box=[x,z,width],delta=r['candidate'][k]-r['fusion'][k]))
    def save(name,ps):
        w,h=ps[0].size;b=Image.new('RGB',(w,h*len(ps)),'white')
        for i,p in enumerate(ps):b.paste(p,(0,h*i))
        b.save(OUT/name,quality=96)
    for i in range(0,len(pics),4):save(f'paired_review_{i}.jpg',pics[i:i+4])
    save('paired_examples.jpg',highlight)
    write(OUT/'example_selection.json',manifest)
    # These locations were visible in the original and in the anonymous assessment.
    rows=[]
    for cid,box,note in [('loc_2016815159',(28,710,188,790),'左下签名字迹'),('loc_2016818060',(222,600,382,680),'文字附近的裂线'),('cma_162779',(500,38,660,118),'深色背景斜痕')]:
        c=cases[cid];d=OUT/'outputs'/cid
        row=Image.new('RGB',(768,178),'white');pen=ImageDraw.Draw(row)
        pen.text((2,0),note+'　'+cid,font=font(16),fill='black')
        for j,(p,s) in enumerate([(c['input'],'输入'),(d/'fusion.png','旧融合'),(d/'candidate.png','同窗标注')]):
            a=Image.open(p).convert('RGB').crop(box).resize((256,128),Image.Resampling.NEAREST)
            row.paste(a,(j*256,26));pen.text((j*256+2,155),s,font=font(14),fill='black')
        rows.append(row)
    save('real_examples.jpg',rows)


if __name__=='__main__':generate()
