"""Image-reviewed dark scratch segments paired with existing structure negatives."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.training import refine_segformer_structures as previous

read,write,sha,rgb,gray=previous.read,previous.write,previous.sha,previous.rgb,previous.gray
OUT=ROOT/'artifacts/evaluations/segformer_paired_dark_20261024'
DATA=ROOT/'data/work/segformer_paired_dark_20261024'
DEFINITIONS={
 'R04':{'paths':[[[340,246],[360,252],[380,269],[400,289],[420,314],[440,335],[459,360],[472,386],[482,411]],
                  [[446,298],[464,289],[484,282],[509,273]]],
        'search_radius':12,'normal_boxes':[],
        'note':'空白背景长弯曲暗痕及右上斜向暗痕；细线中心只在人工指定走廊中接受局部可见暗对比，亮边与其他颗粒忽略。'},
 'R13':{'paths':[[[24,185],[30,183],[58,174],[88,164],[109,159]],
                  [[53,220],[82,232],[121,242],[165,248]]],
        'search_radius':12,'normal_boxes':[[0,0,512,512]],
        'note':'非场景结构的空白背景斜线与下方弯折暗线，主体衣物和口袋边未知；仅沿用旧已核查面部正常小块。'}
}


def make_positive(image,definition):
    # A continuous dark center path corrects approximate hand coordinates.
    # This uses image contrast only, never a detector response or eval labels.
    luminance=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    background=cv2.medianBlur(luminance,15)
    contrast=background.astype(np.int16)-luminance.astype(np.int16)
    mask=np.zeros((512,512),bool)
    for points in definition['paths']:
        points=np.asarray(points,float);axis=int(np.argmax(np.ptp(points,axis=0)));other=1-axis
        points=points[np.argsort(points[:,axis])]
        domain=np.arange(round(points[0,axis]),round(points[-1,axis])+1)
        expected=np.interp(domain,points[:,axis],points[:,other]);radius=definition['search_radius'];offsets=np.arange(-radius,radius+1)
        cross=np.rint(expected[:,None]).astype(int)+offsets
        ys,xs=(cross,np.broadcast_to(domain[:,None],cross.shape)) if axis==0 else (np.broadcast_to(domain[:,None],cross.shape),cross)
        assert min(ys.min(),xs.min())>=0 and max(ys.max(),xs.max())<512
        cost=-np.clip(contrast[ys,xs],0,60).astype(float)+.04*offsets[None,:]**2
        accumulated=cost[0].copy();backs=[]
        for i in range(1,len(domain)):
            delta=cross[i,:,None]-cross[i-1,None,:];slope=expected[i]-expected[i-1]
            transitions=accumulated[None,:]+.8*(delta-slope)**2
            transitions[np.abs(delta)>4]=np.inf
            back=np.argmin(transitions,axis=1);backs.append(back);accumulated=cost[i]+transitions[np.arange(len(offsets)),back]
        chosen=[int(np.argmin(accumulated))]
        for back in reversed(backs):chosen.append(int(back[chosen[-1]]))
        chosen=list(reversed(chosen));centers=cross[np.arange(len(domain)),chosen]
        for q,c in zip(domain,centers):
            for v in range(c-1,c+2):
                x,y=(q,v) if axis==0 else (v,q)
                if contrast[y,x]>=10:mask[y,x]=True
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    keep=np.array([False]+[stats[i,cv2.CC_STAT_AREA]>=16 for i in range(1,count)])
    return keep[labels]


def prepare():
    assert not (OUT/'protocol.json').exists(), 'Preserve labels once training protocol is frozen'
    p=previous.check();old={r['id']:r for r in read(previous.previous.pilot.OLD)['items']}
    full={r['sample_id']:r for r in read(ROOT/'data/work/real_scratch_assistant_v1_20261022/dataset.json')['items']}
    real={r['id']:r for r in p['real_train']};font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18);items=[]
    for sid,definition in DEFINITIONS.items():
        row=old[sid];assert row['partition']=='train'
        assert row['source_id'] not in {r['source_id'] for rows in p['evaluation'].values() for r in rows}
        assert row['source_id'] not in {r['source_id'] for r in p['real7']+p['synthetic_confirmation']+p['train']}
        image=rgb(ROOT/row['image']);original_label=gray(ROOT/row['label']);x,y,w,h=row['roi'];source=ROOT/full[sid]['image_path']
        assert (w,h)==(512,512) and np.array_equal(image,rgb(source)[y:y+h,x:x+w])
        assert sha(ROOT/row['image'])==row['image_sha256'] and sha(ROOT/row['label'])==row['label_sha256'] and sha(source)==full[sid]['export_sha256']
        base=gray(real[sid]['label']) if sid in real else np.full((512,512),255,np.uint8)
        if sid not in real:
            known=previous.previous.pilot.box_mask(definition['normal_boxes'])&(original_label==0);base[known]=0
        positive=make_positive(image,definition)
        assert positive.any() and not (positive&(base==0)).any()
        label=base.copy();label[positive]=1
        folder=DATA/sid;folder.mkdir(parents=True,exist_ok=True)
        Image.fromarray(label).save(folder/'labels.png');Image.fromarray(positive.astype(np.uint8)*255).save(folder/'added_positive.png')
        display=image.copy();display[label==0]=np.rint(.5*display[label==0]+.5*np.array([0,215,225])).astype(np.uint8);display[positive]=[255,40,55]
        board=Image.new('RGB',(1024,548),(22,29,38));d=ImageDraw.Draw(board)
        d.text((5,5),sid+' 原始512像素',font=font,fill='white');d.text((517,5),'红：新增暗痕核心；青：已知正常',font=font,fill='white')
        board.paste(Image.fromarray(image),(0,36));board.paste(Image.fromarray(display),(512,36));board.save(OUT/'review'/f'{sid}_labels.png')
        # Fixed field containing all new segments, not selected by prediction.
        pts=np.array([xy for path in definition['paths'] for xy in path]);left,top=pts.min(axis=0)-12;right,bottom=pts.max(axis=0)+13
        box=(max(0,int(left)),max(0,int(top)),min(512,int(right)),min(512,int(bottom)))
        parts=[Image.fromarray(image).crop(box),Image.fromarray(display).crop(box)];size=(parts[0].width*3,parts[0].height*3)
        zoom=Image.new('RGB',(2*size[0],size[1]+32),(22,29,38));zd=ImageDraw.Draw(zoom)
        for i,part in enumerate(parts):zoom.paste(part.resize(size,Image.Resampling.NEAREST),(i*size[0],32));zd.text((i*size[0]+5,4),'原像素3倍最近邻'+(' 标签' if i else ''),font=font,fill='white')
        zoom.save(OUT/'review'/f'{sid}_detail.png')
        items.append({'id':sid,'source_id':row['source_id'],'content_group':full[sid]['content_group'],'partition':'train','source_path':str(source),'source_sha256':full[sid]['export_sha256'],
                      'roi':row['roi'],'image':str(ROOT/row['image']),'image_sha256':row['image_sha256'],'old_label':str(ROOT/row['label']),'old_label_sha256':row['label_sha256'],
                      'label':str(folder/'labels.png'),'label_sha256':sha(folder/'labels.png'),'added_positive':str(folder/'added_positive.png'),'added_positive_sha256':sha(folder/'added_positive.png'),
                      'base_label':real[sid]['label'] if sid in real else None,'base_label_sha256':real[sid]['label_sha256'] if sid in real else None,
                      'positive_pixels':int((label==1).sum()),'new_positive_pixels':int((positive&(base!=1)).sum()),'normal_pixels':int((label==0).sum()),'definition':definition,'detail_box':list(box)})
    write(OUT/'dataset.json',{'schema':'reviewed_dark_scratch_segments_v1','items':items,'script_sha256':sha(__file__),
         'construction':'handselected background paths; monotonic dark-center dynamic path within12px, median15 contrast, smoothness0.8 and offset0.04; accept center+/-1px with contrast>=10, remove components<16px; final3x nearest review required; no detector scores used',
         'labels':{'0':'reviewed normal','1':'sparse visible scratch core','255':'unknown'},'independent_ground_truth':False,'old_data_overwritten':False})
    print('New dark segments',[(r['id'],r['new_positive_pixels'],r['normal_pixels']) for r in items],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('prepare',));args=ap.parse_args();prepare()
