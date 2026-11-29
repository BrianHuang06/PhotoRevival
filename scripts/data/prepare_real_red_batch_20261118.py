"""Source-only inspection and reproducible manual positive-only annotation export."""
from pathlib import Path
import argparse
import sys
import hashlib
import json
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/work/real_red_batch_20261118'
OUT=ROOT/'artifacts/dataset_audits/real_red_batch_20261118'
OLD=ROOT/'data/work/real_scratch_assistant_v1_20261022'

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def font(n): return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)

def prepare():
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for r in read(OLD/'dataset.json')['items']:
        rows.append(dict(id=r['sample_id'],input=str(ROOT/r['crop_image_path']),source_path=str(ROOT/r['image_path']),
                         source_id=r['source_id'],crop_origin_xy=r['roi'][:2],role=r['partition'],
                         historical_dataset_id=r['dataset_id'],historical_notes=r['notes'],
                         original_source_sha256=r['export_sha256']))
    p=read(ROOT/'artifacts/evaluations/context_fusion_20261116/protocol_v2.json')
    for r in read(p['eval_parent_protocol'])['cases']:
        if r['group']=='real':
            rows.append(dict(id=r['id'].removeprefix('real_'),input=r['input'],source_path=r['input'],
                             source_id=r['source'],crop_origin_xy=[0,0],role='existing_real_diagnostic_only',
                             source_identity_status='historical_source_id' if r['source'] else 'provenance_to_resolve_no_training'))
    for r in rows:
        im=Image.open(r['input']).convert('RGB');r['size']=list(im.size);r['input_sha256']=sha(r['input']);r['source_sha256']=sha(r['source_path'])
        if 'original_source_sha256' in r: assert r['source_sha256']==r['original_source_sha256']
    write(DATA/'inventory.json',dict(items=rows))
    write(DATA/'protocol.json',dict(date='2026-11-18',authorization='User delegates real scratch annotation after approving red-only examples.',
          scope='Screen all30 historical crops and8 current real diagnostic images; annotate only visually clear scratch portions.',
          labels={'1':'assistant-confirmed scratch positive','255':'unreviewed or uncertain, ignore'},
          positive_only=True,no_normal_negatives_added=True,no_model_predictions_for_labels=True,
          method='Manual native-coordinate polygons or variable-width traced segments, visually reviewed. No snapping, dilation or blanket thresholds.',
          preserve_approved_examples=True,preserve_historical_source_roles=True,
          no_training_or_model_changes=True,claim_limit='Partial positive supervision; not dense ground truth, whole-photo recall or blind evaluation.',
          inventory_sha256=sha(DATA/'inventory.json')))
    for start in range(0,30,4):
        board=Image.new('RGB',(1040,1090),'#f4f5f7');d=ImageDraw.Draw(board)
        for j,r in enumerate(rows[start:start+4]):
            x=(j%2)*520;y=(j//2)*545
            d.text((x+4,y+3),r['id'],font=font(20),fill='black')
            board.paste(Image.open(r['input']).convert('RGB'),(x+4,y+29))
        board.save(OUT/f'screen_{start//4:02d}.jpg',quality=95)
    for r in rows[30:]:
        im=Image.open(r['input']).convert('RGB');im.thumbnail((900,900),Image.Resampling.LANCZOS)
        im.save(OUT/(r['id']+'_overview.png'))
    print('Prepared',len(rows),'source-only inspection records')

def zoom(rid,box,scale):
    rows={r['id']:r for r in read(DATA/'inventory.json')['items']}
    im=Image.open(rows[rid]['input']).convert('RGB').crop(box)
    crop=im.resize((im.width*scale,im.height*scale),Image.Resampling.NEAREST)
    out=Image.new('RGB',(crop.width+48,crop.height+30),'white');out.paste(crop,(48,30));d=ImageDraw.Draw(out)
    tick=10 if max(im.size)<180 else 25
    for x in range((box[0]+tick-1)//tick*tick,box[2],tick):
        px=48+(x-box[0])*scale;d.text((px,2),str(x),fill='black');d.line((px,24,px,29),fill='red')
    for y in range((box[1]+tick-1)//tick*tick,box[3],tick):
        py=30+(y-box[1])*scale;d.text((0,py),str(y),fill='black');d.line((42,py,47,py),fill='red')
    path=OUT/f'{rid}_zoom_{box[0]}_{box[1]}.png';out.save(path);print(path)

def trace_mask(size, strokes):
    w,h=size;mask=np.zeros((h,w),bool)
    for stroke in strokes:
        for a,b in zip(stroke['points'],stroke['points'][1:]):
            ax,ay,aw=a;bx,by,bw=b
            assert 0<=ax<w and 0<=ay<h and 0<=bx<w and 0<=by<h and min(aw,bw)>0
            pad=max(aw,bw)/2+1
            x0=max(0,int(min(ax,bx)-pad));x1=min(w,int(max(ax,bx)+pad)+1)
            y0=max(0,int(min(ay,by)-pad));y1=min(h,int(max(ay,by)+pad)+1)
            yy,xx=np.mgrid[y0:y1,x0:x1]
            vx,vy=bx-ax,by-ay;den=vx*vx+vy*vy
            assert den>0
            t=np.clip(((xx-ax)*vx+(yy-ay)*vy)/den,0,1)
            dist2=(xx-(ax+t*vx))**2+(yy-(ay+t*vy))**2
            mask[y0:y1,x0:x1] |= dist2 <= ((aw+t*(bw-aw))/2)**2
    return mask

def build():
    sys.path.insert(0,str(Path(__file__).parent))
    from real_red_geometry_20261118 import GEOMETRY,EXCLUSIONS
    rows=read(DATA/'inventory.json')['items']
    approved_path=ROOT/'artifacts/dataset_audits/real_annotation_red_only_20261118/annotations.json'
    approved=read(approved_path)
    approved_map={r['source']:r for r in approved['items']}
    release=dict(status='pending_visual_review',date='2026-11-18',annotation_origin='assistant_manual_red_only',
                 labels={'1':'positive scratch','255':'unreviewed or uncertain: ignore'},
                 source_count_screened=len(rows),unmarked_is_not_normal=True,normal_pixels=0,
                 complete_photo_annotation=False,independent_human_ground_truth=False,
                 historical_source_roles_preserved=True,training_started=False,
                 method='Manual vector geometry; conservative visible portions. Not full scratch boundaries.',
                 approved_example_manifest_sha256=sha(approved_path),items=[])
    review_rows=[]
    for r in rows:
        rid=r['id'];assert sha(r['input'])==r['input_sha256'] and sha(r['source_path'])==r['source_sha256']
        im=Image.open(r['input']).convert('RGB');w,h=im.size
        strokes=GEOMETRY.get(rid,[])
        if REFINED:
            from prepare_real_scratch_assistant import trace_core
            gray=np.asarray(im).astype('float32').mean(2)
            pos=np.zeros((h,w),bool)
            for stroke in strokes:
                assert stroke['tone'] in ('bright','dark')
                settings=dict(points=[p[:2] for p in stroke['points']],corridor_width=16 if rid=='R03' else 10,
                              polarity=stroke['tone'],min_contrast=8,core_min_contrast=8 if stroke['tone']=='bright' else 6,
                              core_width=1,profile_side_distance=3.5)
                core=trace_core(gray,settings)
                # The bounded corridor is an alignment aid, not a positive label.
                corridor=trace_mask(im.size,[dict(points=[[x,y,settings['corridor_width']] for x,y,_ in stroke['points']])])
                core &= corridor
                stroke['alignment']=dict(settings,method='local transverse contrast DP within manually reviewed trajectory; 1px positive core only')
                pos |= core
        else:
            pos=trace_mask(im.size,strokes)
        provenance=None
        if rid in approved_map:
            ref=approved_map[rid];refpath=approved_path.parent/ref['id']/'scratch.png'
            assert sha(refpath)==ref['files']['scratch.png']
            prior=np.asarray(Image.open(refpath))>0
            assert prior.shape==pos.shape
            pos |= prior
            provenance=dict(id=ref['id'],mask_path=str(refpath),mask_sha256=sha(refpath),positive_polygons=ref['positive'])
        if not pos.any():
            assert rid in EXCLUSIONS,rid
            review_rows.append(dict(id=rid,decision='no_positive_selected_not_a_negative_example',note=EXCLUSIONS[rid],role=r['role']))
            continue
        labels=np.full((h,w),255,np.uint8);labels[pos]=1
        dest=DATA/'samples'/rid;dest.mkdir(parents=True,exist_ok=True)
        im.save(dest/'image.png')
        Image.fromarray(pos.astype('uint8')*255).save(dest/'scratch.png')
        Image.fromarray(labels).save(dest/'labels.png')
        full=Image.open(r['source_path']).convert('RGB');x,y=r['crop_origin_xy']
        assert np.array_equal(np.asarray(full.crop((x,y,x+w,y+h))),np.asarray(im))
        fl=np.full((full.height,full.width),255,np.uint8);fl[y:y+h,x:x+w]=labels
        Image.fromarray(fl).save(dest/'full_labels.png')
        rgb=np.asarray(im).astype(float);rgb[pos]=rgb[pos]*.45+np.array([255,40,60])*.55
        overlay=Image.fromarray(np.rint(rgb).astype('uint8'))
        visual=OUT/rid;visual.mkdir(exist_ok=True);overlay.save(visual/'overlay.png')
        assert np.array_equal(np.asarray(overlay)[~pos],np.asarray(im)[~pos])
        # A full native-sized pair is retained; the web page can zoom without resampling labels.
        panel=Image.new('RGB',(w*2+16,h+40),'#f4f5f7');panel.paste(im,(0,40));panel.paste(overlay,(w+16,40))
        d=ImageDraw.Draw(panel);d.text((5,4),rid+' 原图',font=font(20),fill='black');d.text((w+21,4),'仅红色正例',font=font(20),fill='black')
        panel.save(visual/'native_pair.png')
        # Every trace gets a local original/overlay comparison, not just a global thumbnail.
        parts=[]
        for j,stroke in enumerate(strokes):
            pts=np.array(stroke['points']);pad=12
            box=(max(0,int(pts[:,0].min())-pad),max(0,int(pts[:,1].min())-pad),min(w,int(pts[:,0].max())+pad+1),min(h,int(pts[:,1].max())+pad+1))
            parts.append(dict(id=f'trace_{j+1:02d}',box=box,tone=stroke['tone']))
        if provenance:
            ref=approved_map[rid];parts.append(dict(id='approved',box=ref['box'],tone='dark' if rid=='R12' else 'bright'))
        for part in parts:
            box=tuple(part['box']);cw,ch=box[2]-box[0],box[3]-box[1]
            scale=min(5,max(1,int(min(620/cw,650/ch))));ww,hh=cw*scale,ch*scale
            pair=Image.new('RGB',(ww*2+16,hh+35),'#f4f5f7');d=ImageDraw.Draw(pair)
            d.text((4,2),rid+' / '+part['id'],font=font(16),fill='black')
            pair.paste(im.crop(box).resize((ww,hh),Image.Resampling.NEAREST),(0,35))
            pair.paste(overlay.crop(box).resize((ww,hh),Image.Resampling.NEAREST),(ww+16,35))
            pair.save(visual/(part['id']+'.png'))
        item=dict(r,annotation_strokes=strokes,approved_lineage=provenance,
                  positive_pixels=int(pos.sum()),ignored_pixels=int((~pos).sum()),
                  annotation_parts=parts,paths={name:str(dest/(name+'.png')) for name in ['image','labels','scratch','full_labels']},
                  hashes={p.name:sha(p) for p in dest.glob('*.png')})
        release['items'].append(item)
        review_rows.append(dict(id=rid,decision='positive_partial_annotation',role=r['role'],positive_pixels=int(pos.sum()),
                               note='Only red geometry retained; all other pixels ignored.'))
    release['positive_source_count']=len(release['items'])
    release['positive_pixels']=sum(r['positive_pixels'] for r in release['items'])
    release['manual_trace_count']=sum(len(r['annotation_strokes']) for r in release['items'])
    release['retained_approved_examples']=len(approved_map)
    release['counts_by_role']={role:dict(sources=sum(r['role']==role for r in release['items']),pixels=sum(r['positive_pixels'] for r in release['items'] if r['role']==role)) for role in sorted({r['role'] for r in rows})}
    if REFINED:
        release['method']='New manually selected trajectories are aligned within bounded local corridors to conservative 1-pixel contrast cores, then visually reviewed. User-approved three masks retained exactly. Not full-width boundaries.'
        release['alignment_helper_path']=str(ROOT/'scripts/data/prepare_real_scratch_assistant.py')
        release['alignment_helper_sha256']=sha(release['alignment_helper_path'])
    write(DATA/'dataset.json',release);write(DATA/'screening.json',dict(items=review_rows))
    html=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>真实划痕红色标注集</title>',
          '<style>body{font:17px system-ui;max-width:1400px;margin:30px auto;padding:0 20px;background:#f4f5f7;color:#243040}img{max-width:100%;background:white}summary{cursor:pointer;padding:12px;background:#e4eaf3}section{margin:30px 0}p{line-height:1.7}a{color:#145db0}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}button{padding:8px;margin:5px}</style>',
          '<h1>真实划痕红色标注集 · 第一批</h1>',
          f'<p>筛查 {len(rows)} 份输入；{release["positive_source_count"]} 份含正例，共 {release["positive_pixels"]} 个标记像素。保留已确认的 3 处试标，新增 {release["manual_trace_count"]} 条助手描画轨迹。</p>',
          '<p>只有红色为划痕。未标区域全部忽略，不能当正常；本批不是整图完整标注，不宣称独立人工真值。未训练模型。原图/叠图均可点击查看原尺寸。</p>']
    if REFINED:html.append('<p>复查纠正：新增细痕使用局部图像对比辅助校准，保留保守的 1 像素核心；不是完整宽度标注。最初手工坐标存在偏移的版本已保存但不采用。已确认的三处红色掩膜逐像素未变。</p>')
    for r in release['items']:
        rid=r['id']
        html += [f'<section><h2>{rid} · {r["positive_pixels"]} 像素 · {r["role"]}</h2>',
                 f'<a href="{rid}/native_pair.png"><img loading="lazy" src="{rid}/native_pair.png"></a>',
                 '<details><summary>逐条局部放大复查</summary>']
        for part in r['annotation_parts']:
            name=part['id'];html.append(f'<p>{name} · {part["tone"]}</p><a href="{rid}/{name}.png"><img loading="lazy" src="{rid}/{name}.png"></a>')
        html.append('</details></section>')
    html.append('<h2>未选正例的输入</h2><p>以下不导出全黑负例，不表示整张照片无破损。</p><ul>')
    for r in review_rows:
        if r['decision'].startswith('no_positive'):html.append(f'<li>{r["id"]}：{r["note"]}</li>')
    html.append('</ul></html>');(OUT/'index.html').write_text('\n'.join(html),encoding='utf-8')
    print(json.dumps({k:release[k] for k in ['positive_source_count','positive_pixels','manual_trace_count','counts_by_role']},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--build',action='store_true');p.add_argument('--refine',action='store_true');p.add_argument('--zoom');p.add_argument('--box',nargs=4,type=int);p.add_argument('--scale',type=int,default=3)
    a=p.parse_args()
    REFINED=a.refine
    if REFINED:
        old_data=DATA;DATA=DATA/'v2';OUT=OUT/'v2';DATA.mkdir(exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
        write(DATA/'inventory.json',read(old_data/'inventory.json'))
        protocol=read(old_data/'protocol.json')
        protocol['amendment']='Native overlay inspection found coordinate misalignment on narrow traces; preserve manual v1, use bounded local contrast alignment for new1px cores. Approved3 masks unchanged. No detector predictions or training.'
        protocol['method']='Manually selected semantic trajectory plus bounded contrast alignment, conservative 1px cores, visual re-review.'
        write(DATA/'protocol.json',protocol)
    if a.prepare:prepare()
    if a.zoom:zoom(a.zoom,tuple(a.box),a.scale)
    if a.build:build()
