"""Freeze an assistant-reviewed whole-source annotation revision, with honest review scope."""
from pathlib import Path
import json,hashlib,shutil,os,zipfile,argparse
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/work/real_whole_red_20261118'
VERSION='v2'
DATA=BASE/VERSION
AUDIT=ROOT/'artifacts/dataset_audits/real_whole_red_20261118'
OUT=AUDIT/VERSION
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return os.path.relpath(p,OUT).replace('\\','/')
def overlay(rgb,mask):
    a=rgb.astype(float);a[mask]=a[mask]*.45+np.array([255,35,55])*.55
    return Image.fromarray(np.rint(a).astype('uint8'))

NOTES={
'R01':'从旧局部扩展到整张照片；衣服上的横向、斜向划痕和少量头部亮痕。胸针、领口及疑似衣缝忽略。',
'R02':'整图表面亮痕、明显暗色划线与局部磨损；大片低对比腐蚀仍有不确定边界。',
'R03':'补背景、额头暗线、衣服长弧线；排除衬衫、徽章及手部轮廓。',
'R04':'补亮色弧形擦痕和背景暗线；清理领口、翻领及扣子误标。',
'R05':'补背景及衣服的明确损伤；清理下颌、手部和边框误标。',
'R06':'补明显擦痕；五官、衬衫轮廓和难分辨的乳剂云斑保持忽略。',
'R07':'整图明显线状损伤，含上方宽磨损中的明确部分；不将整个模糊带都标正。',
'R08':'补整图亮划痕；衣领、饰物与链条忽略。',
'R09':'补背景斜划痕及暗色痕迹，清理肩膀边缘误标。',
'R10':'补背景裂痕及衣服明确白线；袖褶、帽子、手部和桌面花纹忽略。',
'R11':'旧裁剪之外的背景擦痕；链条和衣领保持忽略。',
'R12':'保留已批准红色，补背景暗色划线及亮痕；清理下颌、衣领边缘。',
'R13':'补背景及躯干斜向磨损；发丝、口袋与衣料边缘保持忽略。',
'R14':'保留已批准红色，补额头、领口前方、衬衫和背景明确暗痕。',
'R15':'补面部暗线、下摆涂划和背景亮划痕；裙子褶皱与条纹不作为划痕。',
'R16':'补窗帘、背景及照片下方跨越裤腿和椅子的长划痕。',
'R18':'仅确认背景左侧几条浅亮细痕；纸面斑驳、面部剥落的类别和边界尚有歧义。',
'R19':'仅保留相框内部背景短痕；清除儿童发际及相框轮廓误标。',
'R20':'补右上方穿过窗户、砖墙及立柱的细亮痕；木板纹理与疑似绳头忽略。',
'R21':'以整张十二联底片为单位，补多格背景细痕；清除底行肩膀误标。',
'R27':'左侧白色折线可能是被摄墙体掉漆，缺少明确照片划痕依据，撤回候选。',
'R28':'补右下横向白线；顶部暗线可能是场景物体，保持忽略。',
'D070':'补右侧明显裂纹及零散可辨短痕；不标香烟、发带、手部轮廓和帘子条纹。',
'D071':'补整图白色裂纹；清除右侧眉毛和袖口边缘误标。',
'D021':'沿整张合影长弧裂纹补宽度，去掉附近孤立颗粒；极淡和极右不稳定片段仍不保证完整。',
'D038':'补天空宽白裂口和深色断裂的可辨区域；清除边框、编号和屋檐；地面黑线性质不明，保持忽略。',
'D005':'补背景亮暗划痕、额头线及格纹衣服上的可辨白划痕；逐条修正定位，排除眉毛、衣褶和椅子高光。',
'N134':'铆钉、车身坑洞与字样属于被摄场景，不作为照片划痕；其他可疑污点忽略。',
'N081':'砖墙真实裂缝和灰缝不作为照片划痕。',
'P039':'树枝、砖缝及文字不作为照片划痕。',
}

def main():
    if (DATA/'dataset.json').exists():raise FileExistsError('Frozen v1 exists; use a new version for changes.')
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    rows=read(BASE/'draft_manifest.json')['items']
    old={r['id']:r for r in read(ROOT/'data/work/real_red_batch_20261118/v2/dataset.json')['items']}
    released=[];web=[];roles=defaultdict(lambda:dict(sources=0,positive_sources=0,pixels=0))
    for r in rows:
        rid=r['id'];rgb=np.array(Image.open(r['source_path']).convert('RGB'));h,w=rgb.shape[:2]
        assert sha(r['source_path'])==r['source_sha256']
        labels=np.array(Image.open(BASE/'draft'/rid/'labels.png'));mask=labels==1
        assert labels.shape==(h,w) and set(np.unique(labels)).issubset({1,255})
        assert np.array_equal(mask,np.array(Image.open(BASE/'draft'/rid/'scratch.png'))>0)
        prev=np.array(Image.open(old[rid]['paths']['full_labels']))==1 if rid in old else np.zeros((h,w),bool)
        assert not np.any(prev&~mask),rid
        dest=DATA/rid;dest.mkdir(exist_ok=True);vis=OUT/rid;vis.mkdir(exist_ok=True)
        for name in ['labels.png','scratch.png']:shutil.copyfile(BASE/'draft'/rid/name,dest/name)
        rgba=np.zeros((h,w,4),np.uint8);rgba[mask]=[255,35,55,255]
        Image.fromarray(rgba).save(dest/'red_only.png')
        current=overlay(rgb,mask);current.save(vis/'overlay.png');overlay(rgb,prev).save(vis/'previous.png')
        small=current.copy();small.thumbnail((600,800));small.save(vis/'overview.jpg',quality=96)
        paths=dict(labels=str(dest/'labels.png'),positive_mask=str(dest/'scratch.png'),red_only=str(dest/'red_only.png'),overlay=str(vis/'overlay.png'))
        note=NOTES.get(rid,'整图审阅未确认明确的照片表面划痕；不作为正常负样本。')
        rec=dict(id=rid,source_id=r['source_id'],source_path=r['source_path'],source_sha256=r['source_sha256'],
                 size=[w,h],role=r['role'],positive_pixels=int(mask.sum()),previous_positive_pixels=int(prev.sum()),
                 added_pixels=int((mask&~prev).sum()),paths=paths,hashes={k:sha(v) for k,v in paths.items()},
                 annotation_status='assistant_reviewed_whole_source_positive_only',human_independent_review=False,
                 unmarked_means='ignore_not_normal',note=note)
        released.append(rec);s=roles[r['role']];s['sources']+=1;s['positive_sources']+=int(mask.any());s['pixels']+=int(mask.sum())
        web.append(dict(id=rid,n=int(mask.sum()),old=int(prev.sum()),note=note,size=[w,h],original=rel(r['source_path']),
                        overlay=f'{rid}/overlay.png',previous=f'{rid}/previous.png',thumb=f'{rid}/overview.jpg',mask=rel(dest/'scratch.png'),red=rel(dest/'red_only.png')))
    summary=dict(sources=len(rows),positive_sources=sum(r['positive_pixels']>0 for r in released),
                 positive_pixels=sum(r['positive_pixels'] for r in released),previous_positive_pixels=sum(r['previous_positive_pixels'] for r in released),
                 added_pixels=sum(r['added_pixels'] for r in released),roles=dict(roles),user_approved_subset_preserved=1036)
    review=dict(scope='38 full source originals, not historical512 crops',whole_image_reviewed_ids=[r['id'] for r in rows],
      native_whole_pair_reviewed_ids=[f'R{i:02d}' for i in range(2,16)]+['D005'],
      native_small_original_overlay_reviewed_ids=['D070','D071'],
      targeted_native_pair_reviewed=[dict(id=rid,xy=xy) for rid,xy in [
      ('R03',[0,0]),('R03',[448,0]),('R03',[0,448]),('R03',[448,448]),('R03',[0,896]),('R03',[448,896]),
      ('R16',[448,1792]),('R16',[896,1792]),('R21',[896,0]),('R21',[896,1792]),('R19',[448,0]),
      ('D005',[0,448]),('D005',[448,448]),('D038',[0,0]),('D038',[1344,0]),('D021',[448,448])]],
      generated_overlapping_tiles=542,all542_individually_reviewed=False,
      coverage_note='全图审阅配合原尺寸小图并排和重点局部复查；不能把生成542块解释为逐块全部核验。没有测得召回率或标注准确率。')
    manifest=dict(version='whole_source_red_'+VERSION+'_20261118',status='whole_source_annotation_round_delivered_not_independent_gold',summary=summary,
       labels={'1':'confirmed positive in this assistant annotation','255':'ignored, including unmarked and ambiguous; not negative'},
       method='Source-only visual judgments, semantic exclusions and traced paths, image ridge/contrast alignment for pixel support; manually revised overlays. No detector predictions as truth.',
       review=review,limitations=['No independent human verification or measured annotation precision/recall.','Not guaranteed zero omissions or exact full boundaries on every mark.','Positive-only partial labels cannot train a balanced detector alone.','Historical source roles and exposure preserved; not blind evaluation data.'],
       training_performed=False,items=released)
    write(DATA/'dataset.json',manifest);write(DATA/'review_ledger.json',review)
    verification=dict(passed=True,checked_sources=38,source_hashes_match=True,source_mask_geometry_match=True,
      labels_only_1_255=True,all_previous_5493_positive_pixels_preserved=summary['previous_positive_pixels']==5493,
      approved_R09_R12_R14_1036_preserved=sum(r['previous_positive_pixels'] for r in released if r['id'] in ['R09','R12','R14'])==1036,
      no_zero_normal_labels=True,scope='Mechanical integrity checks, NOT annotation accuracy or exhaustive visual verification.')
    assert verification['approved_R09_R12_R14_1036_preserved'] and verification['all_previous_5493_positive_pixels_preserved']
    write(DATA/'verification.json',verification)
    instructions='原尺寸整图红色标注 v1\nlabels.png: 1=本轮确认正例，255=忽略。scratch.png:255=正例，0=未选中，0不能作正常负例。red_only.png:透明底纯红标注层。\n本版是助手整图审阅与图像对齐辅助标注，不是独立人工金标准，不保证零漏标。旧3张用户批准的1036像素保留。原来源角色见dataset.json，未训练。\n'
    (DATA/'README.txt').write_text(instructions.replace('v1',VERSION),encoding='utf-8')
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>整图红色标注</title>
<style>*{box-sizing:border-box}body{margin:0;font:16px system-ui;background:#f3f5f7;color:#1f2937}header{padding:20px 26px;background:white;border-bottom:1px solid #ddd}h1{font-size:24px;margin:0 0 8px}p{line-height:1.6;margin:8px 0}main{display:grid;grid-template-columns:160px 1fr;height:calc(100vh - 185px)}aside{overflow:auto;background:#e7ebef;padding:10px}aside button{display:block;width:100%;margin-bottom:10px;background:white;border:2px solid transparent;cursor:pointer;padding:4px;border-radius:8px}aside img{width:100%;height:120px;object-fit:contain}aside .active{border-color:#e8324f}section{min-width:0;display:flex;flex-direction:column}nav{padding:12px;background:white;display:flex;flex-wrap:wrap;gap:8px;align-items:center}button,select{font:inherit;padding:7px 10px}#note{padding:0 16px;font-size:14px}#viewport{flex:1;overflow:auto;padding:16px;text-align:center}#photo{vertical-align:top;max-width:100%;height:auto}.meta{font-size:14px;color:#566171}@media(max-width:700px){main{grid-template-columns:90px 1fr}aside img{height:75px}header{padding:12px}}</style>
<header><h1>整图红色标注 · v1</h1><p>38 张整图审阅；红色是本轮确认的损伤，未标区域保持忽略，不代表正常。可切换原图、上一版和本轮，放大检查。</p><p class="meta">辅助标注，未经独立人工复核，不保证零漏标；未用于训练。38 张原图已审阅，生成的 542 块对照图未逐块全部核验。</p></header>
<main><aside id="list"></aside><section><nav><button id="prev">上一张</button><button id="next">下一张</button><strong id="title"></strong><select id="mode"><option value="overlay">本轮整图标注</option><option value="original">原图</option><option value="previous">上一版局部标注</option><option value="mask">正例掩膜</option><option value="red">纯红透明层</option></select><select id="zoom"><option value="fit">适合窗口</option><option value="1">原尺寸</option><option value="2">放大 2 倍</option></select></nav><p id="note"></p><div id="viewport"><img id="photo" alt="标注对照"></div></section></main>
<script>const rows=__ROWS__;let active=0;const $=s=>document.getElementById(s);function show(){const r=rows[active];$('title').textContent=r.id+' · '+r.n.toLocaleString()+' 像素';$('note').textContent=r.note;$('photo').src=r[$('mode').value];const z=$('zoom').value;$('photo').style.maxWidth=z==='fit'?'100%':'none';$('photo').style.width=z==='fit'?'auto':(r.size[0]*Number(z))+'px';document.querySelectorAll('aside button').forEach((b,i)=>b.classList.toggle('active',i===active));}rows.forEach((r,i)=>{const b=document.createElement('button');const im=document.createElement('img');im.src=r.thumb;im.loading='lazy';im.alt=r.id;b.append(im,document.createTextNode(r.id+(r.n?'':' · 未确认')));b.onclick=()=>{active=i;show()};$('list').append(b)});$('prev').onclick=()=>{active=(active+rows.length-1)%rows.length;show()};$('next').onclick=()=>{active=(active+1)%rows.length;show()};$('mode').onchange=show;$('zoom').onchange=show;document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowRight')$('next').click();if(e.key==='ArrowLeft')$('prev').click();if(e.code==='Space'){e.preventDefault();$('mode').value=$('mode').value==='original'?'overlay':'original';show()}});show();</script></html>'''
    (OUT/'index.html').write_text(html.replace('· v1','· '+VERSION).replace('__ROWS__',json.dumps(web,ensure_ascii=False)),encoding='utf-8')
    for r in web:
        for k in ['original','overlay','previous','thumb','mask','red']:assert (OUT/r[k]).resolve().is_file(),(r['id'],k)
    # Reviewable before/after artifact at whole-image scale, with equal source geometry.
    f=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    for rid in ['R03','D005','D071']:
        r=next(r for r in released if r['id']==rid);ims=[Image.open(r['source_path']).convert('RGB'),Image.open(OUT/rid/'previous.png'),Image.open(OUT/rid/'overlay.png')]
        for im in ims:im.thumbnail((480,680))
        cw=max(im.width for im in ims);ch=max(im.height for im in ims)
        board=Image.new('RGB',(cw*3+32,ch+45),'#f4f5f7');d=ImageDraw.Draw(board)
        for i,(im,label) in enumerate(zip(ims,['原图','上一版：局部核心','本轮：整图红色'])):
            x=i*(cw+12);board.paste(im,(x,45));d.text((x+5,8),label,font=f,fill='#253241')
        board.save(OUT/(rid+'_comparison.jpg'),quality=97)
    with zipfile.ZipFile(OUT/('red_masks_'+VERSION+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in DATA.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(DATA))
    write(BASE/'work_status.json',dict(status='whole_source_annotation_round_delivered',release=str(DATA/'dataset.json'),gallery=str(OUT/'index.html'),summary=summary,
      caveat='38 whole sources reviewed; 542 generated tile files NOT all individually reviewed. Assistant positive-only annotations, not independent human GT.'))
    protocol=read(BASE/'protocol.json');protocol.update(status='whole_source_annotation_round_delivered',release=str(DATA/'dataset.json'),review=review);write(BASE/'protocol.json',protocol)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
