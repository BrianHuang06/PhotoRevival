"""Render new manual, partial scratch annotation examples; never train or alter v1."""
from pathlib import Path
import json
import hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/dataset_audits/real_annotation_preview_20261118'
BASE = ROOT / 'data/work/real_scratch_assistant_v1_20261022'
SPECS = [('R09', (215, 360, 260, 410), 8),
         ('R12', (420, 130, 512, 230), 5),
         ('R14', (170, 430, 290, 495), 5),
         ('R17', (60, 135, 115, 195), 6)]

# New manual polygons traced from the original native pixels and enlarged views.
# Coordinates refer to the historical 512-pixel crop, not the display scale.
# These do not import any historical mask or model prediction.
EXAMPLES = [
    dict(id='P01', source='R09', title='衣服上的短亮划痕', box=[215,360,260,410],
         reason='孤立亮线具有连续折转轨迹；沿清楚可见的宽度描边，淡尾部和灰色边缘留待确认。',
         positive=[[[231,394],[231,391],[232,388],[235,385],[238,383],[241,380],
                    [244,378],[246,376],[247,376],[247,378],[245,380],[242,382],
                    [240,385],[239,387],[237,389],[235,390],[233,392],[232,394]]],
         uncertain=[[[230,396],[230,391],[231,387],[234,384],[237,382],[240,379],
                     [243,377],[245,374],[248,375],[249,377],[247,380],[244,382],
                     [242,385],[240,388],[238,390],[235,392],[233,396]]]),
    dict(id='P02', source='R12', title='背景上的斜向暗划痕', box=[420,130,512,230],
         reason='结合整张照片，暗线穿过背景且不沿人物结构。本例只标框内这一段，较淡的过渡边缘不强判。',
         positive=[[[420,208],[429,201],[440,191],[450,182],[460,174],[470,165],
                    [480,156],[490,146],[500,137],[507,130],[511,130],[504,139],
                    [494,150],[484,160],[474,169],[464,178],[454,186],[444,195],
                    [433,204],[423,213],[420,214]]],
         uncertain=[[[420,206],[428,199],[439,189],[449,180],[459,172],[469,163],
                     [479,154],[489,144],[499,135],[504,130],[511,130],[511,134],
                     [506,141],[496,152],[486,162],[476,171],[466,180],[456,188],
                     [446,197],[435,206],[425,215],[420,217]]]),
    dict(id='P03', source='R14', title='跨过衣服的长亮划痕', box=[170,430,290,495],
         reason='先追踪整条亮痕，再标框内清楚的主要分支。线宽随原图变化；相邻碎斑、弱支线和末端不并入。',
         positive=[[[210,451],[213,453],[216,455],[219,457],[222,459],[225,460],
                    [228,462],[228,463],[225,463],[222,462],[219,461],[216,459],
                    [214,457],[212,455],[210,453]],
                   [[228,462],[232,463],[235,464],[239,466],[243,467],[247,469],
                    [251,470],[255,472],[258,473],[262,476],[266,478],[270,481],
                    [274,485],[277,487],[275,487],[271,484],[267,481],[264,479],
                    [260,477],[257,475],[253,473],[249,472],[245,470],[241,469],
                    [237,467],[234,466],[231,465],[228,464]],
                   [[230,465],[233,467],[236,468],[239,470],[241,471],[242,473],
                    [244,475],[243,475],[240,473],[239,472],[237,471],[235,469],
                    [232,468],[230,467]]],
         uncertain=[[[207,447],[212,448],[217,451],[222,453],[227,456],[232,459],
                     [237,461],[242,464],[247,466],[252,468],[257,470],[262,473],
                     [267,477],[272,481],[277,485],[281,489],[283,492],[279,492],
                     [274,490],[269,487],[264,484],[260,482],[256,480],[252,478],
                     [248,476],[243,474],[238,471],[233,468],[228,466],[223,464],
                     [218,462],[214,460],[211,457],[209,454]]]),
    dict(id='P04', source='R17', title='草丛白线：暂不认定为划痕', box=[60,135,115,195],
         reason='放大后很像亮划痕，但整图语境也支持枯草或植物反光。整段标为不确定，不能当划痕或正常负例。',
         positive=[],
         uncertain=[[[64,189],[65,185],[69,181],[70,175],[73,169],[79,165],
                     [85,159],[92,154],[96,149],[97,144],[101,141],[105,141],
                     [108,144],[108,148],[104,153],[99,158],[94,163],[88,168],
                     [83,173],[80,179],[75,184],[70,189]]]),
]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def font(size):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', size)

def raster(polygons, size=(512,512)):
    im = Image.new('L', size, 0)
    d = ImageDraw.Draw(im)
    for poly in polygons:
        d.polygon([tuple(p) for p in poly], fill=255)
    return np.asarray(im) > 0

def build():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = json.loads((BASE / 'dataset.json').read_text(encoding='utf-8'))
    sources = {r['sample_id']: r for r in previous['items']}
    manifest = dict(date='2026-11-18', status='assistant_manual_preview_not_training_release',
                    scope='Three selected scratch segments and one ambiguous example; not complete photo masks.',
                    label_values={'1':'assistant-confirmed visible scratch portion','255':'unknown or unreviewed'},
                    method='New manual polygons from native pixels; no model scores, snapping, dilation, or old masks.',
                    independence='Historical inspected sources, not blind data; assistant judgments, not human gold.',
                    training_started=False, items=[])
    for spec in EXAMPLES:
        record = sources[spec['source']]
        src = ROOT / record['crop_image_path']
        assert sha(src) == record['hashes']['crop_image_path']
        im = Image.open(src).convert('RGB')
        full_path = ROOT / record['image_path']
        full = Image.open(full_path).convert('RGB')
        assert sha(full_path) == record['export_sha256']
        x,y,w,h = record['roi']
        assert np.array_equal(np.asarray(full.crop((x,y,x+w,y+h))), np.asarray(im))
        pos = raster(spec['positive'])
        uncertain = raster(spec['uncertain']) & ~pos
        box = tuple(spec['box'])
        roi = np.zeros(pos.shape, dtype=bool)
        roi[box[1]:box[3], box[0]:box[2]] = True
        assert not np.any((pos | uncertain) & ~roi)
        labels = np.full(pos.shape, 255, dtype=np.uint8)
        labels[pos] = 1
        folder = OUT / spec['id']
        folder.mkdir(exist_ok=True)
        im.save(folder / 'context.png')
        Image.fromarray(labels).save(folder / 'labels.png')
        Image.fromarray((pos*255).astype('uint8')).save(folder / 'scratch.png')
        Image.fromarray((uncertain*255).astype('uint8')).save(folder / 'uncertain.png')
        full_labels = np.full((full.height,full.width),255,dtype=np.uint8)
        full_labels[y:y+h,x:x+w] = labels
        Image.fromarray(full_labels).save(folder / 'full_labels.png')
        rgb = np.asarray(im).astype(float)
        rgb[pos] = rgb[pos]*.48 + np.array([255,55,70])*.52
        rgb[uncertain] = rgb[uncertain]*.48 + np.array([255,190,35])*.52
        overlay = Image.fromarray(np.rint(rgb).astype('uint8'))
        overlay.save(folder / 'overlay.png')
        im.crop(box).save(folder / 'detail_original.png')
        overlay.crop(box).save(folder / 'detail_overlay.png')
        board = Image.new('RGB',(1320,620),(246,247,250))
        d = ImageDraw.Draw(board)
        d.text((24,16),spec['id']+'  '+spec['title'],font=font(26),fill=(25,30,40))
        for xx,label in [(24,'原图位置'),(450,'局部原图'),(878,'本次标注')]:
            d.text((xx,65),label,font=font(20),fill=(55,65,80))
        context = im.copy()
        cd=ImageDraw.Draw(context)
        cd.rectangle(box,outline=(60,150,255),width=2)
        board.paste(context.resize((400,400),Image.Resampling.LANCZOS),(24,105))
        scale = min(400/(box[2]-box[0]),400/(box[3]-box[1]))
        target = (round((box[2]-box[0])*scale),round((box[3]-box[1])*scale))
        for xx,patch in [(450,im.crop(box)),(878,overlay.crop(box))]:
            board.paste(patch.resize(target,Image.Resampling.NEAREST),(xx+(400-target[0])//2,105+(400-target[1])//2))
        d.text((24,526),'红色：明确划痕    黄色：不确定 / 边界待确认    无色：未标注，不等于正常',font=font(20),fill=(45,50,60))
        d.text((24,561),'仅标所选片段；不是整张照片的完整掩膜。标注来自助手判读，尚未独立复核。',font=font(18),fill=(70,75,90))
        board.save(OUT / f"{spec['id']}_comparison.png")
        item = dict(spec, source_id=record['source_id'], source_path=record['image_path'],
                    source_sha256=sha(full_path), native_crop_path=record['crop_image_path'],
                    crop_sha256=sha(src), crop_origin_xy=[x,y],
                    positive_pixels=int(pos.sum()),uncertain_pixels=int(uncertain.sum()),
                    ignored_pixels=int((labels==255).sum()), normal_pixels=0,
                    files={p.name:sha(p) for p in folder.glob('*.png')})
        manifest['items'].append(item)
    (OUT / 'annotations.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>真实划痕试标</title>',
            '<style>body{font:17px system-ui;background:#f6f7fa;color:#202532;max-width:1380px;margin:32px auto;padding:0 20px}img{max-width:100%}section{margin:36px 0}a{color:#165eaa}p{line-height:1.7}.note{background:#fff1ca;padding:16px}</style>',
            '<h1>真实划痕试标 · 2026-11-18</h1><p>3 处明确划痕片段 + 1 处不确定例，来自 4 张项目真实照片。新画的多边形，不复用旧掩膜、不依赖模型预测。</p>',
            '<p class="note">红色为助手判定的明确划痕，黄色为不确定区域。无色区域未标注，不能当正常。仅供审阅，不是完整真值或训练发布版；没有启动训练。</p>']
    for spec in EXAMPLES:
        sid=spec['id']
        html.extend([f'<section><h2>{sid} {spec["title"]}</h2><p>{spec["reason"]}</p>',
                     f'<img src="{sid}_comparison.png"><p><a href="{sid}/detail_original.png">原尺寸局部</a> · <a href="{sid}/detail_overlay.png">局部叠图</a> · <a href="{sid}/scratch.png">划痕二值掩膜</a> · <a href="{sid}/uncertain.png">疑难区域掩膜</a> · <a href="{sid}/labels.png">部分标签</a></p></section>'])
    html.append('<p>标签：1=明确划痕，255=忽略；本批没有正常负例。严禁把 labels&gt;0 当划痕，严禁把二值掩膜的黑色全当正常。完整坐标与来源见 <a href="annotations.json">标注记录</a>。</p></html>')
    (OUT / 'index.html').write_text('\n'.join(html),encoding='utf-8')
    print(json.dumps([{k:i[k] for k in ['id','source','positive_pixels','uncertain_pixels']} for i in manifest['items']],ensure_ascii=False))

def inspect():
    OUT.mkdir(parents=True, exist_ok=True)
    for rid, box, scale in SPECS:
        im = Image.open(BASE / 'crops/images' / f'{rid}.png').convert('RGB')
        crop = im.crop(box).resize(((box[2]-box[0])*scale, (box[3]-box[1])*scale), Image.Resampling.NEAREST)
        board = Image.new('RGB', (crop.width+40, crop.height+28), 'white')
        board.paste(crop, (40, 28))
        d = ImageDraw.Draw(board)
        for x in range((box[0]+9)//10*10, box[2], 10):
            px = 40+(x-box[0])*scale
            d.text((px, 3), str(x), fill='black')
            d.line((px, 22, px, 27), fill='red')
        for y in range((box[1]+9)//10*10, box[3], 10):
            py = 28+(y-box[1])*scale
            d.text((0, py), str(y), fill='black')
            d.line((34, py, 39, py), fill='red')
        board.save(OUT / f'{rid}_inspect.png')

if __name__ == '__main__':
    inspect()
    build()
