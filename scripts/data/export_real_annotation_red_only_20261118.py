"""Export the user-approved red regions, preserving the original review artifact."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'artifacts/dataset_audits/real_annotation_preview_20261118'
OUT = ROOT / 'artifacts/dataset_audits/real_annotation_red_only_20261118'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def font(size):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', size)

def main():
    previous = json.loads((SRC / 'annotations.json').read_text(encoding='utf-8'))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(date='2026-11-18', status='user_accepted_red_regions_only',
                    user_instruction='就这样吧，然后只保留你的红色部分',
                    annotation_origin='assistant_manual_annotation_user_accepted_preview_not_independent_ground_truth',
                    scope='Three selected segments, not complete photo annotation.',
                    labels={'1':'selected red scratch pixels','255':'all other pixels ignored'},
                    normal_pixels=0, training_started=False,
                    lineage_manifest=str(SRC / 'annotations.json'),
                    lineage_sha256=sha(SRC / 'annotations.json'),
                    excluded_examples=['P04: no confirmed red pixels'], items=[])
    checks = []
    for old in previous['items']:
        if old['positive_pixels'] == 0:
            continue
        sid = old['id']
        folder = OUT / sid
        folder.mkdir(exist_ok=True)
        for name in ['context.png','labels.png','scratch.png','full_labels.png','detail_original.png']:
            assert sha(SRC / sid / name) == old['files'][name]
            shutil.copyfile(SRC / sid / name, folder / name)
        im = Image.open(folder / 'context.png').convert('RGB')
        mask = np.asarray(Image.open(folder / 'scratch.png')) > 0
        labels = np.asarray(Image.open(folder / 'labels.png'))
        assert np.array_equal(labels == 1, mask)
        assert np.all(labels[~mask] == 255)
        assert int(mask.sum()) == old['positive_pixels']
        rgb = np.asarray(im).astype(float)
        rgb[mask] = rgb[mask]*.48 + np.array([255,55,70])*.52
        overlay = Image.fromarray(np.rint(rgb).astype('uint8'))
        assert np.array_equal(np.asarray(overlay)[~mask], np.asarray(im)[~mask])
        overlay.save(folder / 'overlay.png')
        box = tuple(old['box'])
        overlay.crop(box).save(folder / 'detail_overlay.png')
        board = Image.new('RGB',(1320,620),(246,247,250))
        d = ImageDraw.Draw(board)
        d.text((24,16),sid+'  '+old['title'],font=font(26),fill=(25,30,40))
        for xx,title in [(24,'原图位置'),(450,'局部原图'),(878,'仅保留红色划痕')]:
            d.text((xx,65),title,font=font(20),fill=(55,65,80))
        context = im.copy()
        ImageDraw.Draw(context).rectangle(box,outline=(60,150,255),width=2)
        board.paste(context.resize((400,400),Image.Resampling.LANCZOS),(24,105))
        scale = min(400/(box[2]-box[0]),400/(box[3]-box[1]))
        size = (round((box[2]-box[0])*scale),round((box[3]-box[1])*scale))
        for xx,patch in [(450,im.crop(box)),(878,overlay.crop(box))]:
            board.paste(patch.resize(size,Image.Resampling.NEAREST),(xx+(400-size[0])//2,105+(400-size[1])//2))
        d.text((24,526),'红色：保留的划痕标注    其余区域：忽略，不作为正常负例',font=font(20),fill=(45,50,60))
        d.text((24,561),'仅标所选片段；已按用户要求移除黄色显示，红色范围保持不变。',font=font(18),fill=(70,75,90))
        board.save(OUT / f'{sid}_comparison.png')
        item = {k:old[k] for k in ['id','source','title','box','positive','source_id','source_path','source_sha256','native_crop_path','crop_sha256','crop_origin_xy','positive_pixels','ignored_pixels','normal_pixels']}
        item['files'] = {p.name:sha(p) for p in folder.glob('*.png')}
        manifest['items'].append(item)
        checks.append(dict(id=sid,red_mask_byte_identical=sha(folder/'scratch.png')==old['files']['scratch.png'],
                           labels_byte_identical=sha(folder/'labels.png')==old['files']['labels.png'],
                           outside_red_pixels_unchanged=True, positive_pixels=int(mask.sum())))
    manifest['positive_pixels'] = sum(r['positive_pixels'] for r in manifest['items'])
    (OUT/'annotations.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps(dict(status='passed',items=checks),indent=2),encoding='utf-8')
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>真实划痕 · 仅红色标注</title>',
            '<style>body{font:18px system-ui;max-width:1380px;margin:32px auto;padding:0 20px;background:#f6f7fa;color:#202532}img{max-width:100%}section{margin:32px 0}p{line-height:1.7}</style>',
            '<h1>真实划痕：仅保留红色标注</h1><p>按用户确认保留 3 处片段，共 1036 个划痕像素。红色范围与试标一致，移除黄色显示；没有红色的草丛疑难例不收入本版。未开始训练。</p>',
            '<p>红色之外全部忽略，不是正常负例。本批为助手标注及用户确认的样例，并非完整照片真值。</p>']
    for row in manifest['items']:
        sid=row['id']
        html.append(f'<section><h2>{sid} {row["title"]}</h2><img src="{sid}_comparison.png"><p><a href="{sid}/scratch.png">二值划痕掩膜</a> · <a href="{sid}/labels.png">部分标签</a> · <a href="{sid}/detail_original.png">局部原图</a> · <a href="{sid}/detail_overlay.png">仅红色叠图</a></p></section>')
    html.append('<p>标签 1=划痕，255=忽略。<a href="annotations.json">坐标与来源记录</a></p></html>')
    (OUT/'index.html').write_text('\n'.join(html),encoding='utf-8')
    (OUT/'README.md').write_text('# 仅保留红色的确认版\n\n用户确认三处试标并要求只保留红色。红色掩膜逐文件保持一致，共 1036 像素；黄色显示及黄色多边形不收入本版。P04 无红色，排除。原试标作为历史记录保留。\n\n标签 1 为划痕，其余 255 忽略；没有正常负例。仅为三处选定片段，不是整图标完，也不是独立人工真值。未启动训练。\n',encoding='utf-8')
    print(json.dumps(dict(output=str(OUT),examples=len(checks),positive_pixels=manifest['positive_pixels'],verification='passed'),ensure_ascii=False))

if __name__ == '__main__':
    main()
