"""Prepare/release a versioned assistant review, preserving v1 and source files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw, ImageOps, ImageFont

ROOT=Path(__file__).resolve().parents[2]
V1=ROOT/'data/work/structure_negative_labels_assistant_v1'
OUT=ROOT/'data/work/structure_negative_labels_assistant_v2'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prepare():
    if OUT.exists():raise RuntimeError(f'Preserve existing review: {OUT}')
    rows=read(V1/'candidate_labels.csv')
    pending=[r for r in rows if r['assistant_label']=='normal_structure_candidate' and r['negative_training_eligible']=='false']
    assert len(pending)==105
    OUT.mkdir();(OUT/'review_sheets').mkdir()
    write(OUT/'pending_review.csv',pending)
    paths=[V1/'candidate_labels.csv',V1/'reviewed_training_negatives.csv']
    paths += [ROOT/r[k] for r in rows for k in ('clean_path','mask_path')]
    state={str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in dict.fromkeys(paths)}
    (OUT/'source_sha256.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    font=ImageFont.load_default(size=15)
    pages=[]
    for start in range(0,len(pending),3):
        canvas=Image.new('RGB',(1040,1644),'#eeeeea');draw=ImageDraw.Draw(canvas)
        batch=pending[start:start+3]
        for offset,r in enumerate(batch):
            with Image.open(ROOT/r['clean_path']) as im:clean=im.convert('RGB')
            with Image.open(ROOT/r['mask_path']) as im:mask=im.convert('L')
            assert mask.size==clean.size
            overlay=Image.composite(Image.new('RGB',clean.size,(255,0,0)),clean,mask.point(lambda x:110 if x else 0))
            y=offset*548
            draw.text((4,y+4),f'{r["review_index"]} {r["source_id"]} ({clean.width}x{clean.height})',fill='black',font=font)
            draw.text((4,y+23),'Original                                     Original + candidate mask (red)',fill='black',font=font)
            for col,im in enumerate((clean,overlay)):
                tile=ImageOps.contain(im,(508,500))
                canvas.paste(tile,(col*520+6+(508-tile.width)//2,y+44+(500-tile.height)//2))
        filename=f'page_{start//3+1:02d}.jpg'
        canvas.save(OUT/'review_sheets'/filename,quality=95)
        pages.append(dict(page=filename,review_indices=[r['review_index'] for r in batch]))
    (OUT/'pages.json').write_text(json.dumps(pages,indent=2),encoding='utf-8')
    print(json.dumps(pages))

def export():
    rows=read(V1/'candidate_labels.csv');pending=read(OUT/'pending_review.csv')
    # Review decisions are manually recorded after original/overlay inspection.
    decisions=read(OUT/'review_decisions.csv')
    lookup={r['review_index']:r for r in decisions}
    assert len(lookup)==len(decisions)==105
    assert set(lookup)=={r['review_index'] for r in pending}
    source_state=json.loads((OUT/'source_sha256.json').read_text())
    for p,d in source_state.items():assert digest(ROOT/p)==d,p
    splits={}
    for r in read(ROOT/'data/work/combined_damage_v1/paired_manifest.csv'):
        splits.setdefault(r['clean_path'],set()).add(r['split'])
    for r in rows:
        r['previous_annotation_version']=r['annotation_version']
        r['previous_assistant_label']=r['assistant_label']
        r['review_batch']='carried_from_v1'
        if r['review_index'] in lookup:
            d=lookup[r['review_index']]
            assert d['decision'] in ('accept','hold') and d['reason'].strip()
            accept=d['decision']=='accept'
            r.update(assistant_label='reviewed_normal_region' if accept else 'uncertain_or_mixed',
                review_note=d['reason'],review_stage='original_plus_overlay_v2',
                confidence='high' if accept else 'low',negative_training_eligible=str(accept).lower(),
                annotation_version='structure_assistant_v2',review_batch='remaining_105')
        if r['negative_training_eligible']=='true':
            assert splits[r['clean_path']]=={'train'}
    eligible=[r for r in rows if r['negative_training_eligible']=='true']
    additions=[r for r in eligible if r['review_batch']=='remaining_105']
    holds=[r for r in rows if r['review_batch']=='remaining_105' and r['negative_training_eligible']=='false']
    write(OUT/'candidate_labels.csv',rows)
    write(OUT/'reviewed_training_negatives.csv',eligible)
    write(OUT/'new_reviewed_negatives.csv',additions)
    write(OUT/'held_candidates.csv',holds)
    audit=dict(reviewed_this_round=105,newly_accepted=len(additions),held_this_round=len(holds),
        previously_accepted=8,total_eligible=len(eligible),all_remaining_105_reviewed=True,
        original_masks_reused=True,manually_drawn_pixel_gold=False,assistant_annotation=True,
        sources_unchanged=True,training_sources_only=True,
        eligible_by_domain=dict(Counter(r['source_dataset'] for r in eligible)))
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    text=f'''# 正常结构候选复核 v2

本轮逐项对照原图与红色候选掩码复核了 v1 剩余的全部 105 张正常结构候选。

- 新通过：{len(additions)} 张。
- 暂缓：{len(holds)} 张，原因逐项记录于 `held_candidates.csv`。
- 加上 v1 已通过的 8 张，可用清单合计 {len(eligible)} 张，全部属于现有训练划分。

`reviewed_training_negatives.csv` 是下一次实验应使用的完整清单；`new_reviewed_negatives.csv` 只包含本轮新增项。`candidate_labels.csv` 保留全部 160 张候选状态及上一版标签来源。

这是助手目视区域复核，不是人工专家金标准或逐像素精细描边。通过仅表示原算法候选区域主要可确认为场景内容；掩码边界仍存在不确定性。不对未标记区域、整幅图像的干净程度作保证。细小斑点、背景痕迹和语义无法确定的候选暂缓，不强行归为负样本。石头侵蚀、金属锈蚀属于照片拍摄的实物内容，不等同于照片介质破损。

复核图保留纵横比，每张原图与半透明叠加图并排展示；超过展示尺寸的图片缩小到适配尺寸。该视觉分辨率限制仍需在后续训练中考虑。

v1 文件及原图、原算法掩码均未改动，导出时验证源文件 SHA-256。没有训练或替换模型、没有下载。未来训练应仅在批准掩码内施加负监督，不把整张图设为零标签。
'''
    (OUT/'复核报告.md').write_text(text,encoding='utf-8')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','export'])
    {'prepare':prepare,'export':export}[p.parse_args().action]()
