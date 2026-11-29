"""Create a local, inspectable review page for the assistant annotation package."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"data/work/real_scratch_assistant_v1_20261022"
REPORT=ROOT/"artifacts/dataset_audits/real_scratch_assistant_v1_20261022"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def href(path):
    return os.path.relpath(path,REPORT).replace("\\","/")


def main():
    dataset=read(OUT/"dataset.json")
    audit=read(OUT/"source_audit.json")
    items=[]
    for r in dataset["items"]:
        item=dict(r)
        item["original"]=href(ROOT/r["crop_image_path"])
        item["context"]=f"inspection/{r['sample_id']}_context.jpg"
        item["views"]={"all":f"overlays/{r['sample_id']}_all.png","scratch":f"overlays/{r['sample_id']}_scratch.png",
                       "classes":f"overlays/{r['sample_id']}_classes.png","original":item["original"]}
        item["links"]={name:href(ROOT/r[key]) for name,key in [("原图","image_path"),("划痕核心","scratch_path"),("有效标注区域","valid_path"),("原尺寸三类标签","full_resolution_labels_path")]}
        items.append(item)
    data=json.dumps(items,ensure_ascii=False).replace("</","<\\/")
    template='''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实照片划痕标注 · PhotoRevival</title>
<style>
:root{color-scheme:light;--bg:#f5f3ed;--card:#fffefa;--ink:#203a3b;--muted:#657474;--line:#d9ded6;--accent:#126b64;--red:#eb394b;--cyan:#00a9b7}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 "Microsoft YaHei","Segoe UI",sans-serif}button,select{font:inherit}button,select,a{touch-action:manipulation}a{color:var(--accent)}button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #c7772e;outline-offset:3px}
.wrap{max-width:1440px;margin:auto;padding:30px 26px 50px}.eyebrow{font-size:11px;letter-spacing:.18em;color:var(--accent);font-weight:700}h1{font-size:34px;letter-spacing:-.04em;margin:8px 0 9px;line-height:1.3}.lead{max-width:900px;margin:0;color:var(--muted)}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}.stat{padding:17px 20px;background:var(--card);border:1px solid var(--line);border-radius:12px}.stat strong{font-size:29px;display:block;line-height:1.3}.stat span{color:var(--muted);font-size:13px}.notice{border-left:3px solid #bd7934;padding:12px 18px;background:#faf0dc;margin:18px 0 24px;font-size:14px}.layout{display:grid;grid-template-columns:236px minmax(0,1fr);gap:20px}.sidebar,.maincard{background:var(--card);border:1px solid var(--line);border-radius:14px}.sidebar{padding:16px;align-self:start}.filters{display:grid;gap:9px}.filters select{width:100%}.tiny{font-size:12px;color:var(--muted)}select,button{border:1px solid var(--line);border-radius:7px;background:#fffefa;color:var(--ink);padding:7px 10px}button{cursor:pointer}.samples{margin-top:14px;max-height:660px;overflow:auto;display:grid;gap:8px}.sample{display:flex;align-items:center;gap:10px;width:100%;text-align:left;padding:8px}.sample img{width:44px;height:54px;object-fit:contain;background:#e7e5de}.sample span{display:block;font-size:12px;line-height:1.5}.sample.active{border-color:var(--accent);background:#e6f2ec;box-shadow:inset 3px 0 var(--accent)}.sample strong{font-size:14px}.maincard{padding:22px;min-width:0}.toprow{display:flex;align-items:center;justify-content:space-between;gap:16px}h2{margin:0;font-size:22px}.tag{background:#e6f2ec;padding:4px 9px;border-radius:20px;font-size:12px;color:var(--accent)}.toolbar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:18px 0 12px}.toolbar label{font-size:13px}.legend{display:flex;gap:17px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin:10px 0 16px}.dot{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:5px}.comparison{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}.panel{min-width:0}.paneltitle{font-size:12px;font-weight:700;padding:0 0 7px}.frame{border:1px solid var(--line);background:#eeede8;overflow:auto;max-height:650px;min-height:160px}.frame img{display:block;max-width:none}.frame.fit img{width:100%;height:auto}.detail{display:grid;grid-template-columns:minmax(0,1fr) 190px;gap:20px;margin-top:20px;border-top:1px solid var(--line);padding-top:18px}.detail p{margin:0 0 12px}.context img{width:100%;height:210px;object-fit:contain;background:#eeede8}.files{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;margin-top:15px}.meta{word-break:break-word}.foot{margin-top:24px;font-size:13px;color:var(--muted);border-top:1px solid var(--line);padding-top:20px}.foot p{margin:8px 0}.navbuttons{display:flex;gap:7px}button:disabled{opacity:.4;cursor:default}.empty{padding:20px;color:var(--muted)}
@media(max-width:850px){.wrap{padding:22px 16px}.layout{grid-template-columns:1fr}.sidebar{padding:12px}.filters{grid-template-columns:1fr 1fr}.samples{display:flex;max-height:none;overflow-x:auto;margin-top:12px}.sample{min-width:138px}.maincard{padding:16px}.stats{gap:7px}.stat{padding:12px}.stat strong{font-size:25px}h1{font-size:27px}.detail{grid-template-columns:1fr 145px}.context img{height:160px}}
@media(max-width:520px){.comparison{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}.detail{grid-template-columns:1fr}.context img{height:220px}.toprow{align-items:start}.toolbar{gap:8px}.tag{white-space:nowrap}}
</style></head><body><div class="wrap">
<div class="eyebrow">PHOTOREVIVAL / 2026.10.22 / 标注集 01</div><h1>把划痕与正常细节分开</h1>
<p class="lead">从现有素材中筛查 96 张照片，选择 30 个独立来源，查看原图与原生像素局部后制作标注。保留能确认的划痕核心、需要保护的正常结构，其余区域忽略。</p>
<div class="stats"><div class="stat"><strong>30</strong><span>独立照片来源 / 30 个原生裁块</span></div><div class="stat"><strong>16</strong><span>含划痕核心的照片</span></div><div class="stat"><strong>13 + 1</strong><span>正常结构样本 + 不确定损伤对照</span></div><div class="stat"><strong>18 / 6 / 6</strong><span>训练 / 调参 / 本轮留出</span></div></div>
<div class="notice"><strong>这是助手制作的局部标注。</strong> 红线表示划痕中心核心，不表示完整损伤宽度；没有着色的区域不等于正常。全部标注已由助手查看叠加图，尚无独立人工复核。可以用于带忽略区域的训练试验，不能据此宣称整张真实照片的检测准确率。</div>
<div class="layout"><aside class="sidebar"><div class="filters"><label class="tiny">内容类型<select id="typeFilter"><option value="all">全部样本</option><option value="positive">含划痕核心</option><option value="negative">正常结构</option><option value="uncertain">不确定损伤对照</option></select></label><label class="tiny">来源划分<select id="splitFilter"><option value="all">全部划分</option><option value="train">训练</option><option value="calibration">调参</option><option value="heldout_current_round">本轮留出</option></select></label></div><div id="list" class="samples" aria-label="照片列表"></div></aside>
<main class="maincard"><div class="toprow"><div><h2 id="sampleTitle"></h2><span id="sampleSub" class="tiny"></span></div><div class="navbuttons"><button id="prev" aria-label="上一张">←</button><button id="next" aria-label="下一张">→</button></div></div>
<div class="toolbar"><label>查看 <select id="view"><option value="all">划痕与正常结构</option><option value="scratch">只显示划痕核心</option><option value="classes">三类标签图</option><option value="original">原图</option></select></label><label>缩放 <select id="zoom"><option value="fit">适应窗口</option><option value="1">原尺寸</option><option value="2">放大 2 倍</option><option value="3">放大 3 倍</option></select></label><span class="tag" id="partition"></span></div>
<div class="legend"><span><i class="dot" style="background:var(--red)"></i>划痕核心</span><span><i class="dot" style="background:var(--cyan)"></i>正常结构 / 保留</span><span><i class="dot" style="background:#61656d"></i>未标注、不确定或其他损伤 / 忽略</span></div>
<div class="comparison"><div class="panel"><div class="paneltitle">原生裁块 · 原图</div><div class="frame fit" id="leftFrame"><img id="original" alt="未修改的原图裁块"></div></div><div class="panel"><div class="paneltitle">标注叠加 · 与原图同一位置</div><div class="frame fit" id="rightFrame"><img id="annotated" alt="原图上叠加的助手标注"></div></div></div>
<div class="detail"><div><p id="notes"></p><p class="tiny" id="pixelStats"></p><p class="tiny meta" id="sourceInfo"></p><div class="files" id="files"></div></div><div class="context"><a id="contextLink" target="_blank" rel="noopener"><img id="context" alt="原图中的裁块位置"></a><div class="tiny">红框显示本次查看的局部位置</div></div></div></main></div>
<div class="foot"><p><strong>训练时只使用明确标注的区域。</strong> 未标注、边界模糊和其他损伤区域必须忽略；未标出的划痕不能作为正常背景。推理和修复仍为“自动检测 → 预测掩码 → 修复”，不能用本次标注代替自动检测结果。</p>
<p>划痕正例主要来自历史人像和银版照片，风景与建筑上的真实划痕仍不足。留出组只针对下一轮微调隔离；不声称与所有历史实验及上游预训练完全独立。没有干净修复参考图。</p>
<p><a href="__README__">数据说明与使用方式</a> · <a href="__MANIFEST__">完整样本与掩码清单</a> · <a href="__AUDIT__">来源核查</a> · <a href="overview.png">标注概览图</a></p></div></div>
<script>
const DATA=__DATA__;
const byId=id=>document.getElementById(id);
const partitionNames={train:'训练',calibration:'调参',heldout_current_round:'本轮留出'};
let visible=DATA.slice(),current=DATA[0];
function kind(r){return r.positive_pixels>0?'positive':r.tags.includes('uncertain_damage_control')?'uncertain':'negative'}
function choose(r){current=r;renderList();renderCurrent()}
function renderList(){const list=byId('list');list.replaceChildren();for(const r of visible){const b=document.createElement('button');b.className='sample'+(current&&current.sample_id===r.sample_id?' active':'');b.setAttribute('aria-pressed',String(current&&current.sample_id===r.sample_id));const img=document.createElement('img');img.src=r.context;img.alt='';img.loading='lazy';const text=document.createElement('span');const strong=document.createElement('strong');strong.textContent=r.sample_id;const caption=document.createElement('span');caption.textContent=partitionNames[r.partition]+' · '+(kind(r)==='positive'?'划痕核心':kind(r)==='uncertain'?'不确定损伤':'正常结构');text.append(strong,caption);b.append(img,text);b.addEventListener('click',()=>choose(r));list.append(b)}if(!visible.length){const e=document.createElement('div');e.className='empty';e.textContent='这个组合没有样本';list.append(e)}}
function zoom(){const z=byId('zoom').value;for(const key of ['original','annotated']){const img=byId(key);img.parentElement.classList.toggle('fit',z==='fit');if(z==='fit'){img.style.width='100%';img.style.imageRendering='auto'}else{img.style.width=(current.roi[2]*Number(z))+'px';img.style.imageRendering=Number(z)>1?'pixelated':'auto'}}}
function renderCurrent(){if(!current)return;const r=current;byId('sampleTitle').textContent=r.sample_id+' · '+(kind(r)==='positive'?'划痕核心与细节保护':kind(r)==='uncertain'?'不确定损伤对照':'正常结构保护');byId('sampleSub').textContent=r.roi[2]+' × '+r.roi[3]+' 原生像素 · 助手已查看原图及叠加';byId('partition').textContent=partitionNames[r.partition];byId('original').src=r.original;byId('annotated').src=r.views[byId('view').value];byId('notes').textContent=r.notes;byId('pixelStats').textContent='划痕核心 '+r.positive_pixels.toLocaleString()+' 像素 · 正常结构 '+r.normal_pixels.toLocaleString()+' 像素 · 忽略 '+(100*r.ignore_pixels/r.total_crop_pixels).toFixed(1)+'%';byId('sourceInfo').textContent='来源：'+r.source_id+' / '+r.provider+'。原图 '+r.native_width+' × '+r.native_height+'。';byId('context').src=r.context;byId('contextLink').href=r.context;const files=byId('files');files.replaceChildren();for(const [label,url] of Object.entries(r.links)){const a=document.createElement('a');a.href=url;a.textContent=label;a.target='_blank';a.rel='noopener';files.append(a)}const n=visible.findIndex(x=>x.sample_id===r.sample_id);byId('prev').disabled=n<=0;byId('next').disabled=n<0||n>=visible.length-1;zoom()}
function filter(){const t=byId('typeFilter').value,s=byId('splitFilter').value;visible=DATA.filter(r=>(t==='all'||kind(r)===t)&&(s==='all'||r.partition===s));document.querySelector('.maincard').style.display=visible.length?'':'none';if(visible.length&&!visible.some(r=>r.sample_id===current.sample_id))current=visible[0];renderList();renderCurrent()}
byId('typeFilter').addEventListener('change',filter);byId('splitFilter').addEventListener('change',filter);byId('view').addEventListener('change',renderCurrent);byId('zoom').addEventListener('change',zoom);byId('prev').addEventListener('click',()=>{const n=visible.findIndex(r=>r.sample_id===current.sample_id);if(n>0)choose(visible[n-1])});byId('next').addEventListener('click',()=>{const n=visible.findIndex(r=>r.sample_id===current.sample_id);if(n>=0&&n+1<visible.length)choose(visible[n+1])});renderList();renderCurrent();
</script></body></html>'''
    text=template.replace('__DATA__',data).replace('__README__',href(OUT/'README.md')).replace('__MANIFEST__',href(OUT/'dataset.json')).replace('__AUDIT__',href(OUT/'source_audit.json'))
    (REPORT/'index.html').write_text(text,encoding='utf-8')
    counts=dataset['counts']
    positive_provider={}
    for r in dataset['items']:
        if r['positive_pixels']:
            positive_provider[r['provider']]=positive_provider.get(r['provider'],0)+1
    summary={"sources":30,"positive_sources":16,"normal_structure_sources":13,"uncertain_damage_controls":1,
        "counts":counts,"positive_provider_counts":positive_provider,
        "annotation_origin":"assistant_visual_not_human_ground_truth","training_started":False,
        "historical_mentions_sources":[r['sample_id'] for r in audit['sources'] if r['historical_document_mentions']],
        "partial_annotation_only":True}
    (REPORT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    readme=f'''# 真实划痕助手局部标注 v1

创建日期：2026-10-22。用户明确授权助手从现有数据集自行标注划痕。

这是 **30 个独立照片来源、30 个原生像素裁块的局部标注**，不是整图完整边界真值，也没有独立人工复核。16 张含划痕核心，13 张作为正常结构样本，1 张为不确定损伤对照（仅其中清楚的背景作为正常）。标注者为 Codex assistant，不能写成人工标注或人类金标准。

## 已交付

- `dataset.json`：照片来源、裁块坐标、划分、备注、标签路径和逐文件 SHA-256。
- `annotations.json`：助手在原生像素上画出的候选走廊与正常结构几何；保留修订说明。
- `crops/images/`：29 个 512×512、1 个 384×384 裁块；逐像素复制原图，无缩放。
- `crops/labels/`：三类单通道 PNG。**0=确认正常，1=划痕核心，255=忽略**。
- `crops/scratch/`、`normal/`、`valid/`、`ignore/`：对应 0/255 二值 PNG。
- `full_resolution_labels/`：映射回原图尺寸的三类标签；裁块外全为 255（忽略）。
- `full_resolution_masks/`：原尺寸二值划痕核心、正常区域、有效区域与忽略区域。必须结合 valid 使用。
- `partitions.json`：18 来源训练、6 来源调参、6 来源本轮留出；同一来源不跨组。
- `source_audit.json`：来源/内容组/文件哈希去重、感知哈希筛查、历史协议出现记录和现有配对训练清单核查。
- `visual_review.json`：逐张原图和叠加图的助手检查记录。`verification.json`：数据完整性核验。

## 标注怎么制作

先只看输入原图，从 96 张非 test 候选中选取 30 张。查看完整照片上下文与原尺寸局部，在明确的亮/暗线状表面损伤上逐条绘制窄走廊；在走廊内使用确定性的局部横向对比和连续路径寻找 1 像素中心核心（R17 为 2 像素）。低对比、不连续、边界不确定部分仍忽略。没有使用检测器预测、修复结果或合成损伤当标签。

正常区域是助手明确圈出的真实结构。表链、胸针、纽扣、头发、衣缝、幕布、绳索、屋瓦、金属反光和场景自身裂缝需要保留。空划痕掩码不代表整张图正常。首次叠加复查移除了宽走廊中的颗粒噪声，第二遍移除了 R07 衣领高光及 R08 可能属于饰物/衣物边缘的亮线。

当前正核心 {counts['positive_pixels']:,} 像素，正常 {counts['normal_pixels']:,} 像素，忽略 {counts['ignore_pixels']:,} 像素。其余未画出的真实划痕可能存在，不能算作正常。

## 训练与评估约定

1. 读取 `labels`，只在 labels 为 0 或 1 的像素计算监督；255 必须忽略。**绝不能把 `labels > 0` 当成划痕，它会把全部忽略区误当损伤。**
2. 正例十分稀疏；不能把全部像素直接平均后让大片负例压过划痕核心。小试应在相同训练预算下使用明确的正负平衡，并记录具体权重。
3. 裁块以原生分辨率读取；批处理需要补齐时，补齐标签只能是 255。增强图像和标签须同步，标签变换使用最近邻。
4. 本批可报告“已标划痕核心的检出率”和“已标正常区域的误检率”。**不能把未标区域当负例计算全图精确率，也不能把细核心作为完整划痕边界计算完整分割质量。**
5. 标注只用于训练/诊断。实际应用继续使用“原图 → 自动划痕检测 → 自动预测掩码 → 修复”。不要把这些稀疏核心直接作为完整修复掩码。
6. 本轮未启动训练、未改模型或生产检测器，未修改任何原始照片或旧实验。

## 来源与局限

原始 test 来源全部排除。30 个来源、内容组和文件哈希均唯一；所查现有合成配对 train 清单的来源重合为 0。选中照片两两感知哈希最小距离为 {audit['minimum_pair_phash_distance']}，保守阈值 ≤8 下无标记；这不是排除全部近重复的证明。

历史协议/数据/候选记录中有 R01、R02、R03、R23 的出现记录；R01–R03 放训练组，R23 放调参组。留出仅针对下一轮微调；历史扫描范围和上游预训练重合均有局限，不宣称完全盲测。

划痕正例集中在历史人像/银版照片（LOC 13 张、DigitaltMuseum 3 张），其余正常结构来自多个资料来源。因此本批只适合初步验证真实监督和误检控制，不能代表所有建筑、风景、现代照片或彩色素材。没有干净修复参考图，不计算真实修复的全参考保真分数。

## 复现

构建脚本：`scripts/data/prepare_real_scratch_assistant.py`。报告脚本：`scripts/data/report_real_scratch_assistant.py`。独立文件/像素核验：`scripts/data/verify_real_scratch_assistant.py`。发布后的 `release.json` 固定数据和工具哈希；修改标注时应创建新版本。
'''
    (OUT/'README.md').write_text(readme,encoding='utf-8')
    # A visual overview only: thicken red lines for visibility without changing labels.
    chosen=[('R01','弱亮划痕'),('R04','暗色划痕'),('R16','跨幕布的划痕'),('R11','保护表链与纽扣'),('R25','保护船只缆绳'),('R28','保护屋瓦与人物')]
    board=Image.new('RGB',(1260,1090),'#f5f3ed');d=ImageDraw.Draw(board)
    def f(size):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
    d.text((28,20),'真实照片划痕 · 助手局部标注',font=f(32),fill='#203a3b')
    d.text((30,74),'30 个独立来源  /  红：划痕核心    青：正常结构    其余：忽略',font=f(20),fill='#566d69')
    d.text((30,108),'概览红线仅为可读性显示加粗；导出的训练标签保留原生像素。',font=f(17),fill='#657474')
    records={r['sample_id']:r for r in dataset['items']}
    for i,(sid,label) in enumerate(chosen):
        r=records[sid];rgb=np.asarray(Image.open(ROOT/r['crop_image_path']).convert('RGB'))
        lab=np.asarray(Image.open(ROOT/r['labels_path']))
        out=rgb.astype(np.float32);n=lab==0;p=cv2.dilate((lab==1).astype(np.uint8),np.ones((3,3),np.uint8))>0
        out[n]=out[n]*.70+np.array([0,196,211])*.30;out[p]=[255,36,50]
        tile=ImageOps.contain(Image.fromarray(out.clip(0,255).astype(np.uint8)),(388,388),Image.Resampling.LANCZOS)
        x=22+(i%3)*416;y=158+(i//3)*452
        d.rounded_rectangle((x,y,x+402,y+437),radius=10,fill='#fffefa',outline='#d9ded6')
        d.text((x+12,y+9),sid+' · '+label,font=f(20),fill='#203a3b')
        board.paste(tile,(x+7+(388-tile.width)//2,y+43))
    board.save(REPORT/'overview.png')
    print(json.dumps({"report":str(REPORT/'index.html'),"overview":str(REPORT/'overview.png'),"positive_provider_counts":positive_provider},ensure_ascii=False))


if __name__=='__main__':
    main()
