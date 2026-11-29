"""Inspectable original / Telea / fixed A-head comparison for 30 real photos."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preview_real_photo_own_model import BASE, OUT, read, write, require


def link(path):
    return Path(os.path.relpath(path, OUT)).as_posix()


def comparison(images, destination, sample, fit=None):
    panels = [ImageOps.contain(p, fit, Image.Resampling.LANCZOS) for p in images] if fit else images
    w, h = panels[0].size
    board = Image.new("RGB", (w * 3, h + 42), "#14202b")
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    for i, (p, title) in enumerate(zip(panels, ("原图", "Telea", "自有 A 模型"))):
        board.paste(p, (i * w, 42))
        draw.text((i * w + 8, 8), f"{sample} · {title}", fill="white", font=font)
    board.save(destination)


PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>自有 A 模型 · 30 张照片修复对照</title><style>
:root{color-scheme:dark;--bg:#0d141b;--panel:#16222e;--line:#314353;--muted:#b2c2d0;--ink:#f0f5f8;--accent:#91dfc3}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 'Microsoft YaHei',system-ui,sans-serif}main{max-width:1820px;margin:auto;padding:32px}h1{font-size:31px;line-height:1.4;margin:8px 0 15px}h2{font-size:21px;margin:0}p{margin:9px 0}a{color:var(--accent)}.tag{color:var(--accent);font-size:13px;letter-spacing:.1em}.intro{max-width:1100px;color:var(--muted)}.stats{display:flex;flex-wrap:wrap;gap:12px;margin:23px 0}.stat{padding:13px 20px;background:var(--panel);border:1px solid var(--line);border-radius:9px;min-width:170px}.stat b{display:block;font-size:24px}.stat span,.meta{font-size:13px;color:var(--muted)}.notice{padding:13px 18px;background:#202820;border-left:3px solid var(--accent);margin:18px 0;color:#d3e5dc}button{font:inherit;cursor:pointer;color:var(--ink);background:#223446;border:1px solid #4a6275;border-radius:7px;padding:8px 13px}button:hover{border-color:var(--accent)}button[aria-pressed=true]{background:var(--accent);color:#0b2920;border-color:var(--accent)}button:disabled{opacity:.35;cursor:default}button:focus-visible,a:focus-visible{outline:3px solid var(--accent);outline-offset:3px}.viewer{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:var(--panel)}.bar{padding:17px 20px;display:flex;align-items:center;justify-content:space-between;gap:13px;flex-wrap:wrap}.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:2px;background:var(--line)}figure{margin:0;min-width:0;background:#101922}figcaption{padding:12px 15px;display:flex;align-items:center;justify-content:space-between;gap:8px;font-weight:600}figcaption small{font-size:12px;font-weight:400;color:var(--muted)}.viewport{height:min(64vh,840px);overflow:auto;scrollbar-width:thin;background:#080d12}.viewport img{width:100%;height:100%;object-fit:contain;display:block}.native .viewport{height:560px}.native img{width:auto;height:auto;max-width:none;object-fit:initial}.small-button{padding:3px 8px;font-size:12px}.note{padding:15px 20px;color:var(--muted)}.finding{color:#f0d1a2}.links{padding:0 20px 20px;display:flex;gap:17px;flex-wrap:wrap;font-size:13px}.photos{display:grid;grid-template-columns:repeat(auto-fill,minmax(145px,1fr));gap:12px;margin:18px 0}.photo{padding:0;text-align:left;background:var(--panel);border:1px solid var(--line);overflow:hidden}.photo img{width:100%;height:140px;object-fit:contain;background:#080d12;display:block}.photo div{padding:10px 12px}.photo span{font-size:12px;color:var(--muted);display:block}.photo[aria-pressed=true]{background:#254939;color:var(--ink);outline:2px solid var(--accent)}.photo[aria-pressed=true] span{color:#d1e6dc}details{margin-top:25px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted)}summary{color:var(--ink);cursor:pointer}footer{font-size:13px;color:var(--muted);padding-top:24px}
@media(max-width:850px){main{padding:18px}h1{font-size:25px}.grid{grid-template-columns:1fr}.viewport{height:65vh}.native .viewport{height:420px}.photos{grid-template-columns:repeat(3,minmax(0,1fr))}.photo img{height:110px}.stat{min-width:130px;flex:1}}
</style></head><body><main>
<div class="tag">PHOTOREVIVAL · 自有修复模型</div>
<h1>同一检测范围，对比 Telea 和我们训练的 A 模型</h1>
<p class="intro">这 30 张照片沿用上一轮的自动划痕掩码。中间是 Telea 修复，右侧是我们训练的 A 组模型在 Telea 基础上修正后的结果；两种方法都只改检测范围内的像素。</p>
<div class="stats"><div class="stat"><b>30 / 30</b><span>完整照片已修复</span></div><div class="stat"><b>A 组 · seed42</b><span>此前固定的最终权重</span></div><div class="stat"><b>同一份掩码</b><span>可直接比较两种修复结果</span></div><div class="stat"><b>原尺寸输出</b><span>检测范围之外修改 0 像素</span></div></div>
<div class="notice">可先看整图，再切换“局部细节”和“1:1 像素查看”。A 模型是在 Telea 上做局部修正；漏检区域仍然不会被修复，检测范围内是否有正常结构需要单独判断。R01 胸前亮斑仍保留为“破损或饰物，性质不确定”。</div>
<section class="viewer" id="viewer"><div class="bar"><div><h2 id="title"></h2><div class="meta" id="meta" aria-live="polite"></div></div><div class="controls"><button id="prev">← 上一张</button><button id="next">下一张 →</button></div></div>
<div class="bar" style="padding-top:0"><div class="controls"><button id="full" aria-pressed="true">整张照片</button><button id="crop" aria-pressed="false">局部细节</button><button id="native" aria-pressed="false">1:1 像素查看</button><button id="overlay" aria-pressed="false">原图上显示检测范围</button></div><span class="meta">1:1 模式三栏滚动位置同步</span></div>
<div class="grid" id="panels">
<figure><figcaption><span id="original-title">原图</span><small>输入照片</small></figcaption><div class="viewport"><img id="original-image" alt="原图或自动检测叠加图"></div></figure>
<figure><figcaption>Telea 修复<small>上一轮结果</small></figcaption><div class="viewport"><img id="telea-image" alt="Telea 修复照片"></div></figure>
<figure><figcaption>自有 A 模型<button class="small-button" id="hold">按住看 Telea</button></figcaption><div class="viewport"><img id="own-image" alt="自有 A 模型修复照片"></div></figure>
</div><div class="note"><div id="position"></div><div class="finding" id="finding"></div></div>
<div class="links"><a id="source-link" target="_blank" rel="noopener">打开原图</a><a id="mask-link" target="_blank" rel="noopener">打开检测掩码</a><a id="telea-link" target="_blank" rel="noopener">打开 Telea 原尺寸图</a><a id="own-link" target="_blank" rel="noopener">打开 A 模型原尺寸图</a><a id="compare-link" target="_blank" rel="noopener">打开三栏对比</a><a id="diff-link" target="_blank" rel="noopener">A 与 Telea 的差异（4 倍增强）</a></div></section>
<h2 style="margin-top:30px">选择照片</h2><p class="meta">全部 30 张结果均保留；键盘 ← → 可切换照片。候选面积和两种输出的差异都不是准确率。</p><div id="photos" class="photos"></div>
<details><summary>模型、处理方式与核验文件</summary><p>模型为此前 A 组 Telea residual U-Net 的 seed42 最终权重，训练 1500 步。它读取原图、Telea 结果和自动掩码，额外七个 SD 特征通道按 A 组定义置零；本轮没有运行 SD/LoRA 生成分支，也没有重新训练或挑选权重。</p><p>修复输入保持原生像素。512 像素窗口各留 64 像素上下文，保留中间 384 像素；边界使用镜像填充，拼接后仅将原自动掩码内的输出写回。这是把此前在 512 裁块上使用的 A 模型扩展到整张照片的查看试验。</p><p>检测范围完全沿用上一轮 U-Net 的输出：灵敏度 0.5、阈值 0.4、检测工作图长边最多 1600 像素。修复模型使用原尺寸图，不表示检测过程没有缩放。A 对 Telea 的每通道修正最多 64 个灰度级。</p><p>这些真实照片没有独立干净参考，因此只展示结果及可复核的处理记录，不报告 PSNR、召回率或整体提升百分比。“与 Telea 不同”不能解释为“比 Telea 更好”。</p><p><a href="protocol.json">固定输入和模型记录</a> · <a href="records.json">逐图输出记录</a> · <a href="adapter_verification.json">原实现及分块一致性检查</a> · <a href="verification.json">保存文件与像素核验</a> · <a href="../real_photo_auto_repair_20261022/index.html">上一轮自动检测对照</a></p></details>
<footer>2026-10-22 · 自动检测 → 同一预测掩码 → Telea / 自有 A 修复模型。</footer>
</main><script id="data" type="application/json">__DATA__</script><script>
const rows=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id);
let index=0,mode='full',native=false,overlay=false,syncing=false,held=false;
const ports=[...document.querySelectorAll('.viewport')];
function release(){held=false;el('own-image').src=rows[index][mode].own}
function render(){const r=rows[index];held=false;el('title').textContent=`${r.id} · ${index+1} / ${rows.length}`;
 el('meta').textContent=`${r.width} × ${r.height} 像素 · 同一自动候选面积 ${r.coverage.toFixed(2)}% · A 与 Telea 有 ${r.changed.toLocaleString()} 个像素不同`;
 el('original-image').src=r[mode][overlay?'overlay':'original'];el('telea-image').src=r[mode].telea;el('own-image').src=r[mode].own;
 el('original-title').textContent=overlay?'原图 + 自动检测':'原图';el('panels').classList.toggle('native',native);
 el('full').setAttribute('aria-pressed',String(mode==='full'));el('crop').setAttribute('aria-pressed',String(mode==='crop'));el('native').setAttribute('aria-pressed',String(native));el('overlay').setAttribute('aria-pressed',String(overlay));
 el('position').textContent=mode==='crop'?`同一原生局部：左上角 (${r.roi[0]}, ${r.roi[1]})，${r.roi[2]} × ${r.roi[3]} 像素。`:'当前显示完整照片；局部细节沿用上一轮查看位置。';el('finding').textContent=r.note;
 for(const [id,key] of [['source-link','original'],['telea-link','telea'],['own-link','own']])el(id).href=r.full[key];el('mask-link').href=r.mask;el('compare-link').href=r[mode].comparison;el('diff-link').href=r.diff;
 el('prev').disabled=index===0;el('next').disabled=index===rows.length-1;document.querySelectorAll('.photo').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));ports.forEach(p=>{p.scrollTop=0;p.scrollLeft=0})}
function step(d){let n=Math.max(0,Math.min(rows.length-1,index+d));if(n!==index){index=n;render()}}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);el('full').onclick=()=>{mode='full';render()};el('crop').onclick=()=>{mode='crop';render()};el('native').onclick=()=>{native=!native;render()};el('overlay').onclick=()=>{overlay=!overlay;render()};
rows.forEach((r,i)=>{const b=document.createElement('button');b.className='photo';const im=document.createElement('img');im.src=r.thumb;im.alt=r.id+' 原图缩略图';im.loading='lazy';const d=document.createElement('div');d.textContent=r.id;const s=document.createElement('span');s.textContent=`候选面积 ${r.coverage.toFixed(2)}%`;d.append(s);b.append(im,d);b.onclick=()=>{index=i;render();el('viewer').scrollIntoView({behavior:'smooth',block:'start'})};el('photos').append(b)});
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight'){e.preventDefault();step(1)}else if(e.key==='ArrowLeft'){e.preventDefault();step(-1)}});
ports.forEach(p=>p.addEventListener('scroll',()=>{if(!native||syncing)return;syncing=true;ports.forEach(o=>{if(o!==p){o.scrollLeft=p.scrollLeft;o.scrollTop=p.scrollTop}});requestAnimationFrame(()=>syncing=false)}));
const hold=el('hold');hold.addEventListener('pointerdown',e=>{held=true;hold.setPointerCapture(e.pointerId);el('own-image').src=rows[index][mode].telea});hold.addEventListener('pointerup',release);hold.addEventListener('pointercancel',release);hold.addEventListener('lostpointercapture',()=>{if(held)release()});hold.addEventListener('keydown',e=>{if(e.key===' '||e.key==='Enter'){e.preventDefault();held=true;el('own-image').src=rows[index][mode].telea}});hold.addEventListener('keyup',e=>{if(e.key===' '||e.key==='Enter')release()});hold.addEventListener('blur',()=>{if(held)release()});render();
</script></body></html>'''


def build():
    require(read(OUT / "complete.json")["source_count"] == 30, "Incomplete A batch")
    records = read(OUT / "records.json")
    notes_path = OUT / "visual_review.json"
    notes = read(notes_path).get("notes", {}) if notes_path.exists() else {}
    rows = []
    for r in records:
        sample = r["sample_id"]
        directory = OUT / "images" / sample
        baseline = BASE / "images" / sample
        paths = [ROOT / r["inputs"]["original"]["path"], ROOT / r["inputs"]["telea"]["path"], OUT / r["outputs"]["A"]["path"]]
        panels = [Image.open(path).convert("RGB") for path in paths]
        comparison(panels, directory / "comparison.png", sample, (500, 650))
        x, y, w, h = r["source"]["display_roi"]
        crops = [p.crop((x, y, x + w, y + h)) for p in panels]
        crops[-1].save(directory / "crop_A.png")
        comparison(crops, directory / "crop_comparison.png", sample)
        row = dict(id=sample, width=panels[0].width, height=panels[0].height, roi=[x, y, w, h],
            coverage=r["mask_pixels"] / (panels[0].width * panels[0].height) * 100,
            changed=r["different_from_telea_pixels"], mask=link(ROOT / r["inputs"]["mask"]["path"]),
            diff=link(OUT / r["outputs"]["difference_x4"]["path"]), thumb=link(baseline / "thumb.png"),
            note=notes.get(sample, "胸前亮斑性质不确定，可能是破损或饰物；不把它认定为误检。" if sample == "R01" else ""))
        row["full"] = dict(zip(("original", "telea", "own"), map(link, paths)))
        row["full"].update(overlay=link(baseline / "overlay.png"), comparison=link(directory / "comparison.png"))
        row["crop"] = dict(original=link(baseline / "crop_original.png"), telea=link(baseline / "crop_repaired.png"),
            own=link(directory / "crop_A.png"), overlay=link(baseline / "crop_overlay.png"), comparison=link(directory / "crop_comparison.png"))
        rows.append(row)
    write(OUT / "viewer_data.json", rows)
    (OUT / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")
    print(f"Built full-photo and native-crop comparisons for {len(rows)} sources: {OUT / 'index.html'}")


if __name__ == "__main__":
    build()
