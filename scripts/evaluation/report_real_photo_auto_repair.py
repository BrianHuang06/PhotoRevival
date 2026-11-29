"""Local visual review of full-photo automatic scratch detection and Telea repair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preview_real_photo_auto_repair import DEFAULT_OUTPUT, read, write


def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)


def comparison(panels, labels, sample, destination, fit=None):
    if fit:
        panels = [ImageOps.contain(p, fit, Image.Resampling.LANCZOS) for p in panels]
    width, height = panels[0].size
    board = Image.new("RGB", (width * 3, height + 42), "#151d28")
    draw = ImageDraw.Draw(board)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        board.paste(panel, (i * width, 42))
        draw.text((i * width + 8, 8), f"{sample} · {label}", font=font(17), fill="#eef3f9")
    board.save(destination)


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>30 张照片 · 自动检测与修复</title>
<style>
:root{color-scheme:dark;--bg:#0c1119;--card:#151e2a;--line:#2a394b;--ink:#edf3fa;--muted:#afbed0;--accent:#8fcbff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 'Microsoft YaHei',system-ui,sans-serif}
main{max-width:1820px;margin:auto;padding:32px}h1{font-size:32px;line-height:1.3;margin:8px 0 14px}h2{font-size:22px;margin:0}
p{margin:9px 0}a{color:var(--accent)}button,select{font:inherit}button{cursor:pointer;background:#1a2738;color:var(--ink);border:1px solid #43566f;border-radius:7px;padding:8px 13px}button:hover{border-color:var(--accent)}button:focus-visible,a:focus-visible{outline:3px solid var(--accent);outline-offset:3px}button[aria-pressed=true]{background:#b1d9ff;color:#0a2138;border-color:#b1d9ff}button:disabled{opacity:.35;cursor:default}
.eyebrow{font-size:13px;color:var(--accent);letter-spacing:.12em}.lead{max-width:1100px;color:var(--muted)}.stats{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}.stat{background:var(--card);border:1px solid var(--line);padding:13px 20px;border-radius:10px;min-width:160px}.stat strong{font-size:26px;display:block;font-weight:600}.stat span{color:var(--muted);font-size:13px}
.notice{border-left:3px solid #e5b66d;background:#211e1a;padding:12px 18px;color:#dfd2be;margin:18px 0}.viewer{border:1px solid var(--line);background:var(--card);border-radius:12px;overflow:hidden}.toolbar{padding:20px;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.meta{color:var(--muted);font-size:13px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:2px;background:var(--line)}figure{margin:0;background:#101821;min-width:0}figcaption{padding:12px 16px;font-weight:600;display:flex;justify-content:space-between;gap:8px;align-items:center}figcaption small{font-size:12px;color:var(--muted);font-weight:400}.viewport{height:min(64vh,830px);overflow:auto;scrollbar-width:thin;position:relative;background:#080c12}.viewport img{display:block;width:100%;height:100%;object-fit:contain}.native .viewport img{width:auto;height:auto;max-width:none;object-fit:initial}.native .viewport{height:560px}.viewer-note{padding:12px 20px;color:var(--muted)}.finding{color:#ffe0a8}.links{padding:0 20px 18px;display:flex;gap:20px;flex-wrap:wrap;font-size:13px}.hold{padding:3px 9px;font-size:12px}.photos{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;margin:20px 0}.photo{padding:0;text-align:left;overflow:hidden;background:var(--card);border:1px solid var(--line)}.photo img{width:100%;height:145px;object-fit:contain;background:#080c12;display:block}.photo div{padding:10px 12px}.photo span{display:block;font-size:12px;color:var(--muted)}.photo[aria-pressed=true]{background:#1b334d;color:var(--ink);outline:2px solid var(--accent)}.photo[aria-pressed=true] span{color:#c8e0f9}details{margin-top:24px;border-top:1px solid var(--line);padding-top:18px;color:var(--muted)}summary{cursor:pointer;color:var(--ink)}.small{font-size:13px;color:var(--muted)}footer{padding-top:24px;color:var(--muted);font-size:13px}
@media(max-width:850px){main{padding:18px}h1{font-size:25px}.grid{grid-template-columns:1fr}.viewport{height:65vh}.photos{grid-template-columns:repeat(3,minmax(0,1fr))}.photo img{height:120px}.toolbar{padding:15px}.native .viewport{height:420px}.stat{min-width:130px;flex:1}}
</style></head><body><main>
<div class="eyebrow">PHOTOREVIVAL · 真实照片查看</div>
<h1>让检测器圈出划痕，再看修复后的照片</h1>
<p class="lead">同一批 30 张完整原图，由当前默认的 U-Net 自动检测，再把检测范围交给 Telea 修复。中间的红色是检测器的判断；右侧是按这个范围实际修复后的结果。</p>
<div class="stats"><div class="stat"><strong>30 / 30</strong><span>完整原图已处理</span></div><div class="stat"><strong>自动掩码</strong><span>所有照片使用同一组参数</span></div><div class="stat"><strong>0 像素</strong><span>检测范围之外的修改</span></div><div class="stat"><strong>原尺寸 PNG</strong><span>每张原图、掩码和结果均可打开</span></div></div>
<div class="notice">这是一轮视觉检查。红色区域可能圈错，没圈出的划痕也会留在修复图里。候选面积只表示圈出了多少，不能当作准确率。修复较宽区域时，也可能留下模糊或涂抹痕迹。</div>
<section class="viewer" id="viewer" aria-label="当前照片对照">
<div class="toolbar"><div><h2 id="title"></h2><div id="meta" class="meta" aria-live="polite"></div></div><div class="controls"><button id="previous" type="button">← 上一张</button><button id="next" type="button">下一张 →</button></div></div>
<div class="toolbar" style="padding-top:0"><div class="controls"><button id="full" type="button" aria-pressed="true">整张照片</button><button id="crop" type="button" aria-pressed="false">局部细节</button><button id="native" type="button" aria-pressed="false">1:1 像素查看</button></div><span class="meta">1:1 模式下可滚动，三栏位置同步</span></div>
<div class="grid" id="panels">
<figure><figcaption>原图 <small>输入照片</small></figcaption><div class="viewport"><img id="original" alt="当前照片原图"></div></figure>
<figure><figcaption>自动圈出的划痕 <small>红色为候选</small></figcaption><div class="viewport"><img id="overlay" alt="当前照片的自动检测红色叠加图"></div></figure>
<figure><figcaption>修复后 <button type="button" class="hold" id="hold">按住看原图</button></figcaption><div class="viewport"><img id="repaired" alt="当前照片的 Telea 修复结果"></div></figure>
</div>
<div class="viewer-note"><div id="view-note"></div><div id="finding" class="finding"></div></div>
<div class="links"><a id="source-link" target="_blank" rel="noopener">打开原图</a><a id="mask-link" target="_blank" rel="noopener">打开黑白掩码</a><a id="repair-link" target="_blank" rel="noopener">打开原尺寸修复图</a><a id="comparison-link" target="_blank" rel="noopener">打开三栏对比图</a></div>
</section>
<h2 style="margin-top:30px">选择照片</h2><p class="small">全部 30 张都保留在这里。可用键盘 ← → 切换；局部细节沿用上轮查看位置，检测与修复均在完整原图上完成。</p>
<div class="photos" id="photos"></div>
<details><summary>本轮使用的方法与文件</summary><p>检测器：local-unet-overlap-v1，Microsoft 老照片修复项目的本地预训练 U-Net；灵敏度 0.5，对应阈值 0.4。检测工作图长边最多 1600 像素，并使用整图上下文和重叠窗口；预测掩码恢复为原图尺寸。此处的“1:1”指结果查看尺寸，不代表检测网络完全按原生像素推理。</p><p>修复：OpenCV Telea，半径 3，使用原尺寸照片和原始预测掩码，不扩张掩码。未被预测覆盖的像素保持输入值。响应值是未校准的模型分数，不是划痕概率。</p><p>这轮没有使用上轮助手绘制的标签或掩码进行检测、修复或评分；没有训练模型。真实照片缺少独立干净参考，因此不报告准确率、召回率或 PSNR。全部 30 张的预测结果已经用于查看，后续不能把这些结果称为未见盲测。</p><p><a href="protocol.json">输入与参数记录</a> · <a href="records.json">逐图结果记录</a> · <a href="verification.json">文件与像素核验</a> · <a href="overview.png">30 张整图总览</a></p></details>
<footer>2026-10-22 · 自动检测 → 自动掩码 → 局部修复。原始数据文件保持不变。</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const rows=JSON.parse(document.getElementById('data').textContent);
const byId=id=>document.getElementById(id);
let index=0,mode='full',native=false,syncing=false,held=false;
const viewports=[...document.querySelectorAll('.viewport')];
function path(key){return rows[index][mode][key]}
function release(){held=false;byId('repaired').src=path('repaired')}
function render(){
  const r=rows[index];held=false;
  byId('title').textContent=`${r.id} · ${index+1} / ${rows.length}`;
  byId('meta').textContent=`${r.width} × ${r.height} 像素 · 自动候选面积 ${r.coverage.toFixed(2)}% · 实际修改 ${r.changed.toLocaleString()} 像素`;
  for(const key of ['original','overlay','repaired'])byId(key).src=path(key);
  byId('panels').classList.toggle('native',native);
  byId('full').setAttribute('aria-pressed',String(mode==='full'));
  byId('crop').setAttribute('aria-pressed',String(mode==='crop'));
  byId('native').setAttribute('aria-pressed',String(native));
  byId('view-note').textContent=mode==='crop'?`局部：左上角 (${r.roi[0]}, ${r.roi[1]})，${r.roi[2]} × ${r.roi[3]} 像素。`:'当前显示整张照片；可切换局部细节或 1:1 像素查看。';
  byId('finding').textContent=r.note?'查看提示：'+r.note:'';
  byId('source-link').href=r.full.original;byId('mask-link').href=r.mask;
  byId('repair-link').href=r.full.repaired;byId('comparison-link').href=r[mode].comparison;
  byId('previous').disabled=index===0;byId('next').disabled=index===rows.length-1;
  document.querySelectorAll('.photo').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
  viewports.forEach(v=>{v.scrollLeft=0;v.scrollTop=0});
}
function step(delta){const n=Math.max(0,Math.min(rows.length-1,index+delta));if(n!==index){index=n;render()}}
byId('previous').onclick=()=>step(-1);byId('next').onclick=()=>step(1);
byId('full').onclick=()=>{mode='full';render()};byId('crop').onclick=()=>{mode='crop';render()};
byId('native').onclick=()=>{native=!native;render()};
for(const [i,r] of rows.entries()){
  const b=document.createElement('button');b.type='button';b.className='photo';b.setAttribute('aria-pressed',String(i===index));
  const img=document.createElement('img');img.src=r.thumb;img.alt=r.id+' 原图缩略图';img.loading='lazy';
  const d=document.createElement('div');d.textContent=r.id;
  const s=document.createElement('span');s.textContent=`候选面积 ${r.coverage.toFixed(2)}%`;d.append(s);b.append(img,d);
  b.onclick=()=>{index=i;render();byId('viewer').scrollIntoView({behavior:'smooth',block:'start'})};byId('photos').append(b);
}
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight'){e.preventDefault();step(1)}else if(e.key==='ArrowLeft'){e.preventDefault();step(-1)}});
viewports.forEach(v=>v.addEventListener('scroll',()=>{if(!native||syncing)return;syncing=true;viewports.forEach(other=>{if(other!==v){other.scrollLeft=v.scrollLeft;other.scrollTop=v.scrollTop}});requestAnimationFrame(()=>syncing=false)}));
const hold=byId('hold');
hold.addEventListener('pointerdown',e=>{held=true;hold.setPointerCapture(e.pointerId);byId('repaired').src=path('original')});
hold.addEventListener('pointerup',release);hold.addEventListener('pointercancel',release);
hold.addEventListener('lostpointercapture',()=>{if(held)release()});
hold.addEventListener('keydown',e=>{if(e.key===' '||e.key==='Enter'){e.preventDefault();held=true;byId('repaired').src=path('original')}});
hold.addEventListener('keyup',e=>{if(e.key===' '||e.key==='Enter')release()});hold.addEventListener('blur',()=>{if(held)release()});
render();
</script></body></html>'''


def build(output):
    complete = read(output / "complete.json")
    if complete["source_count"] != 30:
        raise ValueError("Incomplete preview batch")
    records = read(output / "records.json")
    notes_path = output / "visual_review.json"
    notes = read(notes_path).get("notes", {}) if notes_path.exists() else {}
    rows = []
    labels = ["原图", "自动检测", "Telea 修复"]
    overview = Image.new("RGB", (1500, 6 * 275), "#111923")
    draw = ImageDraw.Draw(overview)
    for i, r in enumerate(records):
        sample = r["sample_id"]
        directory = output / "images" / sample
        panels = [Image.open(directory / f"{name}.png").convert("RGB") for name in ("original", "overlay", "repaired")]
        comparison(panels, labels, sample, directory / "comparison.png", (500, 650))
        x, y, w, h = r["source"]["display_roi"]
        crops = [p.crop((x, y, x + w, y + h)) for p in panels]
        for crop, name in zip(crops, ("original", "overlay", "repaired")):
            crop.save(directory / f"crop_{name}.png")
        comparison(crops, labels, sample, directory / "crop_comparison.png")
        thumb = ImageOps.contain(panels[0], (280, 230), Image.Resampling.LANCZOS)
        thumb.save(directory / "thumb.png")
        px, py = (i % 5) * 300, (i // 5) * 275
        overview.paste(thumb, (px + (300 - thumb.width) // 2, py))
        draw.text((px + 12, py + 235), f"{sample} · 候选 {r['detector']['coverage'] * 100:.2f}%", font=font(17), fill="white")
        prefix = f"images/{sample}"
        row = dict(id=sample, width=panels[0].width, height=panels[0].height,
                   coverage=r["detector"]["coverage"] * 100, changed=r["changed_pixels"],
                   roi=[x, y, w, h], mask=f"{prefix}/mask.png", thumb=f"{prefix}/thumb.png", note=notes.get(sample, ""))
        row["full"] = {name: f"{prefix}/{name}.png" for name in ("original", "overlay", "repaired", "comparison")}
        row["crop"] = {name: f"{prefix}/crop_{name}.png" for name in ("original", "overlay", "repaired", "comparison")}
        rows.append(row)
    overview.save(output / "overview.png")
    write(output / "viewer_data.json", rows)
    page = PAGE.replace("__DATA__", json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c"))
    (output / "index.html").write_text(page, encoding="utf-8")
    print(f"Built 30 full and 30 native-crop comparisons: {output / 'index.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    build(parser.parse_args().output.resolve())
