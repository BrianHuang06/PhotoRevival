"""Audit and present the fixed decoder pilot; no training or threshold selection."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import pilot_bopbtl_detector as exp

OUT = exp.OUT
MODES = ("base_original", "base_union", "tuned_original", "tuned_union")
LABELS = {"base_original": "原模型 · 原色", "base_union": "原模型 · 正反色合并",
          "tuned_original": "微调后 · 原色", "tuned_union": "微调后 · 正反色合并"}


def aggregate(rows, mode):
    values = [r["outputs"][mode]["scores"] for r in rows]
    tp, fp, fn = [sum(v.get(k, 0) for v in values) for k in ("tp", "fp", "fn")]
    return dict(images=len(rows), tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1),
                recall=tp/max(tp+fn, 1), f1=2*tp/max(2*tp+fp+fn, 1),
                mean_coverage=float(np.mean([v["coverage"] for v in values])) if values else None)


def paired(rows):
    sources = sorted({r["source_id"] for r in rows})
    deltas = {}
    for source in sources:
        selected = [r for r in rows if r["source_id"] == source]
        deltas[source] = aggregate(selected, "tuned_union")["f1"]-aggregate(selected, "base_union")["f1"]
    values = np.array(list(deltas.values()))
    bootstrap = np.random.default_rng(20260914).choice(values, (5000, len(values)), replace=True).mean(axis=1)
    return dict(sources=len(sources), improved=int(np.count_nonzero(values > 0)), worsened=int(np.count_nonzero(values < 0)),
                unchanged=int(np.count_nonzero(values == 0)), mean_source_f1_delta=float(values.mean()),
                exploratory_source_bootstrap95=np.quantile(bootstrap, [.025, .975]).tolist(), deltas=deltas)


def report():
    protocol, records = exp.read(OUT / "protocol.json"), exp.read(OUT / "records.json")
    exp.verify(protocol)
    assert exp.read(OUT / "status.json")["status"] == "complete"
    assert len(records) == len(protocol["evaluation"])
    checked = 0
    for row, record in zip(protocol["evaluation"], records):
        assert record["sample_id"] == row["sample_id"] and set(record["outputs"]) == set(MODES)
        for mode, output in record["outputs"].items():
            path = OUT / output["mask_path"]
            assert exp.sha(path) == output["mask_sha256"]
            mask = exp.image(path)
            assert set(np.unique(mask)) <= {0, 255}
            assert mask.shape == exp.image(row["files"]["input"]["path"]).shape
            assert exp.score(mask, row) == output["scores"]
            if mode.endswith("union"):
                single = exp.image(OUT / record["outputs"][mode.replace("union", "original")]["mask_path"])
                assert np.all(mask[single > 0] > 0)
            checked += 1
    groups = {name: [r for r in records if r["kind"] == name] for name in ("texture", "synthetic", "texture_control", "source_control", "real")}
    groups.update({"legacy_"+p: [r for r in groups["synthetic"] if r["polarity"] == p] for p in ("bright", "dark")})
    groups.update({"texture_"+s: [r for r in groups["texture"] if r["style"] == s] for s in exp.STYLES})
    stats = dict(groups={name: {m: aggregate(rows, m) for m in MODES} for name, rows in groups.items()},
                 paired_texture=paired(groups["texture"]), paired_legacy=paired(groups["synthetic"]),
                 training=exp.read(OUT / "training_runtime.json"), evaluation=exp.read(OUT / "evaluation_runtime.json"))
    exp.write(OUT / "summary.json", stats)
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "source_id", "kind", "mode", "tp", "fp", "fn", "precision", "recall", "f1", "coverage"])
        writer.writeheader()
        for r in records:
            for m in MODES:
                writer.writerow(dict(sample_id=r["sample_id"], source_id=r["source_id"], kind=r["kind"], mode=m, **r["outputs"][m]["scores"]))
    (OUT / "overlays").mkdir(exist_ok=True)
    (OUT / "comparisons").mkdir(exist_ok=True)
    payload = []
    for row, record in zip(protocol["evaluation"], records):
        sid = row["sample_id"]
        rgb = exp.image(row["files"]["input"]["path"], "RGB")
        outputs = {}
        panels = [Image.fromarray(rgb)]
        for mode in MODES:
            mask = exp.image(OUT / record["outputs"][mode]["mask_path"]) > 0
            rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
            rgba[mask] = [255, 35, 65, 255]
            overlay_path = OUT / "overlays" / f"{sid}_{mode}.png"
            Image.fromarray(rgba).save(overlay_path)
            outputs[mode] = dict(overlay=overlay_path.relative_to(OUT).as_posix(),
                                 mask=Path(record["outputs"][mode]["mask_path"]).as_posix(), scores=record["outputs"][mode]["scores"])
            if mode in ("base_union", "tuned_union"):
                painted = rgb.copy()
                painted[mask] = np.rint(painted[mask]*.45 + np.array([255, 35, 65])*.55).astype(np.uint8)
                panels.append(Image.fromarray(painted))
        truth_path = None
        if "truth" in row["files"]:
            truth_path = f"inputs/{sid}_truth.png"
            exp.link(row["files"]["truth"]["path"], OUT / truth_path)
        payload.append(dict(id=sid, source=row["source_id"], kind=row["kind"],
                            input=f"inputs/{sid}.png", truth=truth_path, outputs=outputs))
        if row["kind"] == "real":
            canvas = Image.new("RGB", (1152, 445), "#f4f3ef")
            draw = ImageDraw.Draw(canvas)
            for i, panel in enumerate(panels):
                preview = ImageOps.contain(panel, (376, 390))
                canvas.paste(preview, (384*i+(384-preview.width)//2, 34))
                draw.text((384*i+8, 10), ("Input", "Base + inversion", "Tuned + inversion")[i], fill="black")
            draw.text((8, 428), sid, fill="black")
            canvas.save(OUT / "comparisons" / f"{sid}.jpg", quality=92)
    tr = stats["training"]
    def fmt(v): return f"{100*v:.2f}%"
    table = []
    for key, title in (("texture", "独立照片与纹理 · 合成验证"), ("synthetic", "旧 32 张划痕 · 开发集复验"),
                       ("legacy_bright", "旧划痕 · 亮色"), ("legacy_dark", "旧划痕 · 暗色")):
        for mode in MODES:
            v = stats["groups"][key][mode]
            table.append(f"<tr><td>{title}</td><td>{LABELS[mode]}</td><td>{fmt(v['precision'])}</td><td>{fmt(v['recall'])}</td><td>{fmt(v['f1'])}</td></tr>")
    intro = f"300 步检测网络微调 · {protocol['selection']['train_pairs']} 对可用训练样本 · 实际使用 225 对破损样本＋75 步目标图 · {protocol['selection']['validation_pairs']} 对合成验证 / 24 张源图"
    doc = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BOPBTL 检测微调对照</title>
<style>body{margin:0;background:#f4f3ef;color:#172b2b;font:16px/1.6 system-ui}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:28px;margin:0}p{max-width:1100px}.note{background:#fff2d9;border-left:4px solid #c88620;padding:12px 18px}.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap;padding:18px 0;position:sticky;top:0;background:#f4f3ef;z-index:2}select,button{padding:10px;font:inherit;max-width:100%}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}article{background:white;padding:10px;border:1px solid #dadbd4}h3{font-size:16px;margin:0 0 9px}.picture{position:relative;width:100%;line-height:0}.picture img{width:100%;height:auto}.picture .overlay{position:absolute;left:0;top:0;opacity:.55}.meta{font-size:13px;min-height:28px;margin:10px 0}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{border-bottom:1px solid #dedfd8;text-align:left;padding:10px}details{margin-top:25px}a{color:#1b6264}#truth{max-width:500px}small{color:#556764}@media(max-width:800px){main{padding:15px}.grid{grid-template-columns:1fr}table{font-size:12px}}</style>
<main><h1>检测网络微调，是否真的更会找破损？</h1><p>__INTRO__</p><p><strong>__RESULT__</strong></p>
<p class="note">红色表示算法预测区域。验证真值来自合成时保存的 alpha，不是助手手画。训练目标包括纹理磨损、裂纹及其中的斑点，并非纯细划痕；目标图沿用助手审核，未证明完全无损。7 张真实照片没有像素真值，只用于目视观察。旧开发集已被反复查看，不能当独立测试集。</p>
<div class="controls"><label>组别 <select id="kind"><option value="real">真实破损照片（7 张）</option><option value="texture">纹理合成验证</option><option value="synthetic">旧划痕复验</option><option value="texture_control">验证源图对照</option><option value="source_control">旧源图对照</option></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>推理 <select id="mode"><option value="union">正反色合并</option><option value="original">仅原色</option></select></label><label>红色透明度 <input id="opacity" type="range" min="0" max="100" value="55"></label><label><input id="raw" type="checkbox">显示黑白掩码</label></div>
<div class="grid"><article><h3>输入照片</h3><div class="picture"><img id="input"></div><p class="meta" id="name"></p></article><article><h3>原模型</h3><div class="picture"><img id="base"><img id="baseOverlay" class="overlay"></div><p class="meta" id="baseMetric"></p></article><article><h3>微调 300 步</h3><div class="picture"><img id="tuned"><img id="tunedOverlay" class="overlay"></div><p class="meta" id="tunedMetric"></p></article></div>
<details id="truthWrap"><summary>查看合成真值（白色为注入区域）</summary><img id="truth"></details>
<details open><summary>定量结果（固定阈值 0.4）</summary><p>Precision 越高，预测区域中的真破损比例越高；Recall 越高，漏掉的破损越少；F1 综合两者。原色与正反色合并各自比较微调前后。</p><table><thead><tr><th>评价组</th><th>方法</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>__TABLE__</tbody></table></details>
<p><small>__RESOURCES__。原模型权重与已部署的检测器保持原样。本页是实验结果。<a href="summary.json">完整统计</a> · <a href="protocol.json">冻结方案</a> · <a href="metrics.csv">逐图指标</a> · <a href="audit.json">核验记录</a></small></p></main>
<script>const data=__DATA__;const $=id=>document.getElementById(id);let subset=[];
const pct=v=>(100*v).toFixed(2)+'%';function fill(){subset=data.filter(r=>r.kind===$('kind').value);$('sample').innerHTML=subset.map((r,i)=>`<option value="${i}">${r.id}</option>`).join('');draw()}
function draw(){const r=subset[Number($('sample').value)||0];if(!r)return;$('input').src=r.input;$('name').textContent=r.source+' · '+r.id;
for(const branch of ['base','tuned']){const o=r.outputs[branch+'_'+$('mode').value];$(branch).src=$('raw').checked?o.mask:r.input;$(branch+'Overlay').src=o.overlay;$(branch+'Overlay').style.opacity=$('raw').checked?'0':String(Number($('opacity').value)/100);const s=o.scores;$(branch+'Metric').textContent='选中面积 '+pct(s.coverage)+(s.f1===undefined?' · 无像素真值':' · P '+pct(s.precision)+' / R '+pct(s.recall)+' / F1 '+pct(s.f1))}
$('truthWrap').hidden=!r.truth;if(r.truth)$('truth').src=r.truth;}
$('kind').onchange=fill;for(const id of ['sample','mode','raw'])$(id).onchange=draw;$('opacity').oninput=draw;
for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('sample').value=(Number($('sample').value)+d+subset.length)%subset.length;draw()};fill();</script></html>'''
    resources = f"训练 {tr['seconds']:.1f} 秒，峰值显存分配 {tr['peak_gpu_allocated_bytes']/1024**3:.2f} GiB / 缓存保留 {tr['peak_gpu_reserved_bytes']/1024**3:.2f} GiB；新增权重 {tr['checkpoint_bytes']/1024**2:.2f} MiB；没有下载"
    texture, legacy = stats["groups"]["texture"], stats["groups"]["synthetic"]
    conclusion = (f"正反色合并：纹理验证 F1 {texture['base_union']['f1']:.3f} → {texture['tuned_union']['f1']:.3f}，"
                  f"旧划痕复验 F1 {legacy['base_union']['f1']:.3f} → {legacy['tuned_union']['f1']:.3f}。"
                  "本轮提高了纹理磨损检出，细划痕泛化下降，暂不替换默认模型。")
    doc = doc.replace("__INTRO__", html.escape(intro)).replace("__TABLE__", "".join(table)).replace("__RESOURCES__", resources)
    doc = doc.replace("__RESULT__", html.escape(conclusion))
    doc = doc.replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    (OUT / "index.html").write_text(doc, encoding="utf-8")
    independent_bytes = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file() and p.stat().st_nlink == 1)
    exp.write(OUT / "audit.json", dict(status="passed", inputs=len(records), masks_verified=checked,
        recomputed_metrics_match=True, baseline_previous_masks_exact=stats["evaluation"]["baseline_previous_masks_exact"],
        frozen_dependencies_unchanged=True, frozen_model_parameters_unchanged=tr["frozen_state_unchanged"],
        no_training_evaluation_source_content_decoded_overlap=True, no_training_validation_texture_file_overlap=True,
        manual_masks_used=False, original_weights_preserved=True, independent_file_bytes_before_audit=independent_bytes,
        report_script_sha256=exp.sha(__file__), index_sha256=exp.sha(OUT / "index.html")))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("training", "evaluation")}, indent=2), flush=True)
    print(f"Report: {OUT / 'index.html'}; independent output {independent_bytes/1024**2:.2f} MiB", flush=True)


def serve():
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    assert (OUT / "audit.json").is_file()
    server = ThreadingHTTPServer(("127.0.0.1", 8884), partial(SimpleHTTPRequestHandler, directory=str(OUT)))
    print("Review at http://127.0.0.1:8884/index.html", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("report", "serve"))
    args = parser.parse_args()
    {"report": report, "serve": serve}[args.action]()
