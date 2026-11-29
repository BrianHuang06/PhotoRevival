"""Read-only scoring audit and interactive comparison for legacy detectors."""
from __future__ import annotations
import html
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import compare_legacy_scratch as exp

OUT, MODES = exp.OUT, exp.MODES
LABELS = {
    "rf_v1": "原随机森林 v1", "rf_v2": "原随机森林 v2",
    "legacy_rules": "原传统规则", "texture_rules": "原纹理规则",
    "ridge_v3": "后续线状规则 v3", "bopbtl_global": "BOPBTL 整图",
    "bopbtl_hybrid": "BOPBTL 当前分块", "bopbtl_union": "BOPBTL 整图＋反相",
}


def aggregate(records, mode, field="scores"):
    values = [r["outputs"][mode][field] for r in records]
    if not values:
        return None
    tp, fp, fn = (sum(v[k] for v in values) for k in ("tp", "fp", "fn"))
    return dict(images=len(values), sources=len({r["source_id"] for r in records}), tp=tp, fp=fp, fn=fn,
                precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1), f1=2*tp/max(2*tp+fp+fn, 1),
                mean_image_f1=float(np.mean([v["f1"] for v in values])),
                mean_boundary_f1_2px=float(np.mean([v["boundary_f1_2px"] for v in values])),
                mean_precision_within_2px=float(np.mean([v["precision_within_2px"] for v in values])),
                mean_recall_within_2px=float(np.mean([v["recall_within_2px"] for v in values])))


def summarize(records):
    paired = [r for r in records if set(r["outputs"]) == set(MODES)]
    synthetic = [r for r in paired if r["kind"] == "synthetic"]
    controls = [r for r in paired if r["kind"] == "source_control"]
    groups = {"all": synthetic}
    groups.update({name: [r for r in synthetic if r["width_class"] == name] for name in ("thin", "thick")})
    groups.update({name: [r for r in synthetic if r["polarity"] == name] for name in ("bright", "dark")})
    for width in ("thin", "thick"):
        for polarity in ("bright", "dark"):
            groups[width+"_"+polarity] = [r for r in synthetic if r["width_class"] == width and r["polarity"] == polarity]
    summary = dict(fully_paired_inputs=len(paired), fully_paired_synthetic=len(synthetic),
                   groups={group: {mode: aggregate(rows, mode) for mode in MODES} for group, rows in groups.items()},
                   raw_positive={mode: aggregate(synthetic, mode, "raw_positive_scores") for mode in MODES},
                   source_controls={mode: dict(images=len(controls), mean_coverage=float(np.mean([r["outputs"][mode]["scores"]["coverage"] for r in controls])) if controls else None) for mode in MODES},
                   performance={})
    rf = [r for r in paired if "joint_feature_extraction" in r]
    if rf:
        summary["performance"]["rf_joint"] = dict(images=len(rf),
            mean_joint_seconds=float(np.mean([r["joint_feature_extraction"]["seconds"]+sum(r["outputs"][m]["cost"]["classify_merge_seconds"] for m in ("rf_v1", "rf_v2")) for r in rf])),
            computed_patches=sum(r["joint_feature_extraction"]["computed"] for r in rf),
            reused_patches=sum(r["joint_feature_extraction"]["reused"] for r in rf))
    for mode in MODES[2:]:
        if paired:
            summary["performance"][mode] = dict(mean_seconds=float(np.mean([r["outputs"][mode]["cost"]["seconds"] for r in paired])), reused_timing=mode.startswith("bopbtl"))
    if len({r["source_id"] for r in synthetic}) == 8:
        sources = sorted({r["source_id"] for r in synthetic})
        intervals = {}
        for mode in MODES:
            if mode == "bopbtl_hybrid":
                continue
            differences = np.array([aggregate([r for r in synthetic if r["source_id"] == s], mode)["f1"] - aggregate([r for r in synthetic if r["source_id"] == s], "bopbtl_hybrid")["f1"] for s in sources])
            rng = np.random.default_rng(20260912)
            draws = differences[rng.integers(0, 8, (10000, 8))].mean(axis=1)
            intervals[mode] = dict(mean_source_f1_difference=float(differences.mean()),
                                   exploratory_95_interval=np.percentile(draws, [2.5, 97.5]).tolist(),
                                   per_source=dict(zip(sources, differences.tolist())))
        summary["exploratory_paired_difference_vs_hybrid"] = intervals
    return summary


def audit(protocol, records, complete):
    items = {i["sample_id"]: i for i in protocol["inputs"]}
    assert len(records) == len(items) == 47
    assert {r["sample_id"] for r in records} == set(items)
    checked = 0
    for record in records:
        item = items[record["sample_id"]]
        if complete:
            assert set(record["outputs"]) == set(MODES)
        for mode, output in record["outputs"].items():
            raw = np.asarray(Image.open(OUT / output["raw_path"]))
            mask = np.asarray(Image.open(OUT / output["mask_path"]))
            for name in ("raw", "mask"):
                assert exp.sha(OUT / output[name+"_path"]) == output[name+"_sha256"]
            assert list(mask.shape[::-1]) == item["working_size"] and mask.dtype == np.uint8
            np.testing.assert_array_equal(mask, (raw >= 128).astype(np.uint8)*255)
            assert float(np.mean(mask > 0)) == output["scores"]["coverage"]
            assert float(np.mean(raw > 0)) == output["raw_positive_scores"]["coverage"]
            if item["kind"] == "synthetic":
                truth, ignore = (np.asarray(Image.open(OUT / item[k+"_path"])) for k in ("truth", "ignore"))
                for array, key in ((mask, "scores"), (raw, "raw_positive_scores")):
                    expected = exp.metrics(array, truth, ignore)
                    assert all(expected[k] == output[key][k] for k in expected)
            if mode in item["references"]:
                np.testing.assert_array_equal(mask, np.asarray(Image.open(item["references"][mode]["path"])))
            checked += 1
    if complete:
        assert checked == 376
    return dict(complete=complete, inputs=47, masks_verified=checked, raw_outputs_preserved=True,
                primary_and_raw_positive_metrics_recomputed=True, frozen_hashes_match=True,
                reused_neural_outputs_pixel_exact=True, old_detector_sources_and_weights_unchanged=True,
                manual_masks_used=False)


def render(protocol, records, summary, complete):
    (OUT / "overlays").mkdir(exist_ok=True)
    (OUT / "comparisons").mkdir(exist_ok=True)
    items = {r["sample_id"]: r for r in protocol["inputs"]}
    payload = []
    for record in records:
        item = items[record["sample_id"]]
        rgb_image = Image.open(OUT / item["input_path"]).convert("RGB")
        overlays, painted = {}, {}
        for mode, output in record["outputs"].items():
            mask = np.asarray(Image.open(OUT / output["mask_path"])) > 0
            rgba = np.zeros((*mask.shape, 4), np.uint8)
            rgba[mask] = [255, 45, 65, 255]
            path = f"overlays/{item['sample_id']}_{mode}.png"
            Image.fromarray(rgba).save(OUT / path)
            overlays[mode] = dict(overlay=path, mask=output["mask_path"].replace("\\", "/"), raw=output["raw_path"].replace("\\", "/"), score=output["scores"])
            if item["kind"] == "real" or item["sample_id"] in ("s00_thick_dark", "s00_thin_bright"):
                pixels = np.asarray(rgb_image).copy()
                pixels[mask] = np.rint(pixels[mask]*.4 + np.array([255, 45, 65])*.6).astype(np.uint8)
                painted[mode] = Image.fromarray(pixels)
        if len(record["outputs"]) == len(MODES) and painted:
            for group, methods in (("legacy", MODES[:5]), ("neural", ("rf_v2", "bopbtl_global", "bopbtl_hybrid", "bopbtl_union"))):
                size = ImageOps.contain(rgb_image, (480, 650)).size
                board = Image.new("RGB", (size[0]*(1+len(methods)), size[1]+28), "#19212b")
                draw = ImageDraw.Draw(board)
                for index, mode in enumerate(("input",)+methods):
                    photo = rgb_image if mode == "input" else painted[mode]
                    board.paste(photo.resize(size), (index*size[0], 28))
                    draw.text((index*size[0]+5, 6), mode, fill="white")
                board.save(OUT / "comparisons" / f"{item['sample_id']}_{group}.jpg", quality=95)
        name = item["sample_id"]
        if item["kind"] == "synthetic":
            name += " · " + ("细 2px" if item["width_class"] == "thin" else "粗 6px") + " · " + ("亮划痕" if item["polarity"] == "bright" else "暗划痕")
        payload.append(dict(id=item["sample_id"], name=name, kind=item["kind"],
                            input=item["input_path"].replace("\\", "/"),
                            truth=item.get("truth_path", "").replace("\\", "/"), outputs=overlays))
    rows = []
    for mode in MODES:
        score = summary["groups"]["all"][mode]
        if score:
            dark = summary["groups"]["dark"][mode]
            area = summary["source_controls"][mode]["mean_coverage"]
            cells = f'<td>{score["precision"]:.1%}</td><td>{score["recall"]:.1%}</td><td>{score["f1"]:.3f}</td><td>{dark["recall"]:.1%}</td><td>{score["mean_boundary_f1_2px"]:.3f}</td><td>{area:.2%}</td>' if dark and area is not None else '<td colspan="6">等待完整配对</td>'
        else:
            cells = '<td colspan="6">等待合成图完成全部方法</td>'
        rows.append(f'<tr><td>{LABELS[mode]}</td>{cells}</tr>')
    observation_path = OUT / "interpretation.md"
    observations = observation_path.read_text(encoding="utf-8") if observation_path.exists() else "实验仍在进行，结论将在全部配对完成后记录。可先查看已完成图片；灰色空位表示尚未运行。"
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>原有划痕检测方法 · 统一复验</title><style>
    body{margin:0;background:#101821;color:#e9eef4;font:16px/1.65 system-ui;padding:24px}main{max-width:1800px;margin:auto}h1{font-size:28px}h2{font-size:20px}p{color:#bdcad7}a{color:#94d2ff}
    table{border-collapse:collapse;width:100%}td,th{padding:8px 12px;text-align:left;border-bottom:1px solid #35485b;white-space:nowrap}.tablewrap{overflow:auto}
    select,button{font:inherit;background:#243646;color:#e9eef4;border:1px solid #536d82;border-radius:6px;padding:6px;max-width:100%}button{cursor:pointer}button.active{background:#176e82}
    .controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:18px 0;position:sticky;top:0;background:#101821f5;padding:12px 0;z-index:2}
    .grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}figure{margin:0}figcaption{height:48px}.stack{position:relative;display:block;background:#1c2936;min-height:80px}img{display:block;width:100%}.overlay{position:absolute;inset:0;opacity:.6}
    .placeholder{padding:50px 10px;text-align:center;color:#b8c8d8}.observation{white-space:pre-wrap;padding:14px;border-left:3px solid #35a7a7;background:#182631}
    @media(max-width:900px){body{padding:12px}.grid{grid-template-columns:1fr}figcaption{height:auto;padding:8px 0}.controls{position:static}}
    </style><main><h1>原有划痕检测方法 · 同条件复验</h1>
    <p>状态：__STATUS__。47 张原输入不变：32 张合成划痕、8 张未注入来源图、7 张真实破损照片。八种方法均由程序生成掩码，没有人工修正。</p>
    <p>随机森林沿用保存的权重与原阈值；旧规则保持原参数。统一将输出 ≥128 的像素作为白色掩码，并保留原始模糊边缘输出。BOPBTL 三组复用已核对完全相同输入的历史结果。</p>
    <div class="tablewrap"><table><thead><tr><th>方法</th><th>注入精确率</th><th>注入召回率</th><th>注入 F1</th><th>暗划痕召回率</th><th>边界 F1（2px）</th><th>来源图候选面积</th></tr></thead><tbody>__ROWS__</tbody></table></div>
    <p>表格只统计八种方法全部完成的共同样本（当前合成 __COUNT__/32）。真值仅包括新增划痕，来源图可能已有损伤；候选面积不是严格误检率。真实照片没有像素真值，本轮也不是独立盲测。</p>
    <details><summary>实验观察与结论</summary><div class="observation">__OBSERVATIONS__</div></details>
    <p><a href="report.md">完整报告</a> · <a href="summary.json">分组数值</a> · <a href="protocol.json">冻结方案</a> · <a href="audit.json">校验记录</a></p>
    <div class="controls"><button data-kind="real">真实破损（7）</button><button data-kind="synthetic">合成划痕（32）</button><button data-kind="source_control">未注入原图（8）</button>
    <button id="previous">上一张</button><select id="sample" aria-label="选择照片"></select><button id="next">下一张</button><label>红色透明度 <input id="opacity" type="range" min="0" max="100" value="60"></label></div>
    <h2 id="sample-title"></h2><p id="truth"></p><div class="grid"><figure><figcaption>待检测原图</figcaption><a id="original-link" target="_blank"><img id="original"></a></figure>
    <figure><figcaption><select id="method-left" aria-label="左侧检测方式"></select></figcaption><div id="left-image"></div><p id="left-score"></p></figure>
    <figure><figcaption><select id="method-right" aria-label="右侧检测方式"></select></figcaption><div id="right-image"></div><p id="right-score"></p></figure></div>
    <script>const records=__DATA__,labels=__LABELS__;let currentKind='real';const sample=document.querySelector('#sample');
    const pct=n=>(n*100).toFixed(2)+'%';
    function update(){const r=records.find(x=>x.id===sample.value);if(!r)return;document.querySelector('#sample-title').textContent=r.name;document.querySelector('#original').src=r.input;document.querySelector('#original-link').href=r.input;
      document.querySelector('#truth').innerHTML=r.truth?`<a href="${r.truth}" target="_blank">查看新增划痕真值</a>`:'没有真实像素标签，不能由覆盖面积判断准确率。';
      for(const side of ['left','right']){const m=document.querySelector('#method-'+side).value,o=r.outputs[m],box=document.querySelector('#'+side+'-image'),score=document.querySelector('#'+side+'-score');
        if(!o){box.innerHTML='<div class="placeholder">该方法正在计算</div>';score.textContent='';continue;}
        box.innerHTML=`<a class="stack" href="${o.mask}" target="_blank"><img src="${r.input}"><img class="overlay" src="${o.overlay}"></a>`;
        score.innerHTML=`候选面积 ${pct(o.score.coverage)}`+(r.truth?` · 精确率 ${pct(o.score.precision)} · 召回率 ${pct(o.score.recall)} · F1 ${o.score.f1.toFixed(3)}`:'')+`<br><a href="${o.mask}" download>下载二值掩码</a> · <a href="${o.raw}" target="_blank">原始输出</a>`;
      }opacity();}
    function opacity(){document.querySelectorAll('.overlay').forEach(x=>x.style.opacity=document.querySelector('#opacity').value/100);}
    function filter(kind){currentKind=kind;sample.innerHTML='';records.filter(x=>x.kind===kind).forEach(r=>{const o=document.createElement('option');o.value=r.id;o.textContent=r.name;sample.append(o);});document.querySelectorAll('[data-kind]').forEach(x=>x.classList.toggle('active',x.dataset.kind===kind));update();}
    for(const side of ['left','right']){const select=document.querySelector('#method-'+side);for(const [key,name] of Object.entries(labels)){const o=document.createElement('option');o.value=key;o.textContent=name;select.append(o);}select.value=side==='left'?'rf_v2':'bopbtl_union';select.onchange=update;}
    document.querySelectorAll('[data-kind]').forEach(x=>x.onclick=()=>filter(x.dataset.kind));sample.onchange=update;document.querySelector('#opacity').oninput=opacity;
    for(const [id,direction] of [['previous',-1],['next',1]])document.querySelector('#'+id).onclick=()=>{sample.selectedIndex=(sample.selectedIndex+direction+sample.options.length)%sample.options.length;update();};filter('real');
    </script></main></html>'''
    page = page.replace("__STATUS__", "全部完成（376/376）" if complete else "计算进行中")
    page = page.replace("__ROWS__", "".join(rows)).replace("__COUNT__", str(summary["fully_paired_synthetic"]))
    page = page.replace("__OBSERVATIONS__", html.escape(observations))
    page = page.replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    page = page.replace("__LABELS__", json.dumps(LABELS, ensure_ascii=False))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    for item in payload:
        assert (OUT / item["input"]).is_file()
        if item["truth"]:
            assert (OUT / item["truth"]).is_file()
        for output in item["outputs"].values():
            for name in ("overlay", "mask", "raw"):
                assert (OUT / output[name]).is_file()
    assert not re.search(r"__[A-Z]+__", page)


def main():
    protocol = exp.verify_protocol()
    records = exp.read(OUT / "records.json")
    complete = exp.read(OUT / "status.json")["status"] == "complete"
    checked = audit(protocol, records, complete)
    summary = summarize(records)
    exp.write(OUT / "summary.json", summary)
    exp.write(OUT / "audit.json", checked)
    lines = ["# 原有划痕检测方法统一复验", "", "状态：" + ("全部完成，47×8＝376 个结果。" if complete else "计算进行中，仅统计所有方法齐全的配对；本报告会更新。"), "",
             "本轮沿用 47 张完全相同的工作图与程序生成的划痕真值。没有训练、下载或手工修正掩码。随机森林使用保存的原模型、原图块大小与步长；不把所有模型的阈值数值强行设成相同。",
             "原算法输出经模糊后包含灰度边缘；统一以 raw≥128 二值化作为主指标，另以 raw>0 报告边缘敏感性。两份结果都来自同一原始输出，没有按结果选择阈值。", "",
             "| 分组 | 方法 | 注入精确率 | 注入召回率 | 注入 F1 | 单图平均 F1 | 边界 F1（2px） |", "|---|---|---:|---:|---:|---:|---:|"]
    for group, scores in summary["groups"].items():
        for mode, score in scores.items():
            if score:
                lines.append(f'| {group} | {LABELS[mode]} | {score["precision"]:.4%} | {score["recall"]:.4%} | {score["f1"]:.5f} | {score["mean_image_f1"]:.5f} | {score["mean_boundary_f1_2px"]:.5f} |')
    lines += ["", "## 原始模糊边缘的敏感性对照（raw>0）", "", "| 方法 | 精确率 | 召回率 | F1 |", "|---|---:|---:|---:|"]
    for mode, score in summary["raw_positive"].items():
        if score:
            lines.append(f'| {LABELS[mode]} | {score["precision"]:.4%} | {score["recall"]:.4%} | {score["f1"]:.5f} |')
    lines += ["", "## 计算与实现", "", "随机森林两版共有的 416 个特征只计算一次，v1 另补 3 个原特征。仅复用同一来源、同一坐标且灰度内容摘要一致的小块；四个 CPU 进程顺序处理不同图像。保留旧扫描方式在右/下边缘可能留下的未覆盖像素，数量记录在逐图 cost 中。",
              "小图检查和固定第一张真实图的 256×256 左上裁剪，均将优化实现与原始 detect 完整输出逐像素比较；记录在 preflight_processes.json 和 implementation_check.json。该裁剪只用于实现核对和速度测量，不用于选择参数或划痕质量结论。",
              "两版随机森林联合时间包括公共特征计算与各自分类/合并，不能把公共计算排除后宣称单模型特别快。跨合成变体的缓存进一步降低了批量成本；旧代码单独运行时间只在固定小裁剪上实测。BOPBTL 耗时来自前轮，硬件负载与线程设置不完全相同，不作为严格速度排名。"]
    if "rf_joint" in summary["performance"]:
        runtime = summary["performance"]["rf_joint"]
        lines += ["", f'当前 {runtime["images"]} 张完整输入，两版随机森林合跑平均 {runtime["mean_joint_seconds"]:.2f} 秒/张；计算 {runtime["computed_patches"]:,} 个小块，复用 {runtime["reused_patches"]:,} 个小块。']
    lines += ["", "## 适用范围", ""] + ["- " + x for x in protocol["limitations"]]
    if (OUT / "interpretation.md").exists():
        lines += ["", (OUT / "interpretation.md").read_text(encoding="utf-8")]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render(protocol, records, summary, complete)
    checked.update(viewer_asset_paths_verified=True, report_source_sha256=exp.sha(__file__),
                   artifact_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()))
    exp.write(OUT / "audit.json", checked)
    print(json.dumps(dict(audit=checked, overall=summary["groups"]["all"], performance=summary["performance"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
