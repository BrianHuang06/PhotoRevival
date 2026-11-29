"""Audit, summarize and display the frozen polarity experiment. No inference."""
from __future__ import annotations

import html
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import scratch_polarity_ablation as experiment
from report_scratch_scale import aggregate, paired_interval

OUT, MODES = experiment.OUT, experiment.MODES
LABELS = {"original": "A · 原图检测", "inverted": "B · 反相检测", "union": "C · 两路合并"}


def audit(protocol, records):
    assert experiment.read(OUT / "status.json")["status"] == "complete"
    items = {r["sample_id"]: r for r in protocol["inputs"]}
    assert len(records) == len(items) == 47
    assert {r["sample_id"] for r in records} == set(items)
    for record in records:
        item = items[record["sample_id"]]
        masks = {}
        for mode in MODES:
            output = record["outputs"][mode]
            assert experiment.sha(OUT / output["mask_path"]) == output["mask_sha256"]
            mask = np.asarray(Image.open(OUT / output["mask_path"]))
            masks[mode] = mask > 0
            assert mask.dtype == np.uint8 and list(mask.shape[::-1]) == item["working_size"]
            assert set(np.unique(mask)).issubset({0, 255})
            scores = output["thresholds"]["0.4"]
            assert float(np.mean(mask > 0)) == scores["coverage"]
            if item["kind"] == "synthetic":
                truth = np.asarray(Image.open(OUT / item["truth_path"]))
                ignore = np.asarray(Image.open(OUT / item["ignore_path"]))
                expected = experiment.metrics(mask, truth, ignore)
                assert all(expected[k] == scores[k] for k in expected)
        np.testing.assert_array_equal(masks["original"], np.asarray(Image.open(item["baseline_mask_path"])) > 0)
        np.testing.assert_array_equal(masks["union"], masks["original"] | masks["inverted"])
        extra = masks["union"] & ~masks["original"]
        saved = record["union_added"]["0.4"]
        assert int(extra.sum()) == saved["selected_pixels"]
        if item["kind"] == "synthetic":
            assert int((extra & (truth > 0) & (ignore == 0)).sum()) == saved["tp"]
            assert int((extra & (truth == 0) & (ignore == 0)).sum()) == saved["outside_truth"]
    return dict(inputs=47, masks=141, original_matches_previous_global256_masks=47,
                primary_pixel_metrics_recomputed=True, exact_union_verified=True,
                protocol_source_input_output_dependency_hashes_verified=True,
                production_detector_unchanged=True, manual_masks_used=False)


def summarize(records):
    synthetic = [r for r in records if r["kind"] == "synthetic"]
    controls = [r for r in records if r["kind"] == "source_control"]
    groups = {"all": synthetic}
    groups.update({name: [r for r in synthetic if r["width_class"] == name] for name in ("thin", "thick")})
    groups.update({name: [r for r in synthetic if r["polarity"] == name] for name in ("bright", "dark")})
    for width in ("thin", "thick"):
        for polarity in ("bright", "dark"):
            groups[f"{width}_{polarity}"] = [r for r in synthetic if r["width_class"] == width and r["polarity"] == polarity]
    result = dict(groups={name: {m: aggregate(rows, m) for m in MODES} for name, rows in groups.items()},
                  secondary_thresholds={str(t): {name: {m: aggregate(rows, m, str(t)) for m in MODES}
                                                for name, rows in groups.items()} for t in (.2, .6)},
                  source_controls={m: dict(mean_coverage=float(np.mean([r["outputs"][m]["thresholds"]["0.4"]["coverage"] for r in controls]))) for m in MODES},
                  performance={m: dict(mean_seconds=float(np.mean([r["outputs"][m]["seconds"] for r in records])),
                                       network_calls_per_image=1 if m != "union" else 2) for m in MODES},
                  paired_source_bootstrap=paired_interval(synthetic, "original", "union"),
                  incremental={})
    for name, rows in groups.items():
        values = [r["union_added"]["0.4"] for r in rows]
        tp = sum(v["tp"] for v in values)
        outside = sum(v["outside_truth"] for v in values)
        result["incremental"][name] = dict(tp=tp, outside_truth=outside,
                                          incremental_injection_precision=tp / max(tp + outside, 1))
    return result


def render(protocol, records, summary):
    (OUT / "overlays").mkdir(exist_ok=True)
    (OUT / "comparisons").mkdir(exist_ok=True)
    items = {r["sample_id"]: r for r in protocol["inputs"]}
    cards = []
    ordering = {"real": 0, "synthetic": 1, "source_control": 2}
    for record in sorted(records, key=lambda r: (ordering[r["kind"]], r["sample_id"])):
        item = items[record["sample_id"]]
        original = Image.open(OUT / item["input_path"]).convert("RGB")
        images = [original]
        figures = [f'<figure><figcaption>待检测原图</figcaption><a href="{item["input_path"]}" target="_blank"><img src="{item["input_path"]}" loading="lazy"></a></figure>']
        base_mask = np.asarray(Image.open(OUT / record["outputs"]["original"]["mask_path"])) > 0
        for mode in MODES:
            output = record["outputs"][mode]
            mask = np.asarray(Image.open(OUT / output["mask_path"])) > 0
            rgba = np.zeros((*mask.shape, 4), np.uint8)
            rgba[mask] = [255, 65, 95, 255]
            if mode == "union":
                rgba[mask & ~base_mask] = [30, 220, 220, 255]
            path = f"overlays/{item['sample_id']}_{mode}.png"
            Image.fromarray(rgba).save(OUT / path)
            pixels = np.asarray(original).copy()
            pixels[mask] = np.rint(pixels[mask] * .4 + rgba[..., :3][mask] * .6).astype(np.uint8)
            images.append(Image.fromarray(pixels))
            score = output["thresholds"]["0.4"]
            caption = f"候选面积 {score['coverage']:.2%} · {output['seconds']:.2f} 秒"
            if item["kind"] == "synthetic":
                caption += f"<br>注入精确率 {score['precision']:.1%} · 召回率 {score['recall']:.1%}"
            figures.append(f'''<figure><figcaption>{LABELS[mode]}</figcaption><a class="stack" href="{output['mask_path']}" target="_blank">
            <img src="{item['input_path']}" loading="lazy"><img class="overlay" src="{path}" loading="lazy"></a><p>{caption}<br>
            <a href="{output['mask_path']}" download>下载工作尺寸掩码</a></p></figure>''')
        name = item["sample_id"]
        if item["kind"] == "synthetic":
            name += " · " + ("细划痕 2 px" if item["width_class"] == "thin" else "粗划痕 6 px")
            name += " · " + ("亮" if item["polarity"] == "bright" else "暗")
        note = f'<a href="{item["truth_path"]}" target="_blank">查看程序生成的新增划痕真值</a>' if "truth_path" in item else "没有真实像素标签；候选覆盖率不能当作准确率。"
        cards.append(f'<article data-kind="{item["kind"]}"><h2>{html.escape(name)}</h2><p>{note}</p><div class="grid">{"".join(figures)}</div></article>')
        if item["kind"] == "real" or item["sample_id"].startswith("s00"):
            size = ImageOps.contain(original, (600, 750)).size
            board = Image.new("RGB", (size[0] * 4, size[1] + 32), "#19212b")
            draw = ImageDraw.Draw(board)
            for index, (value, title) in enumerate(zip(images, ("Input", "A: original", "B: inverted", "C: union (cyan = added)"))):
                board.paste(value.resize(size), (index * size[0], 32))
                draw.text((index * size[0] + 5, 8), title, fill="white")
            board.save(OUT / "comparisons" / f"{item['sample_id']}.jpg", quality=95)
    rows = []
    for mode in MODES:
        score = summary["groups"]["all"][mode]
        dark = summary["groups"]["dark"][mode]
        bright = summary["groups"]["bright"][mode]
        rows.append(f'<tr><td>{LABELS[mode]}</td><td>{score["precision"]:.1%}</td><td>{score["recall"]:.1%}</td><td>{score["f1"]:.3f}</td><td>{dark["recall"]:.1%}</td><td>{bright["recall"]:.1%}</td><td>{summary["source_controls"][mode]["mean_coverage"]:.2%}</td></tr>')
    interpretation = (OUT / "interpretation.md").read_text(encoding="utf-8") if (OUT / "interpretation.md").exists() else "定性观察尚未添加；下表是程序计算的结果。"
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>自动划痕检测 · 灰度反相对照</title><style>
    body{margin:0;padding:24px;background:#111820;color:#e7edf4;font:16px/1.65 system-ui}main{max-width:2300px;margin:auto}h1{font-size:28px}h2{font-size:18px}
    p{color:#bdc9d5}a{color:#92cdff}header{position:sticky;top:0;background:#111820f2;padding:12px 0;z-index:3}
    button{font:inherit;color:#e7edf4;background:#273646;border:1px solid #52677b;border-radius:7px;padding:7px 12px;cursor:pointer}button.active{background:#225d76}
    .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}figure{margin:0;min-width:0}figcaption{padding:5px 0}img{width:100%;display:block}
    .stack{position:relative;display:block}.overlay{position:absolute;inset:0;opacity:.6}article{border-top:1px solid #405061;padding:16px 0}
    table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #405061;padding:9px;text-align:left}.tablewrap{overflow:auto}
    .interpretation{white-space:pre-wrap;border-left:3px solid #36aaa9;padding:15px;background:#19242e}[hidden]{display:none!important}
    @media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}body{padding:12px}}</style><main>
    <h1>自动划痕检测 · 原图与反相对照</h1>
    <p>沿用上一轮 47 张输入：32 张合成划痕、8 张未添加划痕的来源图、7 张真实破损照片。
    同一模型、同一整图尺度、阈值固定 0.4。B 只反转灰度亮暗，坐标不变；C 合并两路候选。全部掩码由程序生成。</p>
    <p>合并图中<span style="color:#ff415f">红色是 A 已有候选</span>，<span style="color:#1edcdc">青色是反相新增候选</span>。B 的检测结果叠在原图上便于比较；这些是检测结果，不是修复后的照片。</p>
    <div class="tablewrap"><table><thead><tr><th>方式</th><th>注入精确率</th><th>注入召回率</th><th>注入 F1</th><th>暗划痕召回率</th><th>亮划痕召回率</th><th>来源图候选面积</th></tr></thead><tbody>''' + "".join(rows) + '''</tbody></table></div>
    <p>合成真值只涵盖新增划痕；原有损伤也可能被统计为误检。来源图不是可靠无损负样本，候选面积不等于误检率。这是重复使用开发来源的小样本对照，真实照片没有像素真值。</p>
    <details open><summary>本轮结论与观察</summary><div class="interpretation">''' + html.escape(interpretation) + '''</div></details>
    <p><a href="report.md">完整报告</a> · <a href="summary.json">分组指标</a> · <a href="protocol.json">冻结方案</a> · <a href="audit.json">核对记录</a></p>
    <header><button class="active" data-filter="real">真实破损（7）</button> <button data-filter="synthetic">合成划痕（32）</button>
    <button data-filter="source_control">未添加划痕原图（8）</button> <label>叠加透明度 <input id="opacity" type="range" min="0" max="100" value="60"></label></header>
    ''' + "".join(cards) + '''<script>
    function filter(kind){document.querySelectorAll('article').forEach(x=>x.hidden=x.dataset.kind!==kind);document.querySelectorAll('button').forEach(x=>x.classList.toggle('active',x.dataset.filter===kind))}
    document.querySelectorAll('button').forEach(x=>x.onclick=()=>filter(x.dataset.filter));filter('real');
    document.querySelector('#opacity').oninput=e=>document.querySelectorAll('.overlay').forEach(x=>x.style.opacity=e.target.value/100);
    </script></main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    for reference in re.findall(r'(?:href|src)="([^"]+)"', page):
        assert (OUT / reference).is_file(), reference


def main():
    protocol = experiment.verify_protocol()
    records = experiment.read(OUT / "records.json")
    audit_result = audit(protocol, records)
    summary = summarize(records)
    experiment.write(OUT / "summary.json", summary)
    experiment.write(OUT / "audit.json", audit_result)
    lines = ["# 自动划痕检测：灰度反相对照", "",
             "固定同一批 47 张输入，8 个合成来源 × 4 种划痕，7 张真实照片；三组均使用整图检测尺度，主阈值 0.4。没有训练、下载或手工掩码。",
             "A 是上一轮 global256 基线，B 将灰度反相后输入同一检测器，C 对两个响应图取最大值。所有 47 张 A 掩码均逐像素复现上一轮。",
             "这次验证反相影响，不直接等于当前分块生产检测器加反相的效果。", "",
             "| 分组 | 方法 | 注入精确率 | 注入召回率 | 注入 F1 | 单图平均 F1 |", "|---|---|---:|---:|---:|---:|"]
    for group, scores in summary["groups"].items():
        for mode, score in scores.items():
            lines.append(f'| {group} | {LABELS[mode]} | {score["precision"]:.4%} | {score["recall"]:.4%} | {score["f1"]:.5f} | {score["mean_image_f1"]:.5f} |')
    lines += ["", "## 附加候选与计算开销", "", "| 方法 | 来源图平均候选面积 | 每图平均推理秒数 |", "|---|---:|---:|"]
    for mode in MODES:
        lines.append(f'| {LABELS[mode]} | {summary["source_controls"][mode]["mean_coverage"]:.4%} | {summary["performance"][mode]["mean_seconds"]:.3f} |')
    extra = summary["incremental"]["all"]
    lines += ["", f'合并较 A 新增命中注入划痕 {extra["tp"]:,} 像素，新增注入真值外候选 {extra["outside_truth"]:,} 像素；增量注入精确率 {extra["incremental_injection_precision"]:.2%}。真值外候选不全是实际误检，来源图可能已有损伤。',
              "时间为共享模型加载后的 CPU 推理成本；C 包含两次网络前向，不重复加载权重。输入读取、报告渲染等不包括在每图推理时间内。", "",
              "## 预先固定的辅助阈值", "", "| 阈值 | 方法 | 精确率 | 召回率 | F1 |", "|---|---|---:|---:|---:|"]
    for threshold, groups in summary["secondary_thresholds"].items():
        for mode, score in groups["all"].items():
            lines.append(f'| {threshold} | {LABELS[mode]} | {score["precision"]:.3%} | {score["recall"]:.3%} | {score["f1"]:.5f} |')
    interval = summary["paired_source_bootstrap"]
    lines += ["", "未按结果更换主阈值；完整分组与增量统计保存在 summary.json。",
              f'按 8 个来源分别汇总 F1 后，C−A 的平均差值为 {interval["mean_f1_difference"]:.5f}；按来源配对重采样的探索性 95% 区间为 {interval["exploratory_bootstrap_95_interval"]}。来源数量小且已用于开发，不用于宣称独立测试显著性。',
              "", "## 适用范围", ""] + ["- " + item for item in protocol["limitations"]]
    if (OUT / "interpretation.md").exists():
        lines += ["", (OUT / "interpretation.md").read_text(encoding="utf-8")]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render(protocol, records, summary)
    audit_result.update(report_source_path=str(Path(__file__).resolve()), report_source_sha256=experiment.sha(__file__),
                        local_viewer_links_verified=True,
                        artifact_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()))
    experiment.write(OUT / "audit.json", audit_result)
    print({"all": summary["groups"]["all"], "dark": summary["groups"]["dark"],
           "controls": summary["source_controls"], "audit": audit_result}, flush=True)


if __name__ == "__main__":
    main()
