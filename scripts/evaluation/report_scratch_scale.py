"""Audit and display the frozen scratch scale ablation; no inference here."""
from __future__ import annotations
import html
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import scratch_scale_ablation as experiment

OUT = experiment.OUT
MODES = experiment.MODES
LABELS = {"global256": "A · 整图缩小", "hybrid512": "B · 512 分块再缩小", "hybrid256": "C · 256 分块保留尺度"}


def aggregate(records, mode, threshold="0.4"):
    values = [r["outputs"][mode]["thresholds"][threshold] for r in records]
    tp, fp, fn = (sum(v[key] for v in values) for key in ("tp", "fp", "fn"))
    return dict(images=len(values), tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1),
                recall=tp/max(tp+fn, 1), f1=2*tp/max(2*tp+fp+fn, 1),
                mean_image_f1=float(np.mean([v["f1"] for v in values])),
                mean_recall_within_2px=float(np.mean([v["recall_within_2px"] for v in values])),
                mean_precision_within_2px=float(np.mean([v["precision_within_2px"] for v in values])))


def paired_interval(records, first, second):
    sources = sorted({r["source_id"] for r in records})
    differences = np.array([aggregate([r for r in records if r["source_id"] == s], second)["f1"]
                            - aggregate([r for r in records if r["source_id"] == s], first)["f1"] for s in sources])
    rng = np.random.default_rng(experiment.SEED)
    draws = differences[rng.integers(0, len(sources), (10000, len(sources)))].mean(axis=1)
    return dict(independent_source_count=len(sources), mean_f1_difference=float(differences.mean()),
                exploratory_bootstrap_95_interval=np.percentile(draws, [2.5, 97.5]).tolist(),
                per_source_differences=dict(zip(sources, differences.tolist())))


def audit(protocol, records):
    assert experiment.sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(encoding="ascii")
    assert experiment.read(OUT / "status.json")["status"] == "complete"
    assert len(records) == len(protocol["inputs"]) == 47
    assert len({r["sample_id"] for r in records}) == 47
    assert {r["sample_id"] for r in records} == {r["sample_id"] for r in protocol["inputs"]}
    for path, digest in protocol["file_hashes"].items():
        assert experiment.sha(path) == digest, path
    items = {r["sample_id"]: r for r in protocol["inputs"]}
    for record in records:
        item = items[record["sample_id"]]
        assert experiment.sha(item["source_path"]) == item["source_sha256"]
        assert experiment.sha(OUT / item["input_path"]) == item["input_sha256"]
        for mode in MODES:
            result = record["outputs"][mode]
            assert experiment.sha(OUT / result["mask_path"]) == result["mask_sha256"]
            mask = np.asarray(Image.open(OUT / result["mask_path"]))
            assert list(mask.shape[::-1]) == item["working_size"]
            assert set(np.unique(mask)).issubset({0, 255})
            actual = float(np.mean(mask > 0))
            assert abs(actual-result["thresholds"]["0.4"]["coverage"]) < 1e-12
            if item["kind"] == "synthetic":
                for key in ("truth", "ignore", "alpha"):
                    assert experiment.sha(OUT / item[key+"_path"]) == item[key+"_sha256"]
                measured = experiment.metrics(mask, np.asarray(Image.open(OUT / item["truth_path"])),
                                              np.asarray(Image.open(OUT / item["ignore_path"])))
                assert all(measured[k] == result["thresholds"]["0.4"][k] for k in measured)
    return dict(inputs=47, masks=141, primary_pixel_metrics_recomputed=True,
                source_input_mask_dependency_hashes_match=True,
                production_detector_unchanged=True, manual_annotations_used=False)


def render(protocol, records, summary):
    (OUT / "overlays").mkdir(exist_ok=True)
    (OUT / "comparisons").mkdir(exist_ok=True)
    items = {r["sample_id"]: r for r in protocol["inputs"]}
    cards = []
    order = {"real": 0, "synthetic": 1, "source_control": 2}
    for record in sorted(records, key=lambda r: (order[r["kind"]], r["sample_id"])):
        item = items[record["sample_id"]]
        original = Image.open(OUT / item["input_path"]).convert("RGB")
        images = [original]
        figures = [f'<figure><figcaption>待检测输入</figcaption><a href="{item["input_path"]}" target="_blank"><img src="{item["input_path"]}" loading="lazy"></a></figure>']
        for mode in MODES:
            result = record["outputs"][mode]
            mask = np.asarray(Image.open(OUT / result["mask_path"]))
            overlay = np.zeros((*mask.shape, 4), np.uint8)
            overlay[..., 0] = 255
            overlay[..., 3] = mask
            overlay_path = f"overlays/{item['sample_id']}_{mode}.png"
            Image.fromarray(overlay).save(OUT / overlay_path)
            values = np.asarray(original).copy()
            values[mask > 0] = (values[mask > 0]*.45+np.array([255, 0, 0])*.55).astype(np.uint8)
            images.append(Image.fromarray(values))
            score = result["thresholds"]["0.4"]
            caption = f"候选 {score['coverage']:.2%} · {result['seconds']:.2f} 秒"
            if item["kind"] == "synthetic":
                caption += f"<br>精确率 {score['precision']:.1%} · 召回率 {score['recall']:.1%}"
            figures.append(f'''<figure><figcaption>{LABELS[mode]}</figcaption><a class="stack" href="{result['mask_path']}" target="_blank">
            <img src="{item['input_path']}" loading="lazy"><img class="overlay" src="{overlay_path}" loading="lazy"></a>
            <p>{caption}<br><a href="{result['mask_path']}" download>下载工作尺寸掩码</a></p></figure>''')
        label = item["sample_id"]
        if item["kind"] == "synthetic":
            width = "细划痕 2 px" if item["width_class"] == "thin" else "粗划痕 6 px"
            polarity = "亮" if item["polarity"] == "bright" else "暗"
            label += f" · {width} · {polarity}"
        truth_link = f'<a href="{item["truth_path"]}" target="_blank">查看程序生成的划痕真值</a>' if "truth_path" in item else "没有真实像素标签，候选覆盖率不能当作准确率。"
        cards.append(f'''<article data-kind="{item['kind']}"><h2>{html.escape(label)}</h2><p>{truth_link}</p>
        <div class="grid">{''.join(figures)}</div></article>''')
        # Whole-frame comparison, no image-specific cropping or manual labels.
        if item["kind"] == "real" or item["sample_id"].startswith("s00"):
            size = ImageOps.contain(original, (500, 650)).size
            board = Image.new("RGB", (size[0]*4, size[1]+28), "#19212b")
            draw = ImageDraw.Draw(board)
            for index, (image, title) in enumerate(zip(images, ("Input", "A: whole", "B: 512->256 tiles", "C: 256->256 tiles"))):
                board.paste(image.resize(size), (index*size[0], 28))
                draw.text((index*size[0]+5, 7), title, fill="white")
            board.save(OUT / "comparisons" / f"{item['sample_id']}.jpg", quality=95)
    rows = []
    for mode in MODES:
        result = summary["groups"]["all"][mode]
        thin = summary["groups"]["thin"][mode]
        control = summary["source_controls"][mode]
        rows.append(f"<tr><td>{LABELS[mode]}</td><td>{result['precision']:.1%}</td><td>{result['recall']:.1%}</td><td>{result['f1']:.3f}</td><td>{thin['recall']:.1%}</td><td>{control['mean_coverage']:.2%}</td></tr>")
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>划痕检测：分块与尺度对照</title><style>
    body{margin:0;padding:24px;background:#111820;color:#e7edf4;font:16px/1.65 system-ui}main{max-width:2000px;margin:auto}
    h1{font-size:28px}h2{font-size:18px}.note,p{color:#b5c2cf}a{color:#92cdff}header{position:sticky;top:0;background:#111820f2;padding:12px 0;z-index:3}
    button{font:inherit;color:#e7edf4;background:#273646;border:1px solid #52677b;border-radius:7px;padding:7px 12px;cursor:pointer}
    button.active{background:#225d76}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}figure{margin:0;min-width:0}
    figcaption{padding:5px 0}img{width:100%;display:block}.stack{position:relative;display:block}.overlay{position:absolute;inset:0;opacity:.6}
    article{border-top:1px solid #405061;padding:16px 0}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #405061;padding:9px;text-align:left}
    [hidden]{display:none!important}@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}body{padding:12px}.tablewrap{overflow:auto}}</style><main>
    <h1>自动划痕检测 · 分块与尺度对照</h1>
    <p>同一个本地分割模型、同一个阈值 0.4，所有检测图最长边不超过 1024。A 为整图缩小；B 为当前分块方式；C 使用更小的块，避免块内再次缩小。
    全部掩码由程序生成，没有人工框选或逐图修正。这次只比较检测，没有运行照片修复或训练。</p>
    <div class="tablewrap"><table><thead><tr><th>方式</th><th>合成精确率</th><th>合成召回率</th><th>合成 F1</th><th>细划痕召回率</th><th>未注入原图候选面积</th></tr></thead><tbody>''' + "".join(rows) + '''</tbody></table></div>
    <p class="note">合成指标来自 8 张原图 × 4 种已知划痕，共 32 张；原图可能已有旧损伤，未注入原图的候选面积不等于严格误检率。
    这些是重复使用验证来源的探索性对照，不是全新盲测。B/C 与整图取并集式最大响应，会增加候选，也可能增加误检。</p>
    <p><a href="report.md">完整报告</a> · <a href="summary.json">指标与分组记录</a> · <a href="protocol.json">冻结方案</a></p>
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
    protocol = experiment.read(OUT / "protocol.json")
    records = experiment.read(OUT / "records.json")
    audit_result = audit(protocol, records)
    synthetic = [r for r in records if r["kind"] == "synthetic"]
    controls = [r for r in records if r["kind"] == "source_control"]
    groups = {"all": synthetic}
    groups.update({name: [r for r in synthetic if r["width_class"] == name] for name in ("thin", "thick")})
    groups.update({name: [r for r in synthetic if r["polarity"] == name] for name in ("bright", "dark")})
    for width in ("thin", "thick"):
        for polarity in ("bright", "dark"):
            groups[width+"_"+polarity] = [r for r in synthetic if r["width_class"] == width and r["polarity"] == polarity]
    summary = dict(groups={name: {mode: aggregate(part, mode) for mode in MODES} for name, part in groups.items()},
                   source_controls={mode: dict(mean_coverage=float(np.mean([r["outputs"][mode]["thresholds"]["0.4"]["coverage"] for r in controls]))) for mode in MODES},
                   mean_compute_seconds={mode: float(np.mean([r["outputs"][mode]["seconds"] for r in records])) for mode in MODES},
                   secondary_thresholds={str(t): {mode: aggregate(synthetic, mode, str(t)) for mode in MODES} for t in (.2, .6)},
                   paired_source_intervals={"B_minus_A": paired_interval(synthetic, "global256", "hybrid512"),
                                            "C_minus_B": paired_interval(synthetic, "hybrid512", "hybrid256")},
                   audit=audit_result, limitations=protocol["limitations"])
    experiment.write(OUT / "summary.json", summary)
    lines = ["# 划痕检测分块与尺度实验", "", "固定同一个本地 UNet、阈值 0.4、CPU 4 线程；没有训练或手工掩码。原图等比缩放到最长边不超过 1024，所有方法使用相同输入。", "",
             "| 方法 | 精确率 | 召回率 | F1 | 细划痕召回率 | 未注入原图候选面积 | 平均计算秒数 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        a = summary["groups"]["all"][mode]
        lines.append(f"| {LABELS[mode]} | {a['precision']:.2%} | {a['recall']:.2%} | {a['f1']:.4f} | {summary['groups']['thin'][mode]['recall']:.2%} | {summary['source_controls'][mode]['mean_coverage']:.2%} | {summary['mean_compute_seconds'][mode]:.2f} |")
    lines += ["", "精确率、召回率与 F1 按已知可见注入像素汇总。完整分组含细/粗、亮/暗及交叉组；2 像素容差指标和单图平均 F1 也保存在 summary.json。0.2、0.6 为预先指定的辅助阈值，不替换主阈值。", "",
              "8 张原图 × 4 种划痕 = 32 个正样本，另有 8 张未添加划痕的原图和 7 张真实破损图。原图可能已有旧损伤，候选面积不能当作真实误检率。真实图无像素真值，不能计算真实准确率。", "",
              "同源四种退化共同统计，按 8 个原图来源重采样给出探索性区间，不能当作大样本泛化证据。所有来源按固定哈希次序选取，原划分不变；这些验证来源此前已用于开发，不能称为全新独立盲测。", "",
              "B/C 将分块响应与整图取最大值，因此固定阈值下候选只会增加，必须同时检查召回与误检。B 与当前生产检测器在同一工作图上逐像素验证一致；本实验没有改变生产检测器的默认设置。", "",
              "耗时为整图计算时间加对应分块计算时间；整图响应在三组之间共享，不含首次权重加载、输入解码、落盘与报告渲染时间。CPU 性能会受其他进程影响。", "",
              "冻结协议：protocol.json；逐图记录：records.json；输入、真值与忽略区域：inputs/；141 张主阈值掩码：masks/。所有图像、掩码及算法依赖哈希已验证，主阈值像素指标由保存的掩码重新计算一致。"]
    interpretation = OUT / "interpretation.md"
    if interpretation.exists():
        lines += ["", "---", "", interpretation.read_text(encoding="utf-8")]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    render(protocol, records, summary)
    audit_result["viewer_references_exist"] = True
    audit_result["artifact_bytes"] = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    experiment.write(OUT / "audit.json", audit_result)
    print(json.dumps({"groups": summary["groups"], "source_controls": summary["source_controls"],
                      "mean_compute_seconds": summary["mean_compute_seconds"], "audit": audit_result}, indent=2), flush=True)


if __name__ == "__main__":
    main()
