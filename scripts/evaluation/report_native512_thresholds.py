"""Inspectable threshold-refinement report with explicit precision/recall tradeoffs."""
from __future__ import annotations

import html
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.evaluation import refine_native512_thresholds as exp
from scripts.evaluation import report_scratch_detector_development as visual

OUT = exp.OUT
visual.OUT = OUT
METHODS = ("input", "baseline", "current", "selected")
NAMES = {"input": "原图不修复", "baseline": "微调前原生512 / 0.6",
         "current": "负样本微调 / 0.8", "selected": "负样本微调 / 新阈值"}


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def link(path, label):
    return f'<a href="{visual.url(path)}">{html.escape(label)}</a>'


def table(headers, rows):
    return ('<div class="scroll"><table><thead><tr>' + "".join("<th>" + h + "</th>" for h in headers) +
            "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + str(x) + "</td>" for x in row) + "</tr>" for row in rows) +
            "</tbody></table></div>")


def control_sheet(rows, records, predictions, threshold):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    lookup = {(r["id"], r["method"]): r for r in records}
    controls = [r for r in records if r["control"] and r["method"] == "selected"]
    worst = sorted(controls, key=lambda r: r["full_mse"] - lookup[(r["id"], "current")]["full_mse"], reverse=True)[:3]
    by_source = {r["source_id"]: r for r in rows}
    image = Image.new("RGB", (1320, 1050), "#f2f6fa")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 22)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    draw.text((18, 12), "参考图误改增量最大的三个来源", font=title, fill="#173246")
    draw.text((18, 48), "黄色为自动掩码响应；参考图可能自带旧瑕疵，此处按保留参考内容口径评分。", font=font, fill="#526779")
    for i, record in enumerate(worst):
        row = by_source[record["source_id"]]
        rgb = exp.old.native(ROOT / row["clean_path"], rgb=True)
        panels = [("参考原图", Image.fromarray(rgb))]
        for method, label in (("current", "0.80"), ("selected", f"{threshold:.2f}")):
            mask = exp.old.native(ROOT / predictions[(record["id"], method)]["mask_path"]) > 0
            overlay = rgb.copy()
            overlay[mask] = np.rint(.35 * rgb[mask] + .65 * np.array([245, 174, 11])).astype(np.uint8)
            panels.append((label + " 响应", Image.fromarray(overlay)))
        for method, label in (("current", "0.80"), ("selected", f"{threshold:.2f}")):
            panels.append((label + " + Telea", Image.fromarray(exp.old.native(ROOT / predictions[(record["id"], method)]["telea_path"], rgb=True))))
        y = 88 + i * 315
        old_mse = lookup[(record["id"], "current")]["full_mse"]
        draw.text((18, y), f'{record["source_id"]} · 误改MSE {old_mse:.3f} → {record["full_mse"]:.3f}', font=font, fill="#173246")
        for j, (label, panel) in enumerate(panels):
            x = 18 + j * 260
            draw.text((x, y + 25), label, font=font, fill="#173246")
            image.paste(panel.resize((240, 240), Image.Resampling.LANCZOS), (x, y + 50))
    dest = OUT / "reference_controls.png"
    image.save(dest)
    return dest, [r["source_id"] for r in worst]


def main():
    import numpy as np
    from PIL import Image

    p = exp.check()
    selection = exp.selected()
    dev_audit = exp.read(OUT / "development/verification.json")
    assert dev_audit["status"] == "passed" and dev_audit["selection_sha256"] == exp.sha(OUT / "selection.json")
    confirmed = (OUT / "summary.json").exists()
    phase = "confirmation" if confirmed else "development"
    rows = p["confirmation" if confirmed else "dev"]
    summary = exp.read(OUT / "summary.json") if confirmed else None
    NAMES["selected"] = f'负样本微调 / {selection["threshold"]:.2f}'
    if confirmed:
        audit = exp.read(OUT / "confirmation/verification.json")
        assert audit["status"] == "passed" and audit["summary_sha256"] == exp.sha(OUT / "summary.json")
        records = exp.read(OUT / "confirmation/records.json")
        groups = summary["groups"]
        predictions = {(r["id"], r["method"]): r for r in exp.read(OUT / "confirmation/prediction_records.json")}
        if summary["accepted"]:
            parity = exp.read(OUT / "implementation_parity.json")
            assert parity["status"] == "passed" and parity["configuration_sha256"] == exp.sha(OUT / "selected_detector.json")
    else:
        records, predictions = [], {}
        chosen = {"input": "input", "baseline": "baseline", "current": exp.name(.8),
                  "selected": selection["selected"] or exp.name(.8)}
        historical = exp.read(OUT / "development/records.json")
        for method, key in chosen.items():
            records.extend({**r, "method": method} for r in historical if r["method"] == key)
        groups = exp.old.groups(records)
        for row in rows:
            for method in ("baseline", "current", "selected"):
                r = next(x for x in records if x["id"] == row["id"] and x["method"] == method)
                mask = np.load(ROOT / r["response_path"], allow_pickle=False) >= r["threshold"]
                repaired = exp.old.prior.telea(exp.old.native(ROOT / row["degraded_path"], rgb=True), mask)
                directory = OUT / "development/review" / method / row["id"]
                directory.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype(np.uint8) * 255).save(directory / "mask.png")
                Image.fromarray(repaired).save(directory / "telea.png")
                predictions[(row["id"], method)] = dict(mask_path=exp.relative(directory / "mask.png"),
                                                       telea_path=exp.relative(directory / "telea.png"))
    lookup = {(r["id"], r["method"]): r for r in records}
    converted = {r["id"]: dict(outputs={target + "_" + kind: predictions[(r["id"], method)][kind + "_path"]
                                        for target, method in (("production", "current"), ("selected", "selected"))
                                        for kind in ("mask", "telea")}) for r in rows}
    sheet_lookup = {(r["id"], "production" if r["method"] == "current" else r["method"]): r for r in records}
    overlays = {(r["id"], method): visual.overlay(r, converted[r["id"]], method)
                for r in rows for method in ("production", "selected")}
    by_source = {s: [r for r in rows if r["source_id"] == s] for s in sorted({r["source_id"] for r in rows})}

    def labeled_images(row, pred, masks):
        return [("配对参考", ROOT / row["clean_path"]), ("原图不修复", ROOT / row["degraded_path"]),
                ("当前 0.80 掩码", masks[(row["id"], "production")]),
                (f'新阈值 {selection["threshold"]:.2f} 掩码', masks[(row["id"], "selected")]),
                ("当前 0.80 + Telea", ROOT / pred["outputs"]["production_telea"]),
                (f'新阈值 {selection["threshold"]:.2f} + Telea', ROOT / pred["outputs"]["selected_telea"])]
    # Only labels change in this report process; the historical renderer stays untouched on disk.
    visual.images = labeled_images
    current_sources = {r["source_id"]: r for r in groups["current"]["damaged"]["source_metrics"]}
    source_deltas = sorted([dict(source_id=r["source_id"], full_mse_delta=r["full_mse"] - current_sources[r["source_id"]]["full_mse"])
                            for r in groups["selected"]["damaged"]["source_metrics"]], key=lambda r: r["full_mse_delta"], reverse=True)
    regressions = [r for r in source_deltas if r["full_mse_delta"] > 0]
    sources = [s for s in p["visual_sources"] if s in by_source] or sorted(by_source)[:6]
    sources += [r["source_id"] for r in regressions[:3]]
    sources += [s for s in ("met_288057", "image-324", "image-063") if s in by_source]
    sheets = [dict(source_id=s, path=visual.sheet(s, by_source[s], converted, overlays, sheet_lookup))
              for s in dict.fromkeys(sources)]
    controls = control_sheet(rows, records, predictions, selection["threshold"]) if confirmed else None
    accepted = bool(summary and summary["accepted"])
    title = "原生512检测器：阈值细化"
    body = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{title}</title>",
        '<style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1480px;margin:auto;padding:28px;background:#f1f5f8;color:#173246}'
        'h1{font-size:30px}h2{margin-top:34px}.card,details{background:white;border:1px solid #dbe4eb;border-radius:12px;padding:18px;margin:16px 0}'
        'table{border-collapse:collapse;width:100%;white-space:nowrap}th,td{padding:9px;border-bottom:1px solid #dbe4eb;text-align:right}'
        'th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(3,minmax(180px,1fr));gap:12px}'
        'figure{margin:0}img{width:100%;height:auto}figcaption,small{font-size:13px;color:#526779}a{color:#145e92}summary{cursor:pointer;font-weight:bold}'
        'input{padding:10px;width:280px}button{padding:8px;margin:4px}@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(120px,1fr))}body{padding:12px}}</style>',
        f"<h1>{title}</h1>",
        "<p>2026-10-20 · 同一组已训练权重 · 开发集选择后固定回测 · 独立像素复核通过</p>",
        '<div class="card"><strong>' + (f'固定阈值 {selection["threshold"]:.2f} 通过回测条件' if accepted else "保留当前配置，候选尚未通过全部条件") +
        '</strong><p>补测0.72、0.74、0.76、0.78，另保留0.70与0.80作对照。复用已核验的原生512响应图，仅改变二值阈值。</p>'
        '<p>误检上限沿用微调前原生512 / 0.6基线；相对当前保守的0.8阈值，允许在该上限内增加误检以换取召回。下表明确展示这项取舍。</p></div>',
        "<h2>" + ("54来源固定回测" if confirmed else "12来源开发结果；未启动54来源回测") + "</h2>",
        "<p>每个来源含轻、中、重三种现成损伤，另用每来源一张配对参考图检查误改。修复统一接原生Telea，真实掩码只用于评分和叠图。</p>",
    ]
    metric_rows = []
    for method in METHODS:
        g, m = groups[method], groups[method]["damaged"]["means"]
        metric_rows.append([NAMES[method], pct(m["recall"]), pct(g["damaged"]["pixel_precision"]), pct(m["f1"]),
                            fmt(m["full_mse"]), fmt(m["masked_mse"]), fmt(m["normal_mse"]), fmt(g["controls"]["means"]["full_mse"])])
    body.append(table(["方法", "来源平均召回", "像素合并精确率", "来源平均F1", "整图MSE↓", "损伤区MSE↓", "正常区MSE↓", "参考图误改MSE↓"], metric_rows))
    if summary:
        ci = summary["source_bootstrap95_gain_vs_current_percent"]
        body.append(f'<p>相对0.8阈值，整图误差下降 {summary["full_mse_reduction_vs_current_percent"]:.2f}%，'
                    f'{summary["incremental"]["source_wins_vs_current"]}/54 来源改善。来源自助法95%区间 {ci[0]:.2f}%–{ci[1]:.2f}%；以所选配置为条件，不包含选择不确定性。</p>')
        body.append("<h2>按损伤程度比较0.80与新阈值</h2>")
        level_rows = []
        for level in ("light", "medium", "heavy"):
            old, new = (summary["by_level"][level][m]["damaged"] for m in ("current", "selected"))
            level_rows.append([visual.LN[level], pct(old["means"]["recall"]) + " → " + pct(new["means"]["recall"]),
                               pct(old["pixel_precision"]) + " → " + pct(new["pixel_precision"]),
                               fmt(old["means"]["full_mse"]) + " → " + fmt(new["means"]["full_mse"]),
                               fmt(old["means"]["normal_mse"]) + " → " + fmt(new["means"]["normal_mse"])])
        body.append(table(["程度", "召回", "精确率", "整图MSE", "正常区MSE"], level_rows))
    body += ["<h2>开发集选择与误检预算</h2>",
             "<p>只在12来源开发集上挑选。候选需通过原有八项条件，并比0.8提高召回、降低整图与损伤区误差，至少8/12来源整图改善。合格候选优先选召回最高者。54来源回测的来源胜出门槛为36/54，不再调整阈值。</p>"]
    budget_rows = []
    for key, label in (("normal_mse", "正常区MSE"), ("control_mse", "参考图误改MSE")):
        get = lambda g: g["controls"]["means"]["full_mse"] if key == "control_mse" else g["damaged"]["means"]["normal_mse"]
        chosen_dev = selection["candidates"][selection["selected"] or exp.name(.8)]
        budget_rows.append([label, fmt(get(selection["baseline"])), fmt(get(selection["current"])), fmt(get(chosen_dev))])
    body.append(table(["开发误检指标", "此前固定上限", "当前0.80", f'候选{selection["threshold"]:.2f}'], budget_rows))
    dev_rows = []
    for key, c in selection["candidates"].items():
        failures = [k for k, v in c["guardrails"]["clauses"].items() if not v]
        status = "选中" if key == selection["selected"] else "通过" if c["eligible"] else "原有对照" if c["threshold"] == .8 else "未通过"
        if failures:
            status += "：参考图误改超限" if failures == ["clean_control_mse_no_worse"] else "：" + ", ".join(failures)
        dev_rows.append([f'{c["threshold"]:.2f}', pct(c["damaged"]["means"]["recall"]), pct(c["damaged"]["pixel_precision"]),
                         fmt(c["damaged"]["means"]["full_mse"]), fmt(c["damaged"]["means"]["normal_mse"]),
                         fmt(c["controls"]["means"]["full_mse"]), status])
    body.append(table(["阈值", "召回", "精确率", "整图MSE", "正常区MSE", "参考图误改MSE", "选择"], dev_rows))
    if controls:
        body += ["<h2>参考图误改检查</h2>", "<p>以下展示相对0.8误改增量最大的三个来源；不只展示平均收益。</p>",
                 f'<figure><a href="{visual.url(controls[0])}"><img loading="lazy" src="{visual.url(controls[0])}" alt="三个参考图误改案例"></a></figure>']
    body += ["<h2>对照图</h2>",
             "<p>绿色为检出新增损伤，红色为漏检，黄色为真实掩码外响应。固定六来源、最差三个退步来源及此前结构误检案例列为缩略对照；下方保留全部来源。</p>",
             '<div class="grid">' + "".join(f'<figure><a href="{visual.url(s["path"])}"><img loading="lazy" src="{visual.url(s["path"])}" alt="{html.escape(s["source_id"])}"></a><figcaption>{html.escape(s["source_id"])}</figcaption></figure>' for s in sheets) + "</div>",
             '<p><input id="search" placeholder="搜索来源" oninput="filterRows()"> <button onclick="document.querySelectorAll(\'.source\').forEach(x=>x.open=true)">全部展开</button><button onclick="document.querySelectorAll(\'.source\').forEach(x=>x.open=false)">全部折叠</button></p>']
    for source, source_rows in by_source.items():
        delta = next(r["full_mse_delta"] for r in source_deltas if r["source_id"] == source)
        body.append(f'<details class="source" data-name="{html.escape(source, quote=True)}"><summary>{html.escape(source)} · 整图MSE变化 {delta:+.3f}</summary>')
        for row in source_rows:
            body.append("<h3>" + html.escape(row["id"]) + '</h3><div class="grid">')
            for label, path in labeled_images(row, converted[row["id"]], overlays):
                body.append(f'<figure><a href="{visual.url(path)}"><img loading="lazy" src="{visual.url(path)}" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>')
            body.append("</div>" + table(["方法", "召回", "精确率", "整图MSE", "正常区MSE"],
                                        [[NAMES[m], pct(lookup[(row["id"], m)]["recall"]), pct(lookup[(row["id"], m)]["precision"]),
                                          fmt(lookup[(row["id"], m)]["full_mse"]), fmt(lookup[(row["id"], m)]["normal_mse"])] for m in METHODS]))
        body.append("</details>")
    body += ["<h2>来源平均退步</h2>", table(["来源", "相对0.8的整图MSE增量"], [[html.escape(r["source_id"]), fmt(r["full_mse_delta"])] for r in regressions])]
    if summary:
        body += ["<h2>全部逐图退步比较</h2>", "<p>同一张图可能相对多个对照退步。整图或损伤区误差变差的比较全部保留。</p>",
                 table(["配对", "对照", "整图MSE增量", "损伤区MSE增量"],
                       [[html.escape(r["id"]), NAMES[r["comparator"]], fmt(r["full_mse_delta"]), fmt(r["masked_mse_delta"])] for r in summary["failures"]])]
    body += ["<h2>证据与适用范围</h2>", "<p>" + " · ".join(link(OUT / file, label) for file, label in (
        ("protocol.json", "冻结规则"), ("selection.json", "开发选择"), ("development/verification.json", "开发独立复核"),
        (phase + "/records.json", "全部评分"), (phase + "/verification.json", "评分独立复核"))) + "</p>",
        "<p>这些合成验证来源在历史实验中已经观察过，本轮是固定规则的回测。精确率与召回统计口径不同，不能将其解释为总体准确率。参考图可能包含旧瑕疵，其控制指标衡量保留现有内容。</p>",
        "<p>仍只有一个训练种子；尚无真实照片准确率证明。阈值调整没有改变模型识别能力，也没有新增训练、损伤或外部数据。生产默认未替换。</p>"]
    if accepted:
        body.append("<p>" + link(OUT / "selected_detector.json", f'{selection["threshold"]:.2f}研究配置') + " · " +
                    link(OUT / "implementation_parity.json", "调用入口逐像素一致性") + "</p>")
    body += ["<p>全部文件链接已检查。浏览器渲染未经自动化视觉核查；对照图目视核查结果另存visual_review.json。</p>",
             '<script>function filterRows(){let q=document.getElementById("search").value.toLowerCase();document.querySelectorAll(".source").forEach(x=>x.hidden=!x.dataset.name.toLowerCase().includes(q))}</script></html>']
    (OUT / "index.html").write_text("\n".join(body), encoding="utf-8")

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []

        def handle_starttag(self, tag, attrs):
            a = dict(attrs)
            self.links.extend(a[k] for k in ("href", "src") if k in a)

    parser = Links()
    parser.feed((OUT / "index.html").read_text(encoding="utf-8"))
    for url in parser.links:
        assert (OUT / unquote(url)).is_file(), url
    exp.write(OUT / "report_manifest.json", dict(
        status="passed", links_checked=len(parser.links), source_galleries=len(by_source),
        index_sha256=exp.sha(OUT / "index.html"), summary_sha256=exp.sha(OUT / "summary.json") if confirmed else None,
        sheets=[dict(source_id=s["source_id"], path=exp.relative(s["path"]), sha256=exp.sha(s["path"])) for s in sheets],
        control_sheet=dict(path=exp.relative(controls[0]), sources=controls[1], sha256=exp.sha(controls[0])) if controls else None,
        browser_render_checked=False, contact_sheet_visual_review="pending"))
    print(json.dumps(dict(status="passed", report=str(OUT / "index.html"), sources=len(by_source),
                          sheets=len(sheets), links_checked=len(parser.links))), flush=True)


if __name__ == "__main__":
    main()
