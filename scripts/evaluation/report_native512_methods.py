"""Generate an inspectable report after the independent audit passes."""
from __future__ import annotations
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.training import compare_native512_methods as exp
OUT = exp.OUT
LABELS = {"input": "原图不修复", "baseline": "当前 U-Net / 0.74",
          "unet_full": "U-Net：编码器参与微调", "hrnet_rgb": "轻量 HRNet：RGB"}
SHORT = {"baseline": "当前0.74", "unet_full": "U-Net全层", "hrnet_rgb": "HRNet RGB"}
GATE_LABELS = {
    "recall_gain_at_least25pct": "召回相对提高至少25%",
    "pixel_precision_no_worse": "精确率不下降", "normal_mse_no_worse": "正常区域误差不增加",
    "clean_control_mse_no_worse": "参考图误改不增加", "full_mse_below_baseline": "整图误差低于当前",
    "full_mse_below_input": "整图误差低于原图", "masked_mse_below_baseline": "损伤区误差下降",
    "source_wins": "至少三分之二来源改善", "full_mse_reduction_at_least5pct": "整图误差下降至少5%"}


def url(path):
    return quote(Path(os.path.relpath(path, OUT)).as_posix(), safe="/")


def link(path, title):
    return f'<a href="{url(path)}">{html.escape(title)}</a>'


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in headers) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows) + "</tbody></table></div>"


def figures(selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fields = [("recall", "召回率"), ("precision", "精确率"), ("normal_mse", "正常区域误差"), ("control_mse", "参考图误改")]
    baseline = exp.brief(selection["baseline"])
    for ax, (metric, title) in zip(axes.flat, fields):
        for arm, color in (("unet_full", "#006d77"), ("hrnet_rgb", "#c75b39")):
            items = sorted([x for x in selection["candidates"].values() if x["arm"] == arm], key=lambda x: x["threshold"])
            ax.plot([x["threshold"] for x in items], [exp.brief(x)[metric] for x in items], ".-", color=color, label=SHORT[arm])
            for x in items:
                if x["eligible"]:
                    ax.scatter(x["threshold"], exp.brief(x)[metric], s=90, facecolors="none", edgecolors=color, linewidths=2)
        ax.axhline(baseline[metric], color="#546674", linestyle="--", label="当前0.74")
        ax.set(xlabel="各模型分数阈值（未经概率校准）", ylabel=title)
        if metric in ("normal_mse", "control_mse"):
            ax.set_yscale("symlog", linthresh=.01)
            ax.set_ylabel(title + "（0.01以上对数刻度）")
            ax.set_ylim(bottom=0)
        ax.grid(alpha=.18)
    axes[0, 0].legend()
    fig.suptitle("12个开发来源：完整阈值曲线；空心圆表示通过全部规则")
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"development_curves.{ext}", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), layout="constrained")
    for arm, ax in zip(exp.ARMS, axes):
        logs = exp.read(OUT / arm / "training_log.json")
        for key, label in (("positive_loss", "损伤样本损失"), ("negative_loss", "参考负样本损失")):
            chunks = [logs[i:i+50] for i in range(0, len(logs), 50)]
            ax.plot([x[-1]["step"] for x in chunks], [sum(r[key] for r in x)/len(x) for x in chunks], label=label)
        ax.set(title=SHORT[arm], xlabel="训练步数（每50步平均）", ylabel="损失")
        ax.legend()
        ax.grid(alpha=.18)
    fig.savefig(OUT / "training_losses.png", dpi=160)
    plt.close(fig)


def main():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p = exp.check()
    selection, summary = exp.read(OUT / "selection.json"), exp.read(OUT / "summary.json")
    phase = summary["phase"]
    audit = exp.read(OUT / phase / "verification.json")
    exp.require(audit["status"] == "passed" and audit["summary_sha256"] == exp.sha(OUT / "summary.json"), "Independent final audit required")
    if summary["accepted"]:
        parity = exp.read(OUT / "implementation_parity.json")
        exp.require(parity["status"] == "passed" and parity["configuration_sha256"] == exp.sha(OUT / "selected_detector.json"), "Reusable entry parity required")
    figures(selection)
    raw = exp.read(OUT / phase / "records.json")
    if phase == "development":
        mapping = {x["candidate"]: a for a, x in selection["arms"].items()} | {"input": "input", "baseline": "baseline"}
        records = [dict(r, method=mapping[r["method"]]) for r in raw if r["method"] in mapping]
    else:
        records = raw
    lookup = {(r["id"], r["method"]): r for r in records}
    rows = p["dev" if phase == "development" else "confirmation"]
    controls = list({r["source_id"]: r for r in rows}.values())
    all_inputs = [(r, False) for r in rows] + [(r, True) for r in controls]
    images, assets = {}, {}
    for row, control in all_inputs:
        sid = row["source_id"] + "_control" if control else row["id"]
        source_path = ROOT / row["clean_path" if control else "degraded_path"]
        damaged = exp.old.native(source_path, rgb=True)
        panels = [("输入参考图" if control else "损伤原图", source_path), ("配对参考", ROOT / row["clean_path"])]
        if not control:
            panels.append(("损伤支持标注", ROOT / row["mask_path"]))
        overlays, repairs = [], []
        for arm in ("baseline",) + exp.ARMS:
            r = lookup[(sid, arm)]
            mask = np.load(ROOT / r["response_path"], allow_pickle=False) >= r["threshold"]
            repaired = exp.old.prior.telea(damaged, mask)
            directory = OUT / "review" / arm / sid
            directory.mkdir(parents=True, exist_ok=True)
            overlay = damaged.copy()
            overlay[mask] = np.rint(.35 * damaged[mask] + .65 * np.array([245, 174, 11])).astype(np.uint8)
            overlay_path, repair_path = directory / "overlay.png", directory / "telea.png"
            Image.fromarray(overlay).save(overlay_path)
            Image.fromarray(repaired).save(repair_path)
            for path in (overlay_path, repair_path):
                assets[exp.rel(path)] = exp.sha(path)
            overlays.append((SHORT[arm] + " 检出", overlay_path))
            repairs.append((SHORT[arm] + " + Telea", repair_path))
        images[sid] = panels + overlays + repairs
    # Explicitly include favorable and unfavorable cases for each new arm.
    review_ids = []
    for arm in exp.ARMS:
        ranked = sorted(rows, key=lambda r: lookup[(r["id"], arm)]["full_mse"] - lookup[(r["id"], "baseline")]["full_mse"])
        review_ids.extend(r["id"] for r in ranked[:2] + ranked[-2:])
    control_ids = []
    for arm in exp.ARMS:
        ranked = sorted(controls, key=lambda r: lookup[(r["source_id"] + "_control", arm)]["full_mse"] -
                        lookup[(r["source_id"] + "_control", "baseline")]["full_mse"], reverse=True)
        control_ids.extend(r["source_id"] + "_control" for r in ranked[:2])
    review_ids = list(dict.fromkeys(review_ids + control_ids))
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    sheets = []
    for i, sid in enumerate(review_ids, 1):
        panels = images[sid]
        sheet = Image.new("RGB", (840, 60 + 296 * ((len(panels) + 2)//3)), "#f2f6fa")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), sid, font=font, fill="#173246")
        draw.text((12, 30), "黄色为自动检出区域。点击网页中的图片可查看原生512分辨率。", font=font, fill="#536778")
        for j, (label, path) in enumerate(panels):
            x, y = 12 + (j % 3) * 276, 60 + (j // 3) * 296
            draw.text((x, y), label, font=font, fill="#173246")
            with Image.open(path) as im:
                sheet.paste(im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS), (x, y + 24))
        path = OUT / f"case_{i:02d}.png"
        sheet.save(path)
        assets[exp.rel(path)] = exp.sha(path)
        sheets.append(dict(id=sid, path=exp.rel(path), sha256=exp.sha(path)))
    source_count = len(controls)
    title = "本轮候选通过固定规则" if summary["accepted"] else "本轮尚未找到可替换当前版本的方案"
    primary = summary["selected_arm"]
    primary_failed = [] if primary is None else [k for k, ok in summary["arms"][primary]["clauses"].items() if not ok]
    if primary_failed == ["recall_gain_at_least25pct"]:
        title = "全层微调已有收益；召回略低于预设门槛"
    decision = ("主候选在12个开发来源上选定，再按固定阈值检查54个历史确认来源。"
                if phase == "confirmation" else "两种新方案均未通过开发阶段规则，因此本轮停在12个来源，未启动54来源确认。")
    if selection["selected_arm"]:
        chosen_arm = selection["selected_arm"]
        decision += f'开发阶段预选主候选：{LABELS[chosen_arm]} / {selection["arms"][chosen_arm]["threshold"]:.2f}。'
    if primary_failed == ["recall_gain_at_least25pct"]:
        b = summary["groups"]["baseline"]["damaged"]["means"]["recall"]
        c = summary["groups"][primary]["damaged"]["means"]["recall"]
        decision += (f"召回相对增幅{100*(c/b-1):.2f}%，要求至少25%；距目标召回差{100*(1.25*b-c):.3f}个百分点。"
                     "其余规则均通过。严格判定仍为未通过，不事后放宽门槛，也不把阈值再调到确认集上。")
    bits = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>原生512检测方法对照</title><style>
:root{color-scheme:light}body{margin:0;background:#f2f6fa;color:#173246;font:16px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1440px;margin:auto;padding:42px 24px}h1{font-size:36px;line-height:1.3}h2{margin-top:0;font-size:24px}
section{background:white;border:1px solid #d9e3eb;border-radius:15px;padding:24px;margin:24px 0}
.eyebrow{font-size:13px;letter-spacing:2px;color:#006d77}a{color:#006d77}p{max-width:1100px}.muted,small{color:#5f7382}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}td,th{text-align:left;padding:10px;border-bottom:1px solid #e0e7ec}
th{background:#edf4f7}.scroll{overflow:auto}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
figure{margin:0}figure img{width:100%;display:block;border-radius:6px}figcaption{font-size:13px;margin:5px 0 14px}
.wide{width:100%;height:auto}summary{cursor:pointer;font-weight:600;padding:12px 0}details{border-bottom:1px solid #d9e3eb}
.note{border-left:4px solid #b36930;padding:8px 16px;background:#fff9ef}input{padding:10px;font-size:16px;border:1px solid #adbdc8;border-radius:6px;width:min(90%,480px)}
@media(max-width:700px){main{padding:22px 12px}section{padding:16px}h1{font-size:28px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style><main>""",
            f'<div class="eyebrow">PHOTOREVIVAL · METHOD PILOT · 2026-10-20</div><h1>{title}</h1>',
            f"<p>{decision}当前对比范围：{source_count}个来源、{len(rows)}张损伤图及{source_count}张参考对照。所有修复均使用同一Telea方法。</p>",
            '<p class="note">这些验证来源此前已经看过，并非新的盲测。当前标签包括斑点、磨损和划痕；参考图用于保留现有内容，不等于人工确认的无瑕疵原片。</p>']
    metric_rows = []
    for method in ("input", "baseline") + exp.ARMS:
        b = exp.brief(summary["groups"][method])
        label = LABELS[method] + ("（诊断档）" if method in exp.ARMS and selection["arms"][method]["diagnostic_only"] else "")
        metric_rows.append([label, "—" if method == "input" else ".74" if method == "baseline" else f'{summary["thresholds"][method]:.2f}',
                            pct(b["recall"]), pct(b["precision"]), fmt(b["full_mse"]), fmt(b["masked_mse"]), fmt(b["normal_mse"]), fmt(b["control_mse"])])
    bits += ["<section><h2>实际效果</h2>", table(["方案", "阈值", "召回↑", "精确率↑", "整图误差↓", "损伤区误差↓", "正常区误差↓", "参考图误改↓"], metric_rows),
             "<p class='muted'>召回及误差按来源平均；精确率按像素汇总。MSE越小越好。不同模型的阈值未经概率校准，不能直接比较阈值数值。</p>"]
    for arm in exp.ARMS:
        g = summary["arms"][arm]
        failed = "；".join(GATE_LABELS[k] for k, ok in g["clauses"].items() if not ok) or "全部通过"
        bits.append(f'<p><b>{LABELS[arm]}</b>：{g["source_wins_vs_baseline"]}/{source_count}个来源整图改善。未通过项：{failed}。</p>')
        if selection["arms"][arm]["diagnostic_only"]:
            bits.append("<p class='muted'>该方案未通过开发筛选，本行仅供诊断；不能根据54来源的结果再把它改选为主候选。</p>")
    fp_rows = []
    for arm in ("baseline",) + exp.ARMS:
        g = summary["groups"][arm]
        counts = g["damaged"]["counts"]
        fp_rows.append([SHORT[arm], f'{10000*counts["fp"]/(counts["fp"]+counts["tn"]):.1f}',
                        pct(g["damaged"]["means"]["normal_changed_fraction"]),
                        pct(g["controls"]["means"]["mask_coverage"]), fmt(g["controls"]["means"]["full_mse"])])
    bits += ["</section><section><h2>误检数量与误改损害</h2>",
             table(["方案", "每万正常像素误检数", "正常区域被改动比例", "参考图被检出比例", "参考图误改MSE"], fp_rows),
             "<p class='muted'>固定预算限制的是精确率、正常区误差和参考图误改。即使误差受控，误检像素数仍可能上升，所以这里同时公开数量。</p></section>",
             "<section><h2>开发阶段的完整阈值曲线</h2><p>先控制精确率、正常区误差和参考图误改，再要求召回提高25%、整图误差下降5%。每种方法只使用最终900步权重。误差轴在0.01以上使用对数刻度，便于同时查看低误改和失控阈值。</p>"]
    bits.append(f'<img class="wide" src="{url(OUT / "development_curves.png")}" alt="全部开发阈值的召回、精确率和误检曲线">')
    curve_rows = []
    for key, c in selection["candidates"].items():
        b = exp.brief(c)
        curve_rows.append([SHORT[c["arm"]], f'{c["threshold"]:.2f}', pct(b["recall"]), pct(b["precision"]),
                           fmt(b["normal_mse"]), fmt(b["control_mse"]), "通过" if c["budget_passed"] else "超出或精确率不足",
                           "通过" if c["eligible"] else "未通过"])
    bits += ["<details><summary>展开全部阈值指标</summary>", table(["方案", "阈值", "召回", "精确率", "正常区MSE", "参考MSE", "误检预算", "全部规则"], curve_rows), "</details></section>"]
    contrast_rows = [[SHORT[a]] + [pct(summary["contrast"][a][b]["pixel_recall"]) for b in ("dark", "bright", "weak")] for a in ("baseline",) + exp.ARMS]
    bits += ["<section><h2>哪些损伤被找到了</h2>", table(["方案", "变暗像素召回", "变亮像素召回", "弱变化像素召回"], contrast_rows),
             "<p class='muted'>这三类仅按损伤前后灰度差划分：≤−3、≥3、绝对值&lt;3；属于诊断，不是人工标注的划痕类别。</p>"]
    level_rows = []
    for level, label in (("light", "轻度"), ("medium", "中度"), ("heavy", "重度")):
        for arm in ("baseline",) + exp.ARMS:
            g = summary["by_level"][level][arm]
            level_rows.append([label, SHORT[arm], pct(g["damaged"]["means"]["recall"]),
                               pct(g["damaged"]["pixel_precision"]), fmt(g["damaged"]["means"]["full_mse"])])
    bits += [table(["严重度", "方案", "召回率", "精确率", "整图MSE"], level_rows), "</section>",
             "<section><h2>逐图检查</h2><p>每个来源可展开查看三种严重度。黄色是自动检测结果，最后一行为对应修复。点击图片可放大。所有来源都列出，包括退化案例。</p>",
             '<input id="filter" placeholder="筛选来源编号" aria-label="筛选来源编号">']
    for source in sorted({r["source_id"] for r in rows}):
        bits.append(f'<details class="source" data-source="{html.escape(source, quote=True)}"><summary>{html.escape(source)}</summary>')
        for row in [r for r in rows if r["source_id"] == source]:
            sid = row["id"]
            stats = " · ".join(f'{SHORT[a]} 召回{pct(lookup[(sid,a)]["recall"])} / 整图MSE {fmt(lookup[(sid,a)]["full_mse"])}' for a in ("baseline",) + exp.ARMS)
            bits.append(f'<h3>{html.escape(row["level"])} · {html.escape(sid)}</h3><p>{stats}</p><div class="grid">')
            for label, path in images[sid]:
                bits.append(f'<figure><a href="{url(path)}"><img loading="lazy" src="{url(path)}" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>')
            bits.append("</div>")
        bits.append("</details>")
    bits += ["</section><section><h2>参考图误改与重点案例</h2><p>重点案例同时包含新方案的最大改善、最大退化，以及误改增量最大的参考图。</p>"]
    for sheet in sheets:
        bits.append(f'<p>{link(ROOT / sheet["path"], sheet["id"])}</p>')
    bits.append("<details><summary>展开全部参考图对照</summary>")
    for r in controls:
        sid = r["source_id"] + "_control"
        bits.append(f'<details><summary>{html.escape(sid)}</summary><div class="grid">')
        for label, path in images[sid]:
            bits.append(f'<figure><a href="{url(path)}"><img loading="lazy" src="{url(path)}" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>')
        bits.append("</div></details>")
    bits += ["</details></section><section><h2>训练和核验</h2>"]
    training_rows = []
    for arm in exp.ARMS:
        run = exp.read(OUT / arm / "runtime.json")
        pre = exp.read(OUT / "preparation" / f"preflight_{arm}.json")
        training_rows.append([SHORT[arm], f'{pre["parameters"]:,}', "900 + 900", f'{run["seconds"]/60:.1f}分钟', f'{run["peak_gpu_reserved_GiB"]:.2f}GB', "编码器已更新；归一化未变"])
    bits += [table(["方案", "参数量", "损伤/负样本次数", "训练耗时", "峰值显存", "核验"], training_rows),
             f'<img class="wide" src="{url(OUT / "training_losses.png")}" alt="训练损失曲线">',
             f'<p>独立程序复算了{audit["checked_records"]}条指标，并重放{len(audit["forward_replays"])}次图像推理。现有1713组训练对、571个来源，标签和图像均未更换。</p>',
             "<p>这是一轮单种子、固定900步的试验。HRNet还同时改变了RGB输入、预训练和输出头，因此结果不能单独归因于网络结构；失败也不能证明这种结构已达到性能上限。</p>"]
    for path, label in ((OUT / "protocol.json", "冻结方案"), (OUT / "selection.json", "开发选型"), (OUT / "summary.json", "完整结果"),
                        (OUT / phase / "verification.json", "独立核验"), (OUT / "preparation/label_visual_review.json", "标签抽查"),
                        (OUT / "development_curves.svg", "可导出曲线")):
        bits.append(link(path, label) + "　")
    if summary["accepted"]:
        bits.append(link(OUT / "selected_detector.json", "确认候选配置") + "　" + link(OUT / "implementation_parity.json", "复用入口一致性"))
    bits.append('<p>HRNet预训练来源：<a href="https://huggingface.co/timm/hrnet_w18_small_v2.ms_in1k">timm / HRNet-W18-small-v2</a>。本轮不修改产品默认检测器。</p></section></main>'
                '<script>document.getElementById("filter").addEventListener("input",e=>{const q=e.target.value.trim().toLowerCase();document.querySelectorAll(".source").forEach(x=>x.hidden=!x.dataset.source.toLowerCase().includes(q));});</script></html>')
    text = "\n".join(bits)
    (OUT / "index.html").write_text(text, encoding="utf-8")
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
        def handle_starttag(self, tag, attrs):
            self.links += [value for key, value in attrs if key in ("src", "href") and value and not value.startswith(("https:", "#"))]
    parser = Links()
    parser.feed(text)
    for href in parser.links:
        exp.require((OUT / unquote(href)).resolve().is_file(), "Broken link: " + href)
    for filename in ("index.html", "development_curves.png", "development_curves.svg", "training_losses.png"):
        path = OUT / filename
        assets[exp.rel(path)] = exp.sha(path)
    exp.write(OUT / "report_manifest.json", dict(status="generated_and_links_checked", summary_sha256=exp.sha(OUT / "summary.json"),
              report_sha256=exp.sha(OUT / "index.html"), assets=assets, sources=source_count, links_checked=len(parser.links),
              contact_sheets=sheets, visual_inspection="pending", browser_render="not yet checked"))
    print(json.dumps(dict(status="generated", sources=source_count, links_checked=len(parser.links), sheets=sheets)), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures-only", action="store_true")
    if parser.parse_args().figures_only:
        exp.check()
        figures(exp.read(OUT / "selection.json"))
        manifest = exp.read(OUT / "report_manifest.json")
        for filename in ("development_curves.png", "development_curves.svg", "training_losses.png"):
            manifest["assets"][exp.rel(OUT / filename)] = exp.sha(OUT / filename)
        manifest["generator_sha256"] = exp.sha(Path(__file__))
        exp.write(OUT / "report_manifest.json", manifest)
        print(json.dumps(dict(status="figures_refreshed")), flush=True)
    else:
        main()
