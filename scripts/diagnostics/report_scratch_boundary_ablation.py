"""Local visual evidence for the fixed exterior-band experiment."""
from __future__ import annotations

import html
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.diagnostics import scratch_boundary_ablation as exp

OUT = exp.OUT
LABELS = dict(control="原配对监督", boundary="加入边界负监督")


def pct(value):
    return f"{value*100:.2f}%"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p, d = exp.check()
    s, v = exp.read(OUT / "summary.json"), exp.read(OUT / "verification.json")
    exp.require(v["status"] == "passed" and v["summary_sha256"] == exp.sha(OUT / "summary.json"), "Verify before report")
    arrays = exp.base.load_samples(d)
    repairs = {(r["arm"], r["id"], r["threshold"], r["kind"]): r for r in exp.read(OUT / "repair_records.json")}
    values = {(a, r["id"], r["threshold"]): r for a, endpoint in s["endpoints"].items() for r in endpoint["records"]}
    folder = OUT / "report"
    folder.mkdir(exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    heading = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    assets, sheets = {}, {}
    probabilities = {}
    for arm in LABELS:
        with np.load(exp.response_path(arm, 2400, p)) as source:
            probabilities[arm] = {key: source[key] for key in source.files}
    for row in d["samples"]:
        sid, data = row["id"], arrays[row["id"]]
        truth = data["truth"] > 0
        ring, _ = exp.masks(truth)
        for th in p["thresholds"]:
            masks = {a: probabilities[a][sid+"__damaged"] >= th for a in LABELS}
            errors = {}
            for arm, pred in masks.items():
                error = np.zeros((256, 256, 3), np.uint8)
                error[pred&truth] = (40, 190, 125)
                error[pred&~truth] = (245, 95, 65)
                error[~pred&truth] = (75, 145, 255)
                errors[arm] = error
            cells = [("参考图", data["reference"]), ("现有受损图", data["damaged"]),
                ("原正标签（保持不变）", truth.astype(np.uint8)*255), ("新增负监督区域（仅训练）", ring.astype(np.uint8)*255),
                ("原组预测", masks["control"].astype(np.uint8)*255), ("边界组预测", masks["boundary"].astype(np.uint8)*255),
                ("原组：绿检出 / 红误检 / 蓝漏检", errors["control"]), ("边界组：绿检出 / 红误检 / 蓝漏检", errors["boundary"])]
            for arm in LABELS:
                cells.append((LABELS[arm]+" → Telea", np.array(Image.open(ROOT / repairs[(arm, sid, th, "damaged")]["telea_path"])) ))
            for arm in LABELS:
                cells.append((LABELS[arm]+" · 参考图预测", (probabilities[arm][sid+"__reference"] >= th).astype(np.uint8)*255))
            sheet = Image.new("RGB", (1100, 950), "#f3f6fa")
            draw = ImageDraw.Draw(sheet)
            role = "四张拟合之一" if sid in p["fit_ids"] else "本轮仅观察"
            draw.text((12, 8), f"{sid} · {role} · 固定第 2,400 步 · 阈值 {th:.2f} · 所有图块原生 256 × 256", font=heading, fill="#183449")
            for i, (label, image) in enumerate(cells):
                x, y = 12+(i%4)*274, 44+(i//4)*286
                draw.text((x, y), label, font=font, fill="#183449")
                sheet.paste(Image.fromarray(image).convert("RGB"), (x, y+24))
            a, b = values[("control", sid, th)], values[("boundary", sid, th)]
            draw.text((12, 913), f'精确率 {pct(a["precision"])} → {pct(b["precision"])}  |  召回率 {pct(a["recall"])} → {pct(b["recall"])}  |  标注外 3 px 误检 {a["band_fp"]} → {b["band_fp"]}', font=font, fill="#183449")
            path = folder / f"{sid}_{th:.2f}.png"
            sheet.save(path)
            sheets[f"{sid}__{th:.2f}"] = path.relative_to(OUT).as_posix()
            assets[exp.rel(path)] = exp.sha(path)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 11), constrained_layout=True)
    for i, sid in enumerate(p["fit_ids"]):
        for j, (key, label) in enumerate((("precision", "精确率"), ("recall", "召回率"), ("band_fp", "标注外 3 px 误检像素"))):
            ax = axes[i, j]
            for arm, color in (("control", "#5e7186"), ("boundary", "#087f83")):
                records = [next(r for r in exp.read(OUT / arm / f"step_{step:04d}/scores.json")["records"] if r["id"] == sid and r["threshold"] == .5) for step in p["checks"]]
                ax.plot(p["checks"], [r[key]*(100 if key != "band_fp" else 1) for r in records], "o-", color=color, label=LABELS[arm], markersize=4)
            ax.set_title(sid+" · "+label)
            ax.set_xlabel("更新次数")
            ax.grid(alpha=.15)
            if key != "band_fp":
                ax.set_ylim(-3, 104)
                ax.set_ylabel("%")
            if i == 0 and j == 0:
                ax.legend(fontsize=9)
    fig.suptitle("相同起点与更新顺序 · 主阈值 0.50 · 每张累计 600 次更新", fontsize=15)
    path = folder / "learning_curves.png"
    fig.savefig(path, dpi=150, facecolor="#f3f6fa")
    plt.close(fig)
    assets[exp.rel(path)] = exp.sha(path)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), constrained_layout=True)
    x = np.arange(4)
    for ax, key, label in zip(axes, ("normal_mse", "full_mse"), ("正常区域改动误差", "全图误差")):
        for off, arm, color in ((-.2, "control", "#6b7d90"), (.2, "boundary", "#087f83")):
            ax.bar(x+off, [repairs[(arm, sid, .5, "damaged")][key] for sid in p["fit_ids"]], .38, label=LABELS[arm], color=color)
        if key == "full_mse":
            ax.scatter(x, [repairs[("control", sid, .5, "damaged")]["input_mse"] for sid in p["fit_ids"]], marker="_", s=180, color="#b15f23", label="受损输入")
        ax.set_xticks(x, [sid[-2:] for sid in p["fit_ids"]])
        ax.set_xlabel("拟合素材编号")
        ax.set_ylabel("MSE（越低越好，8 位 RGB）")
        ax.set_title(label)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=.15)
    fig.suptitle("预测掩码 → Telea，半径 3；仅在预测范围写回", fontsize=15)
    path = folder / "repair_comparison.png"
    fig.savefig(path, dpi=150, facecolor="#f3f6fa")
    plt.close(fig)
    assets[exp.rel(path)] = exp.sha(path)
    # The narrative is authored only after observing the fixed final result.
    narrative = exp.read(OUT / "interpretation.json")
    reduction = 1-s["band_fp_boundary"]/s["band_fp_control"]
    worst = min(values[("boundary", sid, .5)]["recall"]-values[("control", sid, .5)]["recall"] for sid in p["fit_ids"])
    highfit = sum(s["gates"][sid]["high_fit"] for sid in p["fit_ids"])
    cards = [(f'{s["band_fp_control"]} → {s["band_fp_boundary"]}', "四张边界误检像素", f"变化 {reduction*100:.2f}% 减少"),
        (f"{worst*100:+.2f} 个百分点", "四张中最差召回变化", "固定要求：每张下降不超过 2 个百分点"),
        (f"{highfit} / 4", "最终高拟合达标", "精确率、召回率、F1 与误报约束同时达标"),
        ("通过" if s["passes_screen"] else "未通过", "本轮完整筛选", "包括逐张召回保护与修复误差条件")]
    card_html = "".join(f'<article><small>{html.escape(label)}</small><strong>{html.escape(value)}</strong><p>{html.escape(note)}</p></article>' for value, label, note in cards)
    table = []
    for row in d["samples"]:
        sid = row["id"]
        for th in p["thresholds"]:
            for arm in LABELS:
                r, rp = values[(arm, sid, th)], repairs[(arm, sid, th, "damaged")]
                table.append(f'<tr data-th="{th:.2f}"><td>{sid}<small>{"拟合" if sid in p["fit_ids"] else "仅观察"}</small></td><td>{LABELS[arm]}</td>'+"".join(f'<td>{pct(r[k])}</td>' for k in ("precision", "recall", "f1", "inner_recall", "normal_fpr", "reference_at_support"))+f'<td>{r["band_fp"]}</td><td>{rp["normal_mse"]:.4f}</td><td>{rp["full_mse"]:.4f}</td></tr>')
    gates = []
    gate_names = dict(high_fit="达到原高拟合门槛", recall_preserved="召回下降 ≤2pp", precision_nondecrease="精确率不降", f1_nondecrease="F1 不降", normal_fpr_nonincrease="正常区误报不升", normal_repair_mse_nonincrease="正常区修复误差不升")
    for sid, record in s["gates"].items():
        gates.append('<tr><td>'+sid+'</td>'+"".join('<td>'+('通过' if record[k] else '未通过')+'</td>' for k in gate_names)+'</tr>')
    sample_options = "".join(f'<option value="{r["id"]}">{r["id"]} · {html.escape(r["row"]["source_id"])}</option>' for r in d["samples"])
    commentary = "".join(f'<p>{html.escape(text)}</p>' for text in narrative["findings"])
    timeline = []
    for arm in LABELS:
        source = ROOT / p["control_folder"] if arm == "control" else OUT / arm
        runtime, logs = exp.read(source / "runtime.json"), exp.read(source / "training_log.json")
        gaps = [b["seconds"]-a["seconds"] for a, b in zip(logs, logs[1:])]
        timeline.append(dict(arm=arm, reused=arm == "control", seconds=runtime["seconds"], updates=2400, max_interval_seconds=max(gaps), long_intervals_gt60=sum(t > 60 for t in gaps)))
    exp.write(OUT / "timing_review.json", timeline)
    result = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>划痕边界负样本对照</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fa;color:#193046;font:16px/1.7 "Microsoft YaHei",sans-serif}}main{{max-width:1380px;margin:auto;padding:32px}}h1{{font-size:34px;line-height:1.35}}h2{{font-size:23px;margin:36px 0 12px}}p{{max-width:1100px}}.tag,small{{color:#5a7184;font-size:13px}}small{{display:block}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}article,.panel{{background:#fff;border:1px solid #dce5ed;border-radius:12px;padding:20px}}article strong{{display:block;font-size:27px;line-height:1.4;margin:12px 0}}article p{{font-size:13px}}.note{{background:#fff3de;border-radius:9px;padding:16px 20px}}img{{max-width:100%;height:auto}}.scroll{{overflow:auto;background:#fff;border-radius:10px}}table{{border-collapse:collapse;min-width:1180px;width:100%;font-size:13px}}th,td{{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #e1e8ef}}th{{background:#e7eef5}}td:first-child,td:nth-child(2){{text-align:left}}a{{color:#2266a8}}label{{display:inline-block;margin:8px 20px 12px 0}}select{{padding:8px;border:1px solid #b6c8d8;background:white;border-radius:6px}}details{{margin:18px 0}}@media(max-width:850px){{main{{padding:16px}}.cards{{grid-template-columns:1fr 1fr}}h1{{font-size:27px}}}}</style>
<main><div class="tag">PhotoRevival · 2026-10-21 · 原生 256 × 256 · 图像 → 检测 → 预测掩码 → 修复</div><h1>{html.escape(narrative["headline"])}</h1>{commentary}<div class="cards">{card_html}</div>
<p class="note">本轮是四张既有合成训练裁片的单次拟合诊断。原组复用上轮已验证结果，边界组从相同初始权重重新训练；GPU 反向运算存在少量非确定性，因此不能把单次差异当成多次重复的统计结论。两张观察素材也曾进入初始模型的历史训练池，不能称为新盲测。生产检测器未替换。</p>
<h2>固定条件与唯一改动</h2><div class="panel"><p>同一三通道 U-Net、四张原生 RGB 裁片、同一初始权重、完整的 2,400 次更新顺序，每张 600 次；学习率 0.0001、AdamW、原配对损失、冻结 BatchNorm、无增强。训练前两组预测逐像素相同。保留先检测、再用预测掩码修复的流程。</p><p>边界组只增加一项：对原正标签外、欧氏距离不超过 3 个像素的区域，加入权重 0.5 的负监督。区域可能包含斑点之间的空隙，绝不覆盖原正标签。标注、参考图和边界区仅用于训练与评分；推理只输入图像，没有腐蚀预测掩码。</p><p>固定最终第 2,400 步、阈值 0.50 作主比较；0.78 仅补充展示。要求四张分别达到精确率、召回率、F1 ≥90%，正常区误报 ≤0.5%，参考图覆盖 ≤0.1%，参考同位置误报 ≤1%；同时每张召回下降不超过 2 个百分点、精确率与 F1 不降、正常区误报和修复误差不升，四张边界误检合计至少减半，平均全图修复误差不升。</p></div>
<h2>逐张判定</h2><div class="scroll"><table><thead><tr><th>素材</th>{''.join('<th>'+label+'</th>' for label in gate_names.values())}</tr></thead><tbody>{''.join(gates)}</tbody></table></div><p>边界误检减半：{'通过' if s['collective_gates']['band_fp_at_least_halved'] else '未通过'}；平均全图修复误差不升：{'通过' if s['collective_gates']['mean_full_repair_mse_nonincrease'] else '未通过'}。原有“第 1,600 与 2,400 步均四张高拟合达标”条件：{'通过' if s['original_sustained_fit'] else '未通过'}。这些是研究筛选条件，不能作为上线依据。</p>
<h2>学习过程</h2><img src="report/learning_curves.png" alt="四张素材的精确率、召回率与边界误检随训练步数变化">
<h2>修复是否受益</h2><img src="report/repair_comparison.png" alt="原组与边界组使用预测掩码修复后的正常区域及全图误差"><p>{html.escape(narrative['repair'])}</p>
<h2>查看预测与修复</h2><div class="panel"><label>素材 <select id="sample">{sample_options}</select></label><label>阈值 <select id="threshold"><option value="0.50">0.50 · 主结果</option><option value="0.78">0.78 · 补充</option></select></label><a id="full" target="_blank"><img id="case" alt="原图、受损、标签、两组预测、误检漏检、两组修复与参考图误报"></a><p class="tag">点击打开原尺寸；每个图块 256 × 256。误差图中绿色为检出，红色为误检，蓝色为漏检。修复统一使用 Telea 半径 3，仅在预测掩码内写回。原标签来自合成透明度范围，含磨损与斑点，参考图也不保证完全无损。</p></div>
<h2>完整指标</h2><p>下表跟随上方阈值切换。“内边缘召回”统计正标签中与背景直接相邻的像素，用于检查细边缘是否被过度压制。误报率分母为非标注像素。MSE 使用 8 位 RGB，越低越好。</p><div class="scroll"><table><thead><tr><th>素材</th><th>方法</th><th>精确率</th><th>召回率</th><th>F1</th><th>内边缘召回</th><th>正常区误报</th><th>参考同位置误报</th><th>边界误检像素</th><th>正常区 MSE</th><th>全图 MSE</th></tr></thead><tbody>{''.join(table)}</tbody></table></div>
<h2>独立复核与下一步</h2><p>独立重做 {v['source_composites_replayed']} 对原始合成与 12 张边界掩码、重算 {v['segmentation_records']} 条检测记录、CPU 回放 {v['cpu_forwards']} 次推理，并逐像素重做 {v['repair_records']} 次修复。CPU/GPU 最大概率差 {v['cpu_gpu_max_abs_error']:.8f}，固定阈值下共 {v['cpu_gpu_threshold_flips']} 个像素翻转；用 CPU 输出重算最终检测与修复条件，所有最终判定一致。</p><p>{html.escape(narrative['next'])}</p><p class="tag">报告图像已在本地检查；浏览器对本地文件的访问被安全规则阻止，未验证浏览器渲染及交互。图表和全部链接另做静态检查。</p>
<details><summary>方案与原始证据</summary><p><a href="protocol.json">冻结方案</a> · <a href="band_audit.json">边界区域核查</a> · <a href="summary.json">完整结果</a> · <a href="verification.json">独立复核</a> · <a href="repair_records.json">修复记录</a> · <a href="timing_review.json">运行时间</a> · <a href="interpretation.json">结论记录</a></p><p class="tag">方案 SHA256：{exp.sha(OUT / 'protocol.json')}</p></details></main>
<script>const sheets={json.dumps(sheets)};const sample=document.getElementById('sample'),threshold=document.getElementById('threshold');function update(){{const path=sheets[sample.value+'__'+threshold.value];document.getElementById('case').src=path;document.getElementById('full').href=path;document.querySelectorAll('tr[data-th]').forEach(r=>r.hidden=r.dataset.th!==threshold.value);}}[sample,threshold].forEach(el=>el.addEventListener('change',update));update();</script></html>'''
    (OUT / "index.html").write_text(result, encoding="utf-8")
    exp.write(OUT / "report_assets.json", assets)
    links = set(re.findall(r'(?:href|src)="([^"]+)"', result)) | set(sheets.values())
    for path in links:
        exp.require((OUT / path).is_file(), "Broken link: "+path)
    (folder / "interaction.js").write_text(re.search(r"<script>(.*?)</script>", result, re.S).group(1), encoding="utf-8")
    exp.write(OUT / "report_checks.json", dict(status="static_links_passed", links_checked=len(links), assets=len(assets),
        report_sha256=exp.sha(OUT / "index.html"), summary_sha256=exp.sha(OUT / "summary.json"), browser_rendering_tested=False))
    print(dict(report=str(OUT / "index.html"), assets=len(assets), links=len(links)), flush=True)


if __name__ == "__main__":
    main()
