"""Readable, local report for the verified single-pair diagnostic."""
from __future__ import annotations

import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.diagnostics import scratch_single_pair as exp

OUT = exp.OUT
LABELS = dict(paired_structure="原配对训练", paired_support="加强同位置监督", four_pairs="四张扩样")


def pct(x):
    return f"{100*x:.2f}%"


def preview():
    """Native single-pair masks, available while the conditional expansion runs."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p, d = exp.check()
    data = exp.base.load_samples(d)[p["single_id"]]
    cells = [("参考图", data["reference"]), ("受损图", data["damaged"]),
             ("原标注", data["truth"]), ("RGB 差绝对值 ×16（仅诊断）", np.minimum(abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16))*16, 255).astype(np.uint8))]
    for name in p["arms"]:
        with np.load(OUT / name / "step_1200/responses.npz") as probs:
            for kind, label in (("damaged", "受损预测"), ("reference", "参考预测")):
                cells.append((LABELS[name]+" · "+label, (probs[p["single_id"]+"__"+kind] >= .5).astype(np.uint8)*255))
    sheet = Image.new("RGB", (1100, 620), "#f3f6fa")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), "单张最终结果 · 两组均 1,200 步 · 阈值 0.50 · 原生像素 · 差分未输入检测器", font=font, fill="#17304a")
    for i, (label, value) in enumerate(cells):
        x, y = 12+(i%4)*274, 42+(i//4)*286
        draw.text((x, y), label, font=font, fill="#17304a")
        sheet.paste(Image.fromarray(value).convert("RGB"), (x, y+23))
    path = OUT / "report/single_pair_preview.png"
    path.parent.mkdir(exist_ok=True)
    sheet.save(path)
    print(str(path), flush=True)


def main():
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p, d = exp.check()
    s, v = exp.read(OUT / "summary.json"), exp.read(OUT / "verification.json")
    exp.require(v["status"] == "passed" and v["summary_sha256"] == exp.sha(OUT / "summary.json"), "Verify first")
    runs = list(p["arms"]) + (["four_pairs"] if s["decision"]["expanded"] else [])
    robustness = []
    for name in runs:
        steps = p["four_decision_steps"] if name == "four_pairs" else p["single_decision_steps"]
        for step in steps:
            score = exp.read(OUT / name / f"step_{step:04d}/scores.json")
            for r in score["records"]:
                if r["role"] != "fit" or r["threshold"] != .5:
                    continue
                bounds = []
                positive, normal = r["tp"]+r["fn"], r["fp"]+r["tn"]
                for adverse in (True, False):
                    tp = max(0, r["tp"]-1) if adverse else min(positive, r["tp"]+1)
                    fp = min(normal, r["fp"]+1) if adverse else max(0, r["fp"]-1)
                    offset = 1 if adverse else -1
                    bound = dict(precision=tp/(tp+fp) if tp+fp else 0., recall=tp/positive,
                        f1=2*tp/(tp+fp+positive), normal_fpr=fp/normal,
                        reference_coverage=max(0, round(r["reference_coverage"]*65536)+offset)/65536,
                        reference_at_support=max(0, round(r["reference_at_support"]*positive)+offset)/positive)
                    bounds.append(exp.passed(bound, p))
                stable = bounds[0] if r["criteria_passed"] else not bounds[1]
                exp.require(stable, "One-pixel tolerance could change a decision")
                robustness.append(dict(run=name, step=step, id=r["id"], decision_stable=True))
    exp.write(OUT / "threshold_robustness.json", dict(status="passed", observed_total_threshold_flips=v["cpu_gpu_threshold_flips"],
        interpretation="Every primary fit-case gate is unchanged even if TP, FP and reference positive counts each move by one pixel in the most adverse direction. This bounds the single observed CPU/GPU threshold flip.", records=robustness))
    (OUT / "report").mkdir(exist_ok=True)
    arrays = exp.base.load_samples(d)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    assets, sheets = {}, {}
    repairs = {(r["method"], r["id"], r["threshold"], r["kind"]): r for r in exp.read(OUT / "repair_records.json")}
    methods = ["paired_structure_0000"] + [name+f"_{2400 if name=='four_pairs' else 1200:04d}" for name in runs]
    spatial = []
    for method in methods:
        name, step = method.rsplit("_", 1)
        with np.load(OUT / name / f"step_{step}/responses.npz") as probs:
            for row in d["samples"]:
                sid = row["id"]
                mask = arrays[sid]["truth"] > 0
                distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                for threshold in (.5, .78):
                    fp = (probs[sid+"__damaged"] >= threshold) & ~mask
                    counts = [int((fp & band).sum()) for band in (distance <= 1, (distance > 1)&(distance <= 3),
                              (distance > 3)&(distance <= 8), distance > 8)]
                    # Independently cross-check Euclidean bands with integer disk dilation.
                    for radius, expected in ((1, counts[0]), (3, sum(counts[:2])), (8, sum(counts[:3]))):
                        yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
                        disk = ((xx*xx+yy*yy) <= radius*radius).astype(np.uint8)
                        near = cv2.dilate(mask.astype(np.uint8), disk) > 0
                        exp.require(int((fp & near).sum()) == expected, "Spatial distance/dilation cross-check")
                    score = next(r for r in s["endpoints"][method]["records"] if r["id"] == sid and r["threshold"] == threshold)
                    exp.require(sum(counts) == score["fp"], "Spatial FP decomposition")
                    spatial.append(dict(method=method, id=sid, threshold=threshold, fp=score["fp"],
                        bins=dict(zip(["distance_le1", "distance_1to3", "distance_3to8", "distance_gt8"], counts)),
                        within3_fraction=sum(counts[:2])/score["fp"] if score["fp"] else None,
                        farther8_fraction=counts[3]/score["fp"] if score["fp"] else None))
    exp.write(OUT / "fp_spatial.json", dict(scope="Post-hoc descriptive analysis only; does not alter frozen gates, thresholds, training or labels",
        definition="Euclidean distance in native pixels to nearest original true-support pixel; damaged-image false positives only",
        verification="Counts within radii 1, 3, 8 independently matched binary dilation by integer-coordinate Euclidean disks",
        records=spatial))
    for method in methods:
        name, step = method.rsplit("_", 1)
        folder = OUT / name / f"step_{step}"
        with np.load(folder / "responses.npz") as probs:
            for row in d["samples"]:
                sid, data = row["id"], arrays[row["id"]]
                for th in (.5, .78):
                    key = f"{method}__{sid}__{th:.2f}"
                    truth = data["truth"] > 0
                    a, b = probs[sid+"__damaged"], probs[sid+"__reference"]
                    pred, ref = a >= th, b >= th
                    error_map = data["damaged"].copy()
                    error_map[pred & truth] = (24, 190, 120)
                    error_map[pred & ~truth] = (242, 65, 70)
                    error_map[~pred & truth] = (55, 135, 245)
                    repair = repairs[(method, sid, th, "damaged")]
                    restored = exp.base.pixels(ROOT / repair["telea_path"])
                    cells = [("参考图", data["reference"]), ("受损图 · 原生 RGB", data["damaged"]),
                             ("原标注 · 合成损伤范围", data["truth"]),
                             ("受损图响应 · 亮=高", np.rint(a*255).astype(np.uint8)),
                             ("预测掩码", pred.astype(np.uint8)*255), ("绿检出 / 红误报 / 蓝漏检", error_map),
                             ("参考图响应 · 亮=高", np.rint(b*255).astype(np.uint8)),
                             ("参考图预测掩码", ref.astype(np.uint8)*255), ("预测掩码 → Telea 修复", restored)]
                    sheet = Image.new("RGB", (824, 952), "#f3f6fa")
                    draw = ImageDraw.Draw(sheet)
                    title = "共同起点" if int(step) == 0 else LABELS[name]
                    draw.text((12, 10), f"{sid} · {title} · 阈值 {th:.2f} · 256×256 原生像素", font=font, fill="#172a3a")
                    record = next(r for r in s["endpoints"][method]["records"] if r["id"] == sid and r["threshold"] == th)
                    draw.text((12, 38), f'召回 {pct(record["recall"])} · F1 {pct(record["f1"])} · 参考同位置误报 {pct(record["reference_at_support"])}', font=small, fill="#344c62")
                    for i, (label, value) in enumerate(cells):
                        x, y = 12+(i%3)*272, 70+(i//3)*286
                        draw.text((x, y), label, font=small, fill="#172a3a")
                        sheet.paste(Image.fromarray(value).convert("RGB"), (x, y+23))
                    draw.text((12, 931), f'修复正常区 MSE {repair["normal_mse"]:.4f}；参考图与标注仅用于训练/评分，推理只输入当前图像。', font=small, fill="#344c62")
                    path = OUT / "report" / (key+".png")
                    sheet.save(path)
                    sheets[key] = "report/"+path.name
                    assets[exp.rel(path)] = exp.sha(path)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8), constrained_layout=True)
    palette = ["#386dba", "#d16a29"]
    for name, line_color in zip(p["arms"], palette):
        points = []
        for step in p["single_checks"]:
            score = exp.read(OUT / name / f"step_{step:04d}/scores.json")
            points.append(next(r for r in score["records"] if r["id"] == p["single_id"] and r["threshold"] == .5))
        x = p["single_checks"]
        for axis, key in zip(axes.flat, ["recall", "precision", "reference_at_support", "separated_support"]):
            axis.plot(x, [100*r[key] for r in points], marker="o", color=line_color, label=LABELS[name])
    for axis, title in zip(axes.flat, ["受损图划痕召回率", "受损图预测精确率", "参考图同位置误报率", "同位置正确区分率：受损检出且参考未报"]):
        axis.set(title=title, xlabel="更新步数", ylabel="百分比", ylim=(-2, 102))
        axis.grid(alpha=.18)
        axis.legend(loc="best", frameon=False)
    axes[0, 0].axhline(90, color="#8997a4", linestyle="--", linewidth=1)
    axes[0, 1].axhline(90, color="#8997a4", linestyle="--", linewidth=1)
    axes[1, 0].axhline(1, color="#8997a4", linestyle="--", linewidth=1)
    fig.suptitle("单张弱划痕：是否学会区分新增损伤与原有底纹？\n同一模型、输入、初始化、步数；只改变监督权重。固定阈值 0.50")
    curve = OUT / "report/learning_curves.png"
    fig.savefig(curve, dpi=150)
    plt.close(fig)
    assets[exp.rel(curve)] = exp.sha(curve)
    decision = s["decision"]
    last_method = methods[-1]
    last_fit_ids = s["endpoints"][last_method]["fit_ids"]
    worse = [repairs[(last_method, sid, .5, "damaged")] for sid in last_fit_ids
             if repairs[(last_method, sid, .5, "damaged")]["full_mse"] > repairs[(last_method, sid, .5, "damaged")]["input_mse"]]
    repair_note = (f'最终训练组有 {len(worse)}/{len(last_fit_ids)} 张在 Telea 修复后整图误差高于受损输入：'+
                   "；".join(f'{r["id"]} 的 MSE {r["input_mse"]:.3f} → {r["full_mse"]:.3f}' for r in worse)+
                   '。因此检测高召回不能直接当作修复成功。') if worse else '最终训练组的整图修复误差均不高于输入；这仍只描述当前训练裁块。'
    part = [r for r in spatial if r["method"] == last_method and r["threshold"] == .5 and r["id"] in last_fit_ids]
    fp_total = sum(r["fp"] for r in part)
    close1 = sum(r["bins"]["distance_le1"] for r in part)
    close3 = sum(r["bins"]["distance_le1"]+r["bins"]["distance_1to3"] for r in part)
    boundary_note = (f'误检的位置进一步缩小了问题范围：最终训练组的 {fp_total:,} 个误检像素中，{pct(close1/fp_total)} 距原标注不超过 1 像素，{pct(close3/fp_total)} 不超过 3 像素。主要表现为损伤边缘及细碎空隙被多圈出。这个事后诊断没有改变评分、标签或通过标准。' if fp_total else '最终训练组在主阈值没有真值外预测像素。')
    expansion_panel = ""
    if decision["expanded"]:
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), constrained_layout=True)
        expansion_rows = []
        for sid, axis in zip(p["four_ids"], axes.flat):
            points = []
            for step in p["four_checks"]:
                score = exp.read(OUT / "four_pairs" / f"step_{step:04d}/scores.json")
                r = next(r for r in score["records"] if r["id"] == sid and r["threshold"] == .5)
                points.append(r)
                if step in p["four_decision_steps"]:
                    failed = [key.removesuffix("_min").removesuffix("_max") for key, value in p["criteria"].items()
                              if not (r[key.removesuffix("_min")] >= value if key.endswith("_min") else r[key.removesuffix("_max")] <= value)]
                    translations = dict(precision="精确率", recall="召回率", f1="F1", normal_fpr="正常区误检", reference_coverage="参考全图误报", reference_at_support="参考同位置误报")
                    reason = "通过" if not failed else "、".join(translations[k] for k in failed)+"未达标"
                    expansion_rows.append(f'<tr><td>{sid}</td><td>{step}</td><td>{pct(r["precision"])}</td><td>{pct(r["recall"])}</td><td>{pct(r["f1"])}</td><td>{pct(r["reference_at_support"])}</td><td>{reason}</td></tr>')
            for metric, label, color in [("recall", "召回率", "#386dba"), ("precision", "精确率", "#d16a29"), ("reference_at_support", "参考同位置误报", "#ac4484")]:
                axis.plot(p["four_checks"], [100*r[metric] for r in points], marker="o", label=label, color=color)
            axis.set(title=sid, xlabel="总更新步数（每张次数约为总数的 1/4）", ylabel="百分比", ylim=(-2, 102))
            axis.axhline(90, linestyle="--", linewidth=1, color="#aab4c0")
            axis.grid(alpha=.18)
            axis.legend(frameon=False, fontsize=9)
        fig.suptitle("四张扩样：每张单独判断，固定阈值 0.50\n从共同初始权重重新训练，并非从单张最终权重继续")
        path = OUT / "report/four_learning_curves.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        assets[exp.rel(path)] = exp.sha(path)
        expansion_panel = '<h2>四张扩样的逐张结果</h2><img src="report/four_learning_curves.png" alt="四张弱划痕逐张的学习曲线"><div class="scroll"><table><thead><tr><th>素材</th><th>更新步数</th><th>精确率</th><th>召回率</th><th>F1</th><th>参考同位置误报</th><th>完整标准</th></tr></thead><tbody>'+"".join(expansion_rows)+'</tbody></table></div>'
    if not decision["expanded"]:
        headline = "单张仍未通过配对拟合标准"
        conclusion = "两组在固定预算内都没有同时满足高召回与低误报，因此按预定规则停止扩样。这个结果说明当前训练配置尚未把这张弱损伤与底纹可靠分开；不能据此断言该网络永远学不会。"
    elif decision["four_passed"]:
        headline = "单张学会区分，四张扩样也通过拟合标准"
        conclusion = "当前检测器在这组弱损伤上具备拟合能力；仍需在更大素材集与来源隔离的数据上检验迁移和误报，不能把训练拟合当作实际可用率。"
    else:
        headline = "单张通过，四张扩样仍未通过"
        conclusion = "单张成功证明该配置可以区分至少这张弱损伤与参考底纹；扩样后尚未稳定满足所有要求。四张每张仅训练 600 次，低于单张的 1,200 次，不能把差异直接归因于样本冲突。"
    cards = []
    for method in methods:
        name, step = method.rsplit("_", 1)
        r = next(r for r in s["endpoints"][method]["records"] if r["id"] == p["single_id"] and r["threshold"] == .5)
        title = "共同起点" if int(step) == 0 else LABELS[name]
        cards.append(f'<article><h3>{title}</h3><b>{pct(r["recall"])}</b><span>弱划痕召回率</span><p>精确率 {pct(r["precision"])} · F1 {pct(r["f1"])}</p><p>参考同位置误报 {pct(r["reference_at_support"])}</p></article>')
    table = []
    for method in methods:
        name, step = method.rsplit("_", 1)
        title = "共同起点" if int(step) == 0 else LABELS[name]
        for r in s["endpoints"][method]["records"]:
            rep = repairs[(method, r["id"], r["threshold"], "damaged")]
            role = "本轮训练" if r["role"] == "fit" else "仅观察"
            table.append(f'<tr data-th="{r["threshold"]:.2f}"><td>{title}</td><td>{r["id"]}<small>{role}</small></td>' +
                "".join(f'<td>{pct(r[k])}</td>' for k in ("precision", "recall", "f1", "normal_fpr", "reference_at_support", "reference_coverage", "separated_support")) +
                f'<td>{rep["normal_mse"]:.4f}</td><td>{rep["full_mse"]:.4f}</td></tr>')
    runtime_rows = []
    for name in runs:
        run = exp.read(OUT / name / "runtime.json")
        logs = exp.read(OUT / name / "training_log.json")
        gaps = [b["seconds"]-a["seconds"] for a, b in zip(logs, logs[1:])]
        runtime_rows.append(dict(run=name, updates=run["steps"], wall_seconds=run["seconds"],
                                 max_between_update_seconds=max(gaps), long_intervals_gt60=sum(g>60 for g in gaps)))
    exp.write(OUT / "timing_review.json", runtime_rows)
    criteria = "精确率 / 召回率 / F1 均 ≥90%；正常区域误报 ≤0.5%；参考图全图覆盖 ≤0.1%；参考图标注对应位置误报 ≤1%。单张在第 800、1,200 步均需达标；扩样在第 1,600、2,400 步每张均需达标。"
    options = "".join(f'<option value="{m}">{"共同起点" if m.endswith("_0000") else LABELS[m.rsplit("_",1)[0]]}</option>' for m in methods)
    sample_opts = "".join(f'<option value="{r["id"]}" {"selected" if r["id"]==p["single_id"] else ""}>{r["id"]} · {html.escape(r["row"]["source_id"])}</option>' for r in d["samples"])
    result = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单张弱划痕配对拟合</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fa;color:#193046;font:16px/1.65 "Microsoft YaHei",sans-serif}}main{{max-width:1380px;margin:auto;padding:32px}}h1{{font-size:34px;line-height:1.3}}h2{{margin:36px 0 12px;font-size:23px}}p{{max-width:1050px}}.tag{{color:#526a80;font-size:14px}}.cards{{display:grid;grid-template-columns:repeat({len(cards)},1fr);gap:16px}}article,.panel{{padding:20px;background:white;border:1px solid #dde4eb;border-radius:12px}}article b{{font-size:34px;display:block}}article span,small{{display:block;color:#587084;font-size:13px}}article p{{font-size:14px;margin:8px 0}}img{{max-width:100%;height:auto}}.scroll{{overflow:auto;background:white;border-radius:12px}}table{{border-collapse:collapse;min-width:1200px;width:100%;font-size:13px}}th,td{{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #e5ebf0}}th{{background:#e6edf5}}td:first-child,td:nth-child(2){{text-align:left}}label{{display:inline-block;margin:8px 16px 10px 0}}select{{padding:8px;border:1px solid #bdcbd8;border-radius:6px;background:white}}a{{color:#2265a4}}.note{{background:#fff4df;padding:14px 18px;border-radius:8px}}details{{margin:16px 0}}@media(max-width:800px){{main{{padding:16px}}.cards{{grid-template-columns:1fr 1fr}}h1{{font-size:27px}}}}</style>
<main><div class="tag">PhotoRevival · 2026-10-21 · 原生 256 × 256 · 固定检测 → 掩码 → 修复</div><h1>{headline}</h1><p>{conclusion}</p>
<p class="note">这是已有合成素材的拟合诊断。选中的 fit_weak_04 在标注范围内每个像素都有 RGB 变化，是较有利的弱损伤例子；其他五张只观察，不用于单张训练。全部素材曾进入初始模型的历史训练池，不能称为新盲测。</p>
<div class="cards">{"".join(cards)}</div><p class="tag">卡片仅显示选中单张的最终结果，固定阈值 0.50。完整判定要求多个检查点同时通过。</p>
<p class="note">{repair_note}</p>
<p><strong>{boundary_note}</strong></p>
<h2>固定了什么，比较了什么</h2><div class="panel"><p>两组相同的三通道 U-Net、共同初始权重、原生 RGB 输入、学习率 0.0001、训练次序与 1,200 次更新；冻结 BatchNorm，训练其余参数，无增强、无新损伤生成、无标签修订。</p><p>原配对训练沿用受损图正样本损失与结构负样本损失。加强组额外在原标注坐标加入受损图正监督和参考图负监督，两项权重均为 0.5；因此比较的是监督分配，不是只改负样本权重。</p><p>{criteria}</p><p>只有单张通过才扩为四张；若两组都通过，优先沿用原配对训练。扩样从同一共同初始权重重新训练 2,400 步，每张 600 次。</p></div>
<h2>单张学习过程</h2><img src="report/learning_curves.png" alt="两组召回、精确率、同位置误报与正确区分率随更新次数变化">
{expansion_panel}
<h2>逐张查看预测与修复</h2><div class="panel"><label>训练方式 <select id="method">{options}</select></label><label>素材 <select id="sample">{sample_opts}</select></label><label>阈值 <select id="threshold"><option value="0.50">0.50 · 主结果</option><option value="0.78">0.78 · 补充诊断</option></select></label><div><a id="full" target="_blank"><img id="case" alt="原生像素的参考、受损、标注、检测响应、预测与修复对照"></a></div><p class="tag">点击图可打开原尺寸。阈值 0.78 仅用于说明行为，没有用它重新挑选模型。参考图与真值用于训练和评分；推理只接收当前图像，修复只用预测掩码。</p></div>
<h2>全部数值</h2><p>表格随上方阈值切换。正常区 MSE 衡量预测掩码造成的正常内容改动；即使检测能拟合，Telea 仍可能损坏细节。</p><div class="scroll"><table><thead><tr><th>方法</th><th>素材 / 用途</th><th>精确率</th><th>召回率</th><th>F1</th><th>正常区误报</th><th>参考同位置误报</th><th>参考全图覆盖</th><th>同位置正确区分</th><th>正常区 MSE</th><th>全图 MSE</th></tr></thead><tbody>{"".join(table)}</tbody></table></div>
<h2>证据与边界</h2><p>独立复核已回放 {v["source_composites_replayed"]} 对原始合成素材、重算 {v["segmentation_records"]} 条检测记录、在 CPU 上回放 {v["cpu_forwards"]} 次推理，并逐像素重做 {v["repair_records"]} 条修复。CPU/GPU 最大概率差 {v["cpu_gpu_max_abs_error"]:.8f}，两个固定阈值的像素翻转合计 {v["cpu_gpu_threshold_flips"]}；每个主判定均通过一像素最不利扰动检查，选择结论不变。生产模型未替换。</p><p>标注来自合成损伤的透明度范围，包含磨损与斑点，不等同于人工划痕金标准。单张拟合只回答有限的可学习性问题，不会单独证明真实照片表现或确定唯一根因。</p>
<details><summary>查看固定方案、原始结果和运行记录</summary><p><a href="protocol.json">实验方案</a> · <a href="selection.json">选样依据</a> · <a href="summary.json">全部结果</a> · <a href="verification.json">独立复核</a> · <a href="expansion_decision.json">扩样决定</a> · <a href="repair_records.json">修复记录</a> · <a href="fp_spatial.json">误检距标注的距离（事后诊断）</a> · <a href="timing_review.json">运行时间</a></p><p class="tag">方案 SHA256：{exp.sha(OUT / "protocol.json")}</p></details></main>
<script>const sheets={json.dumps(sheets)};const method=document.getElementById('method'),sample=document.getElementById('sample'),threshold=document.getElementById('threshold');method.value={json.dumps(methods[-1])};function update(){{const path=sheets[method.value+'__'+sample.value+'__'+threshold.value];document.getElementById('case').src=path;document.getElementById('full').href=path;document.querySelectorAll('tr[data-th]').forEach(r=>r.hidden=r.dataset.th!==threshold.value);}}[method,sample,threshold].forEach(s=>s.addEventListener('change',update));update();</script></html>'''
    (OUT / "index.html").write_text(result, encoding="utf-8")
    exp.write(OUT / "report_assets.json", assets)
    # Check every static local link and every selectable image exists.
    import re
    links = re.findall(r'(?:href|src)="([^"]+)"', result)
    for path in set(links) | set(sheets.values()):
        exp.require((OUT / path).is_file(), "Broken report link: "+path)
    exp.write(OUT / "report_checks.json", dict(status="passed", links_checked=len(set(links) | set(sheets.values())),
        asset_count=len(assets), report_sha256=exp.sha(OUT / "index.html"), summary_sha256=exp.sha(OUT / "summary.json")))
    print(dict(report=str(OUT / "index.html"), assets=len(assets), decision=s["decision"]), flush=True)


if __name__ == "__main__":
    preview() if sys.argv[1:] == ["preview"] else main()
