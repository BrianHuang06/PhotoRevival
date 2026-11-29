"""Evidence report for the two fixed difficult-crop fitting runs."""
from __future__ import annotations

import html
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.diagnostics import scratch_hard_single_fit as exp

OUT = exp.OUT


def pct(value):
    return "—" if value is None else f"{value*100:.2f}%"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    p, d = exp.check()
    s, v = exp.read(OUT / "summary.json"), exp.read(OUT / "verification.json")
    exp.require(v["status"] == "passed" and v["summary_sha256"] == exp.sha(OUT / "summary.json"), "Verify first")
    arrays = exp.base.load_samples(d)
    repairs = {(r["method"], r["id"], r["threshold"], r["kind"]): r for r in exp.read(OUT / "repair_records.json")}
    scores = {(method, r["id"], r["threshold"]): r for method, endpoint in s["endpoints"].items() for r in endpoint["records"]}
    folder = OUT / "report"
    folder.mkdir(exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    heading = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    sheets, assets, probabilities = {}, {}, {}
    for method in s["endpoints"]:
        name, step = method.rsplit("_", 1)
        with np.load(exp.response_path(name, int(step), p)) as source:
            probabilities[method] = {key: source[key] for key in source.files}
    for target in p["targets"]:
        for step in (600, 1200):
            method = f"{target}_{step:04d}"
            for sid, data in arrays.items():
                truth = data["truth"] > 0
                for th in p["thresholds"]:
                    masks = {m: probabilities[m][sid+"__damaged"] >= th for m in ("joint_2400", method)}
                    errors = {}
                    for m, pred in masks.items():
                        error = np.zeros((256, 256, 3), np.uint8)
                        error[pred&truth] = (40, 190, 125)
                        error[pred&~truth] = (245, 95, 65)
                        error[~pred&truth] = (75, 145, 255)
                        errors[m] = error
                    change = np.minimum(abs(data["damaged"].astype(np.int16)-data["reference"].astype(np.int16))*16, 255).astype(np.uint8)
                    cells = [("参考图", data["reference"]), ("现有受损图", data["damaged"]), ("原正标签（未改动）", data["truth"]),
                        ("RGB 差绝对值 ×16（仅诊断）", change), ("四张联合预测 · 每张 600 次", masks["joint_2400"].astype(np.uint8)*255),
                        (f"单张预测 · {step} 次", masks[method].astype(np.uint8)*255), ("联合：绿检出 / 红误检 / 蓝漏检", errors["joint_2400"]),
                        ("单张：绿检出 / 红误检 / 蓝漏检", errors[method])]
                    for m, title in (("joint_2400", "四张联合"), (method, "单张拟合")):
                        cells.append((title+" → Telea", np.array(Image.open(ROOT / repairs[(m, sid, th, "damaged")]["telea_path"]))))
                    for m, title in (("joint_2400", "四张联合"), (method, "单张拟合")):
                        cells.append((title+" · 参考图预测", (probabilities[m][sid+"__reference"] >= th).astype(np.uint8)*255))
                    sheet = Image.new("RGB", (1100, 978), "#f3f6fa")
                    draw = ImageDraw.Draw(sheet)
                    draw.text((12, 8), f"模型只训练于 {target} · 当前查看 {sid} · 阈值 {th:.2f}", font=heading, fill="#183449")
                    for i, (label, value) in enumerate(cells):
                        x, y = 12+(i%4)*274, 44+(i//4)*286
                        draw.text((x, y), label, font=font, fill="#183449")
                        sheet.paste(Image.fromarray(value).convert("RGB"), (x, y+24))
                    a, b = scores[("joint_2400", sid, th)], scores[(method, sid, th)]
                    ra, rb = repairs[("joint_2400", sid, th, "damaged")], repairs[(method, sid, th, "damaged")]
                    draw.text((12, 913), f'联合 → 单张：精确率 {pct(a["precision"])} → {pct(b["precision"])}  |  召回 {pct(a["recall"])} → {pct(b["recall"])}  |  内边缘召回 {pct(a["inner_recall"])} → {pct(b["inner_recall"])}', font=font, fill="#183449")
                    draw.text((12, 942), f'正常区修复 MSE {ra["normal_mse"]:.4f} → {rb["normal_mse"]:.4f}  |  整图 MSE {ra["full_mse"]:.4f} → {rb["full_mse"]:.4f}  |  图块均为原生 256 × 256', font=font, fill="#183449")
                    path = folder / f"{target}_{step:04d}__{sid}_{th:.2f}.png"
                    sheet.save(path)
                    sheets[f"{target}__{step}__{sid}__{th:.2f}"] = path.relative_to(OUT).as_posix()
                    assets[exp.rel(path)] = exp.sha(path)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), constrained_layout=True)
    for i, target in enumerate(p["targets"]):
        history = [next(r for r in exp.read(OUT / target / f"step_{step:04d}/scores.json")["records"] if r["id"] == target and r["threshold"] == .5) for step in p["checks"]]
        joint = scores[("joint_2400", target, .5)]
        for j, (keys, title) in enumerate(((("precision", "recall", "f1"), "检出与边界精度"), (("normal_fpr", "reference_at_support"), "正常内容误报"), (("band_fp",), "标注外 3 px 误检像素"))):
            ax = axes[i, j]
            for key, color in zip(keys, ("#087f83", "#ba6639", "#65758d")):
                label = dict(precision="精确率", recall="召回率", f1="F1", normal_fpr="正常区误报率", reference_at_support="参考同位置误报", band_fp="误检像素")[key]
                scale = 1 if key == "band_fp" else 100
                ax.plot(p["checks"], [r[key]*scale for r in history], "o-", color=color, label=label, markersize=4)
                ax.scatter([600], [joint[key]*scale], marker="x", s=70, color=color)
            ax.set_title(target+" · "+title)
            ax.set_xlabel("该单张接受的更新次数")
            ax.grid(alpha=.15)
            if j == 0:
                ax.set_ylim(-3, 104)
                ax.axhline(90, color="#9caab7", linestyle=":", linewidth=1)
            if j != 2:
                ax.set_ylabel("%")
            ax.legend(fontsize=9)
    fig.suptitle("单张固定训练曲线 · × 为归档四张联合结果（每张 600 次，合计 2,400 次）", fontsize=14)
    path = folder / "learning_curves.png"
    fig.savefig(path, dpi=150, facecolor="#f3f6fa")
    plt.close(fig)
    assets[exp.rel(path)] = exp.sha(path)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), constrained_layout=True)
    labels = ["RGB 差 0", "RGB 差 1", "RGB 差 2–4", "RGB 差 ≥5"]
    x = np.arange(4)
    for ax, target in zip(axes, p["targets"]):
        for offset, method, label, color in ((-.25, "joint_2400", "联合 600 次/张", "#6b7d90"), (0, f"{target}_0600", "单张 600 次", "#b9813e"), (.25, f"{target}_1200", "单张 1,200 次", "#087f83")):
            r = scores[(method, target, .5)]
            ax.bar(x+offset, [100*r["visibility"][key]["recall"] if r["visibility"][key]["recall"] is not None else 0 for key in p["visibility_bins"]], .24, color=color, label=label)
        counts = [scores[("joint_2400", target, .5)]["visibility"][k]["pixels"] for k in p["visibility_bins"]]
        ax.set_xticks(x, [f"{label}\n{n} 像素" for label, n in zip(labels, counts)])
        ax.set_ylim(0, 110)
        ax.set_ylabel("原标签像素召回率（%）")
        ax.set_title(target)
        ax.legend(fontsize=8, loc="upper center", ncol=3, framealpha=.95)
        ax.grid(axis="y", alpha=.15)
    fig.suptitle("原标签全部保留 · 按 RGB 最大通道变化分组，仅用于解释结果", fontsize=14)
    path = folder / "visibility_recall.png"
    fig.savefig(path, dpi=150, facecolor="#f3f6fa")
    plt.close(fig)
    assets[exp.rel(path)] = exp.sha(path)
    build_html(p, d, s, v, scores, repairs, sheets, assets)


def build_html(p, d, s, v, scores, repairs, sheets, assets):
    narrative = exp.read(OUT / "interpretation.json")
    cards, mainrows, allrows, gates, secondary = [], [], [], [], []
    for target in p["targets"]:
        end = scores[(f"{target}_1200", target, .5)]
        cards.append(f'<article><small>{target} · 单张 1,200 次</small><strong>{pct(end["precision"])}</strong><p>精确率 · 召回 {pct(end["recall"])} · F1 {pct(end["f1"])}</p><p>800 / 1,200 次持续达标：{"通过" if s["targets_passed"][target] else "未通过"}</p></article>')
        for method, label in (("joint_2400", "四张联合 · 每张 600 次"), (f"{target}_0600", "单张 · 600 次"), (f"{target}_1200", "单张 · 1,200 次")):
            r, rp = scores[(method, target, .5)], repairs[(method, target, .5, "damaged")]
            mainrows.append(f'<tr><td>{target}</td><td>{label}</td>'+"".join(f'<td>{pct(r[k])}</td>' for k in ("precision", "recall", "f1", "inner_recall", "normal_fpr", "reference_at_support"))+f'<td>{r["band_fp"]}</td><td>{rp["normal_mse"]:.4f}</td><td>{rp["full_mse"]:.4f}</td></tr>')
        for step in p["decision_steps"]:
            r = next(r for r in exp.read(OUT / target / f"step_{step:04d}/scores.json")["records"] if r["id"] == target and r["threshold"] == .5)
            gates.append(f'<tr><td>{target}</td><td>{step}</td>'+"".join(f'<td>{pct(r[k])}</td>' for k in ("precision", "recall", "f1", "normal_fpr", "reference_coverage", "reference_at_support"))+f'<td>{"通过" if r["criteria_passed"] else "未通过"}</td></tr>')
            q = next(r for r in exp.read(OUT / target / f"step_{step:04d}/scores.json")["records"] if r["id"] == target and r["threshold"] == .78)
            secondary.append(f'<tr><td>{target}</td><td>{step}</td>'+"".join(f'<td>{pct(q[k])}</td>' for k in ("precision", "recall", "f1", "normal_fpr", "reference_coverage", "reference_at_support"))+f'<td>{"满足数值门槛" if q["criteria_passed"] else "未满足"}</td></tr>')
        for step in (600, 1200):
            method = f"{target}_{step:04d}"
            for row in d["samples"]:
                sid = row["id"]
                for th in p["thresholds"]:
                    r, rp = scores[(method, sid, th)], repairs[(method, sid, th, "damaged")]
                    allrows.append(f'<tr data-target="{target}" data-step="{step}" data-th="{th:.2f}"><td>{sid}<small>{"本模型训练" if sid == target else "本模型仅观察"}</small></td>'+"".join(f'<td>{pct(r[k])}</td>' for k in ("precision", "recall", "f1", "normal_fpr", "reference_at_support", "reference_coverage"))+f'<td>{rp["normal_mse"]:.4f}</td><td>{rp["full_mse"]:.4f}</td><td>{rp["input_mse"]:.4f}</td></tr>')
    target_options = "".join(f'<option value="{t}">{t}</option>' for t in p["targets"])
    sample_options = "".join(f'<option value="{r["id"]}">{r["id"]} · {html.escape(r["row"]["source_id"])}</option>' for r in d["samples"])
    findings = "".join('<p>'+html.escape(t)+'</p>' for t in narrative["findings"])
    timing = []
    for target in p["targets"]:
        runtime, logs = exp.read(OUT / target / "runtime.json"), exp.read(OUT / target / "training_log.json")
        gaps = [b["seconds"]-a["seconds"] for a, b in zip(logs, logs[1:])]
        timing.append(dict(target=target, updates=1200, seconds=runtime["seconds"], max_interval_seconds=max(gaps), long_intervals_gt60=sum(x>60 for x in gaps)))
    exp.write(OUT / "timing_review.json", timing)
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>两张困难素材单张拟合</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fa;color:#193046;font:16px/1.7 "Microsoft YaHei",sans-serif}}main{{max-width:1380px;margin:auto;padding:32px}}h1{{font-size:34px;line-height:1.35}}h2{{font-size:23px;margin:36px 0 12px}}p{{max-width:1100px}}.tag,small{{color:#5a7184;font-size:13px}}small{{display:block}}.cards{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}}article,.panel{{background:white;border:1px solid #dce5ed;border-radius:12px;padding:20px}}article strong{{display:block;font-size:36px;margin:8px 0}}article p{{font-size:14px}}.note{{background:#fff3de;border-radius:9px;padding:16px 20px}}img{{max-width:100%;height:auto}}.scroll{{overflow:auto;background:white;border-radius:10px}}table{{border-collapse:collapse;min-width:1180px;width:100%;font-size:13px}}th,td{{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #e1e8ef}}th{{background:#e7eef5}}td:first-child,td:nth-child(2){{text-align:left}}a{{color:#2266a8}}label{{display:inline-block;margin:8px 18px 12px 0}}select{{padding:8px;border:1px solid #b6c8d8;background:white;border-radius:6px}}details{{margin:18px 0}}@media(max-width:850px){{main{{padding:16px}}.cards{{grid-template-columns:1fr}}h1{{font-size:27px}}}}</style>
<main><div class="tag">PhotoRevival · 2026-10-21 · 原生 256 × 256 · 图像 → 检测 → 预测掩码 → 修复</div><h1>{html.escape(narrative['headline'])}</h1>{findings}<div class="cards">{''.join(cards)}</div>
<p class="note">这是两张刻意选出的困难训练裁片的可学习性诊断。每个模型只更新一张受损图及其参考图，不代表它能处理任意照片。其余五张仅观察，而且全部曾进入初始模型的历史训练池，不能称为新盲测。生产模型未替换。</p>
<h2>本轮固定条件</h2><div class="panel"><p>沿用同一个三通道 U-Net、共同初始权重、原生 RGB 输入、原标签、配对正负监督与标注外三像素负监督（权重 0.5）。BN 参数与统计冻结，其余参数训练；AdamW 学习率 0.0001、无权重衰减、梯度裁剪 1、FP32、无增强。两个模型各固定 1,200 次更新；初始预测与归档模型逐像素一致。</p><p>固定阈值 0.50 作主判断，0.78 仅补充。每张必须在第 800 和 1,200 次都达到：精确率 / 召回率 / F1 ≥90%，正常区误报 ≤0.5%，参考全图覆盖 ≤0.1%，参考同位置误报 ≤1%。不按中途结果改预算、挑检查点、改标签或调阈值。</p><p>第 600 次时目标素材的更新次数与上轮四张联合训练相同，但总优化步骤分别为 600 和 2,400，训练上下文也不同。该参照不能单独证明“样本冲突”。第 1,200 次则是前次每张预算的两倍，仍不能用有限预算失败证明模型能力上限。</p></div>
<h2>目标素材的完整对照</h2><div class="scroll"><table><thead><tr><th>素材</th><th>训练方式</th><th>精确率</th><th>召回率</th><th>F1</th><th>内边缘召回</th><th>正常区误报</th><th>参考同位置误报</th><th>边界误检数</th><th>正常区修复 MSE</th><th>整图修复 MSE</th></tr></thead><tbody>{''.join(mainrows)}</tbody></table></div>
<h2>两次固定判定</h2><div class="scroll"><table><thead><tr><th>素材</th><th>更新次数</th><th>精确率</th><th>召回率</th><th>F1</th><th>正常区误报</th><th>参考全图覆盖</th><th>参考同位置误报</th><th>完整判断</th></tr></thead><tbody>{''.join(gates)}</tbody></table></div>
<h2>预设辅助阈值 0.78</h2><p>同一组权重的补充结果，用于区分边界响应与固定阈值的影响。保留两个检查点，包括未满足条件的结果；不以此改写主阈值 0.50 的判定，也不据此部署新阈值。</p><div class="scroll"><table><thead><tr><th>素材</th><th>更新次数</th><th>精确率</th><th>召回率</th><th>F1</th><th>正常区误报</th><th>参考全图覆盖</th><th>参考同位置误报</th><th>补充检查</th></tr></thead><tbody>{''.join(secondary)}</tbody></table></div>
<h2>学习过程</h2><img src="report/learning_curves.png" alt="两张单张拟合的检出精度、参考误报、边界误检变化曲线">
<h2>极弱变化像素是否学会</h2><img src="report/visibility_recall.png" alt="按最大 RGB 通道差分组的标签像素召回率"><p>分组使用受损图与参考图的 RGB 最大通道绝对差，只用于诊断，不作为检测器输入。01 有 106 个原标注像素完全无 RGB 变化，03 只有 1 个。所有标签均保留；03 的零变化组只有一个像素，百分比很不稳定。标签来自合成透明度范围，含斑点和磨损，并非人工纯划痕金标准。</p>
<h2>检测后的修复结果</h2><p>{html.escape(narrative['repair'])}</p><p>修复始终使用检测器预测掩码 → Telea 半径 3 → 仅在预测范围内写回。MSE 对参考图计算，采用 8 位 RGB，越低越好；参考图也不保证原本完全没有缺陷。检测拟合是否通过与修复是否改善分别报告。</p>
<h2>逐图查看</h2><div class="panel"><label>单张模型训练目标 <select id="target">{target_options}</select></label><label>更新次数 <select id="step"><option value="1200">1,200 · 最终</option><option value="600">600 · 曝光次数参照</option></select></label><label>查看素材 <select id="sample">{sample_options}</select></label><label>阈值 <select id="threshold"><option value="0.50">0.50 · 主结果</option><option value="0.78">0.78 · 补充</option></select></label><a id="full" target="_blank"><img id="case" alt="原生参考图、受损图、标签、两种预测、误差分布和预测掩码修复"></a><p class="tag">点击打开原尺寸。绿色为检出，红色为误检，蓝色为漏检；差分图只是诊断视图，未输入检测器。更换训练目标时默认显示相应目标素材，也可手动查看其余观察图。</p></div>
<h2>当前单张模型在六张图上的表现</h2><p>表格随训练目标、更新次数和阈值切换。其余五张没有参与该单张模型的本轮更新；观察结果不用于停训或选择权重。</p><div class="scroll"><table><thead><tr><th>素材 / 本模型用途</th><th>精确率</th><th>召回率</th><th>F1</th><th>正常区误报</th><th>参考同位置误报</th><th>参考全图覆盖</th><th>正常区修复 MSE</th><th>整图修复 MSE</th><th>受损输入 MSE</th></tr></thead><tbody>{''.join(allrows)}</tbody></table></div>
<h2>复核与下一步</h2><p>独立回放 {v['source_composites_replayed']} 对源合成，重算 {v['segmentation_records']} 条检测记录和 {v['visibility_bin_records']} 个变化分组，CPU 回放 {v['cpu_forwards']} 次推理，逐像素重做 {v['repair_records']} 条修复及 {v['repair_pngs']} 张保存 PNG。CPU/GPU 最大概率差 {v['cpu_gpu_max_abs_error']:.8f}，固定阈值共 {v['cpu_gpu_threshold_flips']} 个翻转像素；所有检测和修复的最终判定一致。</p><p>{html.escape(narrative['next'])}</p><p class="tag">本地对照图已目视检查。浏览器本地文件访问受既有安全限制，未实测浏览器渲染和交互；链接、图片资源与脚本另做静态检查。</p>
<details><summary>固定方案与可核查证据</summary><p><a href="protocol.json">冻结方案</a> · <a href="selection.json">选样与像素核查</a> · <a href="summary.json">完整结果</a> · <a href="verification.json">独立复核</a> · <a href="repair_records.json">修复记录</a> · <a href="timing_review.json">训练时间</a> · <a href="interpretation.json">结论记录</a></p><p class="tag">方案 SHA256：{exp.sha(OUT / 'protocol.json')}</p></details></main>
<script>const sheets={json.dumps(sheets)};const target=document.getElementById('target'),step=document.getElementById('step'),sample=document.getElementById('sample'),threshold=document.getElementById('threshold');function update(){{const path=sheets[target.value+'__'+step.value+'__'+sample.value+'__'+threshold.value];document.getElementById('case').src=path;document.getElementById('full').href=path;document.querySelectorAll('tr[data-target]').forEach(r=>r.hidden=r.dataset.target!==target.value||r.dataset.step!==step.value||r.dataset.th!==threshold.value);}}target.addEventListener('change',()=>{{sample.value=target.value;update();}});[step,sample,threshold].forEach(el=>el.addEventListener('change',update));update();</script></html>'''
    (OUT / "index.html").write_text(document, encoding="utf-8")
    exp.write(OUT / "report_assets.json", assets)
    links = set(re.findall(r'(?:href|src)="([^"]+)"', document)) | set(sheets.values())
    for path in links:
        exp.require((OUT / path).is_file(), "Broken local link: "+path)
    (OUT / "report/interaction.js").write_text(re.search(r"<script>(.*?)</script>", document, re.S).group(1), encoding="utf-8")
    exp.write(OUT / "report_checks.json", dict(status="static_links_passed", links_checked=len(links), assets=len(assets),
        report_sha256=exp.sha(OUT / "index.html"), summary_sha256=exp.sha(OUT / "summary.json"), browser_rendering_tested=False))
    print(dict(report=str(OUT / "index.html"), assets=len(assets), links=len(links)), flush=True)


if __name__ == "__main__":
    main()
