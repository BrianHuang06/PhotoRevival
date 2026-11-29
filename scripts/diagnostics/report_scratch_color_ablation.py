"""Local, inspectable report for the frozen input-color experiment."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/scratch_color_ablation_20261021"
CATS = {"weak": "弱变化", "structure": "复杂正常结构", "thin_proxy": "细长形状", "dark": "暗色变化", "bright": "亮色变化"}
LABELS = {"gray": "灰度", "rgb": "RGB"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    p, d, s, v = (read(OUT / (name + ".json")) for name in ("protocol", "dataset", "summary", "verification"))
    assert v["status"] == "passed" and v["summary_sha256"] == sha(OUT / "summary.json")
    audit = read(OUT / "audit/numeric_audit.json")
    interpretation = read(OUT / "interpretation.json")
    assets = OUT / "report_assets"
    assets.mkdir(exist_ok=True)
    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    pilfont = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    colors = {"gray": "#697789", "rgb": "#087e8b"}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "#f5f7fa",
                         "figure.facecolor": "white", "font.size": 10})
    history = {arm: [read(OUT / arm / f"epoch_{epoch:03d}/scores.json") for epoch in (0, 4, 8, 16, 32, 64, 96)]
               for arm in LABELS}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=150)
    for arm in LABELS:
        for group, style in (("fit", "-"), ("probe", "--")):
            label = LABELS[arm] + (" · 训练" if group == "fit" else " · 观察")
            for ax, values in zip(axes, (
                [r["categories"]["0.50"][group]["weak"]["macro_recall"]*100 for r in history[arm]],
                [r["groups"]["0.50"][group]["normal_fpr"]*100 for r in history[arm]],
                [r["groups"]["0.50"][group]["macro_f1"]*100 for r in history[arm]],
            )):
                ax.plot([r["epoch"] for r in history[arm]], values, style, color=colors[arm], marker="o", markersize=3, label=label)
    for ax, title in zip(axes, ("弱变化组召回率 ↑", "正常区域误检率 ↓", "全部样本平均 F1 ↑")):
        ax.set_title(title, fontproperties=font)
        ax.set_xlabel("训练轮数", fontproperties=font)
        ax.set_ylabel("%")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, prop=font, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(assets / "learning_curves.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=150)
    x = np.arange(len(CATS))
    for ax, group in zip(axes, ("fit", "probe")):
        for i, arm in enumerate(LABELS):
            values = [s["methods"][arm+"_096"]["categories05"][group][cat]["macro_f1"]*100 for cat in CATS]
            ax.bar(x+(i-.5)*.32, values, width=.31, color=colors[arm], label=LABELS[arm])
        ax.set_xticks(x, list(CATS.values()), fontproperties=font)
        ax.set_title("20 个训练裁块" if group == "fit" else "10 个观察裁块", fontproperties=font)
        ax.set_ylabel("F1 (%)")
        ax.set_ylim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, prop=font, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(assets / "category_f1.png")
    plt.close(fig)
    records = read(OUT / "repair_records.json")
    repairs = {(r["method"], r["id"], r["threshold"], r["kind"]): r for r in records}
    all_sheets, cards = [], []
    for row in sorted(d["samples"], key=lambda r: (r["group"] != "fit", list(CATS).index(r["category"]), r["id"])):
        sid = row["id"]
        truth = np.array(Image.open(ROOT / row["paths"]["truth"])) > 0
        for threshold in (.5, .78):
            sheet = Image.new("RGB", (1100, 965), "#f5f7fa")
            draw = ImageDraw.Draw(sheet)
            draw.text((12, 8), f'{sid} · {row["row"]["source_id"]} · 阈值 {threshold:.2f} · 原生 256×256', font=pilfont, fill="#192c3a")
            cells = [
                ("参考图（弱负标签）", Image.open(ROOT / row["paths"]["reference"]).convert("RGB")),
                ("现有受损图", Image.open(ROOT / row["paths"]["damaged"]).convert("RGB")),
                ("原标注", Image.open(ROOT / row["paths"]["truth"]).convert("RGB")),
                ("误差图例", None),
            ]
            metrics = []
            for arm in LABELS:
                item = repairs[arm+"_096", sid, threshold, "damaged"]
                mask = np.array(Image.open(ROOT / item["mask_path"])) > 0
                errors = np.zeros((256, 256, 3), np.uint8)
                errors[truth & mask] = (36, 160, 103)
                errors[truth & ~mask] = (242, 184, 52)
                errors[~truth & mask] = (221, 65, 68)
                ref = repairs[arm+"_096", sid, threshold, "reference"]
                cells += [
                    (LABELS[arm]+" · 预测掩码", Image.open(ROOT / item["mask_path"]).convert("RGB")),
                    (LABELS[arm]+" · 检出 / 漏检 / 误检", Image.fromarray(errors)),
                    (LABELS[arm]+" · 按掩码修复", Image.open(ROOT / item["telea_path"]).convert("RGB")),
                    (LABELS[arm]+" · 参考图上的预测", Image.open(ROOT / ref["mask_path"]).convert("RGB")),
                ]
                score = next(r for r in history[arm][-1]["records"] if r["id"]==sid and r["threshold"]==threshold)
                metrics.append(f'{LABELS[arm]}：召回 {score["recall"]*100:.1f}% / F1 {score["f1"]*100:.1f}% / 误检 {score["normal_fpr"]*100:.2f}% / 正常区修复 MSE {item["normal_mse"]:.2f}')
            for i, (label, picture) in enumerate(cells):
                px, py = 12 + i%4*274, 42 + i//4*292
                draw.text((px, py), label, font=pilfont, fill="#192c3a")
                if picture is not None:
                    sheet.paste(picture, (px, py+23))
                else:
                    for j, (text, color) in enumerate((("绿色：正确检出", "#24a067"), ("黄色：漏检标注损伤", "#f2b834"), ("红色：标注外误检", "#dd4144"))):
                        draw.rectangle((px, py+40+j*42, px+14, py+54+j*42), fill=color)
                        draw.text((px+25, py+37+j*42), text, font=pilfont, fill="#192c3a")
                    draw.text((px, py+184), "参考图可能有原有缺陷。\n图示原生像素，可点开查看。\n修复只接收预测掩码。", font=pilfont, fill="#596c7b")
            for i, line in enumerate(metrics):
                draw.text((12, 922+i*20), line, font=pilfont, fill="#192c3a")
            path = assets / f"{sid}_{threshold:.2f}.png"
            sheet.save(path)
            all_sheets.append(path)
        cards.append(f'''<article class="case" data-group="{row["group"]}" data-category="{row["category"]}">
<h3>{html.escape(sid)} <span>{CATS[row["category"]]} · {"参与训练" if row["group"]=="fit" else "本轮未更新"}</span></h3>
<a class="case-link" href="report_assets/{sid}_0.50.png" target="_blank">
<img loading="lazy" class="case-image" src="report_assets/{sid}_0.50.png" data-sid="{sid}" alt="{html.escape(sid)} 的灰度、RGB 检测与修复对照"></a></article>''')

    def pct(x):
        return f"{x*100:.2f}%"

    def table(threshold):
        key = "fixed05" if threshold == .5 else "fixed078"
        rows = []
        for group, group_label in (("fit", "训练 · 20 裁块"), ("probe", "观察 · 10 裁块")):
            for arm in LABELS:
                result = s["methods"][arm+"_096"]
                m = result[key][group]
                weak = history[arm][-1]["categories"][f"{threshold:.2f}"][group]["weak"]
                repair = result["repair"][f"{threshold:.2f}"][group]["damaged"]
                rows.append(f'''<tr><td>{group_label}</td><td>{LABELS[arm]}</td><td>{pct(weak["macro_recall"])}</td>
<td>{pct(weak["macro_f1"])}</td><td>{pct(m["macro_recall"])}</td><td>{pct(m["pixel_precision"])}</td>
<td>{pct(m["macro_f1"])}</td><td>{pct(m["normal_fpr"])}</td><td>{repair["normal_mse"]:.2f}</td><td>{repair["full_mse"]:.2f}</td></tr>''')
        return '''<div class="table-scroll"><table><thead><tr><th>样本范围</th><th>输入</th><th>弱变化召回 ↑</th><th>弱变化 F1 ↑</th><th>总体召回 ↑</th><th>总体精确率 ↑</th><th>总体 F1 ↑</th><th>正常区误检 ↓</th><th>正常区修复 MSE ↓</th><th>整图修复 MSE ↓</th></tr></thead><tbody>''' + "".join(rows) + "</tbody></table></div>"

    audit_rows, audit_details = [], []
    for row in audit["records"]:
        if row["category"] != "weak":
            continue
        audit_rows.append(f'<tr><td>{row["id"]}</td><td>{row["support"]:,}</td><td>{pct(row["gray_identical"]/row["support"])}</td><td>{pct(row["rgb_identical"]/row["support"])}</td><td>{row["median_abs_gray"]:.0f}</td><td>{row["median_max_rgb"]:.0f}</td></tr>')
        audit_details.append(f'<details><summary>{row["id"]}：原图、标注与差分</summary><a href="audit/{row["id"]}.png" target="_blank"><img loading="lazy" src="audit/{row["id"]}.png" alt="{row["id"]} 标注核查"></a></details>')
    note_list = "".join("<li>"+html.escape(t)+"</li>" for t in interpretation["findings"])
    gates_list = "".join(f'<li class="{"pass" if g["passed"] else "fail"}">{html.escape(k)}：{"通过" if g["passed"] else "未通过"}（变化 {g["value"]:+.6f}）</li>' for k, g in s["decision_gates"].items())
    runtime = {arm: read(OUT / arm / "runtime.json") for arm in LABELS}
    timing = {}
    for arm in LABELS:
        logs = read(OUT / arm / "training_log.json")
        gaps = [dict(step=b["step"], epoch=b["epoch"], seconds=b["seconds"]-a["seconds"])
                for a, b in zip(logs, logs[1:]) if b["seconds"]-a["seconds"] > 60]
        timing[arm] = dict(wall_seconds=runtime[arm]["seconds"], updates=len(logs), long_intervals=gaps,
                           long_interval_total_seconds=sum(g["seconds"] for g in gaps))
    (OUT / "timing_review.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    timing_note = ""
    if timing["rgb"]["long_intervals"]:
        timing_note = (f'RGB 日志包含 {len(timing["rgb"]["long_intervals"])} 段超过一分钟的执行间隔，'
                       f'合计 {timing["rgb"]["long_interval_total_seconds"]/60:.1f} 分钟。'
                       '训练日志无法单独确定间隔原因；实际更新次数和样本顺序仍已逐项核验。此处墙钟耗时不等于显卡计算时间。')
    initialization = read(OUT / "initialization_check.json")
    init_error = max(r["gray_original_max_error"] for r in initialization["records"])
    rgb_init_max = max(r["initial_gray_rgb_max_error"] for r in initialization["records"])
    rgb_init_mean = float(np.mean([r["initial_gray_rgb_mean_error"] for r in initialization["records"]]))
    findings_title = html.escape(interpretation["headline"])
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>划痕检测 · 灰度与 RGB 对照</title>
<style>
:root{{--ink:#173042;--muted:#607584;--line:#dce5eb;--accent:#087e8b}}
*{{box-sizing:border-box}}body{{margin:0;color:var(--ink);background:#f3f6f8;font-family:"Microsoft YaHei",system-ui,sans-serif;line-height:1.7}}
header{{background:#163647;color:white;padding:36px max(24px,calc((100vw - 1240px)/2));}}
header small{{color:#a8d5d8;letter-spacing:.12em}}h1{{font-size:30px;line-height:1.4;margin:10px 0}}header p{{margin:0;color:#cfe0e8}}
main{{max-width:1288px;margin:auto;padding:24px}}section{{background:white;border:1px solid var(--line);border-radius:14px;padding:26px;margin-bottom:22px}}
h2{{font-size:22px;margin:0 0 14px}}h3{{font-size:16px}}p{{margin:8px 0 16px}}a{{color:var(--accent)}}img{{display:block;width:100%;height:auto}}
.summary{{border-left:5px solid var(--accent)}}.badge{{display:inline-block;background:#edf5f6;color:#176d76;border-radius:20px;padding:3px 12px;font-size:13px}}
.muted,.note{{color:var(--muted);font-size:14px}}.note{{padding:12px 16px;background:#f4f7f9;border-radius:8px}}
.table-scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:13px;white-space:nowrap}}th,td{{text-align:right;padding:11px;border-bottom:1px solid var(--line)}}th{{background:#edf3f6;color:#415b6c}}td:first-child,th:first-child{{text-align:left}}tr:nth-child(2n){{background:#f8fafb}}
details{{border-top:1px solid var(--line);padding:12px 0}}summary{{cursor:pointer;color:var(--accent)}}details img{{margin-top:14px}}
.controls{{display:flex;gap:16px;flex-wrap:wrap;background:#edf3f6;padding:14px;border-radius:8px;margin-bottom:16px}}
select{{font:inherit;padding:5px 9px;border:1px solid #b7cbd5;border-radius:6px;background:white;color:var(--ink)}}
.case{{margin-top:26px;padding-top:8px;border-top:1px solid var(--line)}}.case h3 span{{font-size:13px;color:var(--muted);font-weight:400}}
.case[hidden]{{display:none}}li{{margin:9px 0}}.pass{{color:#24734f}}.fail{{color:#9b572b}}
code{{overflow-wrap:anywhere;white-space:normal;font-size:12px}}footer{{font-size:13px;color:var(--muted);padding:0 12px 36px}}
@media(max-width:650px){{main{{padding:12px}}section{{padding:17px}}h1{{font-size:25px}}header{{padding:25px 20px}}}}
</style></head><body>
<header><small>PHOTOREVIVAL · 2026-10-21</small><h1>划痕检测：灰度与 RGB 对照</h1><p>原生像素 · 固定训练条件 · 检测 → 预测掩码 → 修复</p></header>
<main><section class="summary"><span class="badge">小样本诊断 · 未替换正式检测器</span>
<h2 style="margin-top:14px">{findings_title}</h2><ul>{note_list}</ul>
<p><strong>建议下一步：</strong>{html.escape(interpretation["next_step"])}</p>
<p class="note">观察组只表示本轮没有用于更新权重。其来源曾被起点模型训练使用，且此前已查看，因此不是新的盲测。训练组改善也不能直接证明真实照片上的泛化能力。</p></section>
<section><h2>固定第 96 轮 · 主阈值 0.50</h2>{table(.5)}
<p class="muted">召回和 F1 为逐裁块平均；精确率、正常区误检率为合并像素统计。MSE 为相对配对参考图的逐裁块均值，越低越好。弱变化组只有 4 个训练裁块、2 个观察裁块。</p>
<details><summary>查看预先固定的辅助阈值 0.78</summary>{table(.78)}<p class="muted">辅助结果仅作解释；不根据它事后改阈值或替换主结论。</p></details></section>
<section><h2>训练过程中发生了什么</h2><img src="report_assets/learning_curves.png" alt="固定阈值下灰度与 RGB 的弱变化召回、正常区域误检和总体 F1 曲线">
<img src="report_assets/category_f1.png" alt="各损伤分组在训练与观察样本上的 F1"></section>
<section><h2>先核查标注，再开展训练</h2>
<p>30 个裁块的来源、位置、原始标注和透明度均已逐像素核验；按保存的颜色与透明度重新计算，与现有受损像素完全一致。六个弱变化裁块也已逐张目视核查。没有删除样本、修改标签或改变损伤。</p>
<div class="table-scroll"><table><thead><tr><th>样本</th><th>标注像素</th><th>灰度无变化</th><th>RGB 无变化</th><th>灰度变化中位数</th><th>最大 RGB 通道变化中位数</th></tr></thead><tbody>{"".join(audit_rows)}</tbody></table></div>
<p class="note">“无变化”按保存的 8 位像素计算，不等于整个划痕不可辨认。标注表示合成损伤支持区，包含磨损和颗粒；并非人工逐像素划痕金标准。参考图也可能含原有缺陷。</p>
{"".join(audit_details)}</section>
<section id="cases"><h2>逐张检查检测与修复</h2><p class="muted">绿色为检出，黄色为漏检，红色为标注外误检。点击图片可按原始尺寸查看。</p>
<div class="controls"><label>样本 <select id="group"><option value="all">全部 30 个</option><option value="fit">训练 20 个</option><option value="probe">观察 10 个</option></select></label>
<label>类别 <select id="category"><option value="all">全部类别</option>{"".join(f'<option value="{k}">{label}</option>' for k,label in CATS.items())}</select></label>
<label>阈值 <select id="threshold"><option value="0.50">0.50 · 主比较</option><option value="0.78">0.78 · 辅助比较</option></select></label><span id="count"></span></div>
{"".join(cards)}</section>
<section><h2>实验条件与复核</h2>
<p>两组使用同样的三通道 U-Net、初始权重、20 个固定原生 256×256 训练裁块、样本顺序、配对结构负样本和训练损失。灰度组将 PIL 灰度图复制为三个通道；RGB 组使用原始颜色。两组输入均归一化到 [-1, 1]，只改变输入信息。</p>
<p>两组均完成 96 轮、1,920 次更新；每轮次、学习率和冻结层完全一致。全程保留先检测、再按预测掩码执行 Telea 半径 3 修复的流程。灰度 / RGB 记录墙钟耗时分别为 {runtime["gray"]["seconds"]/60:.1f} / {runtime["rgb"]["seconds"]/60:.1f} 分钟。{timing_note}</p>
<p class="note">为保持参数数量一致，灰度对照重新训练，不能直接复用上一轮单通道模型的训练成绩。首层权重按 0.299 / 0.587 / 0.114 展开；灰度起点与原模型响应最大差 {init_error:.2g}。RGB 保留未取整的亮度，因此两种输入的起点响应并非完全相同：平均绝对差 {rgb_init_mean:.6f}，最大差 {rgb_init_max:.6f}。本轮未单独区分颜色与亮度取整的影响；单次随机种子和 CUDA 算子的数值不确定性也仍是限制。</p>
<p>独立复算核对 {v["checked_segmentation_records"]:,} 条检测记录、{v["independent_cpu_forwards"]} 次 CPU 前向推理、{v["checked_repair_records"]} 条修复记录。掩码外像素保持不变。CPU/GPU 最大响应差 {v["cpu_gpu_max_absolute_error"]:.2g}，容差内阈值翻转 {v["threshold_flips_within_tolerance"]} 个像素。</p>
<details><summary>预先固定的后续研究筛选条件：{"通过" if s["passes_investigation_screen"] else "未全部通过"}</summary>
<p>主阈值下，弱变化训练组召回和 F1 各提高至少 5 个百分点；弱变化观察组及总体指标不下降；两组正常区域误检、参考图响应和正常区修复误差不增加；观察组整图修复误差不增加。这些条件只筛选后续研究方向，不代表可以部署。</p><ul>{gates_list}</ul></details>
<details><summary>可复查的原始记录</summary><p>
<a href="audit/numeric_audit.json">标注像素核查</a> · <a href="audit/visual_review.json">训练前目视核查</a> · <a href="visual_review.json">结果目视核查</a> ·
<a href="protocol.json">冻结实验条件</a> · <a href="initialization_check.json">初始化核验</a> ·
<a href="summary.json">汇总指标</a> · <a href="verification.json">独立核验</a> ·
<a href="repair_records.json">逐图修复指标</a> · <a href="contrast_records.json">对比度分组召回</a> · <a href="timing_review.json">执行时间记录</a></p>
<p>实验协议 SHA-256：<code>{sha(OUT / "protocol.json")}</code></p></details></section>
<footer>本页仅使用既有配对素材；无新增损伤。保留原实验、正式模型与原始素材。</footer></main>
<script>
const group=document.getElementById('group'), category=document.getElementById('category'), threshold=document.getElementById('threshold');
function update(){{
let count=0;
document.querySelectorAll('.case').forEach(card=>{{
card.hidden=(group.value!=='all'&&card.dataset.group!==group.value)||(category.value!=='all'&&card.dataset.category!==category.value);
if(!card.hidden)count++;
const img=card.querySelector('.case-image'), path='report_assets/'+img.dataset.sid+'_'+threshold.value+'.png';
img.src=path;card.querySelector('.case-link').href=path;
}});
document.getElementById('count').textContent=count+' 个裁块';
}}
[group,category,threshold].forEach(el=>el.addEventListener('change',update));update();
</script></body></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    linked = set(re.findall(r'(?:href|src)="([^"]+)"', page))
    for link in linked:
        if not link.startswith(("#", "http")):
            assert (OUT / link).is_file(), link
    all_assets = [assets / "learning_curves.png", assets / "category_f1.png"] + all_sheets
    manifest = dict(report_sha256=sha(OUT / "index.html"), summary_sha256=sha(OUT / "summary.json"),
        verification_sha256=sha(OUT / "verification.json"), source_sha256=sha(Path(__file__)),
        interpretation_sha256=sha(OUT / "interpretation.json"), visual_review_sha256=sha(OUT / "visual_review.json"),
        timing_review_sha256=sha(OUT / "timing_review.json"), checked_local_links=len(linked),
        assets={str(path.relative_to(OUT)).replace("\\", "/"): sha(path) for path in all_assets})
    (OUT / "report_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(report=str(OUT / "index.html"), assets=len(all_assets), checked_local_links=len(linked))), flush=True)


if __name__ == "__main__":
    main()
