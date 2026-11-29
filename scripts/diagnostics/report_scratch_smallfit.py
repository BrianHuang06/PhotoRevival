"""Native comparison sheets and local report for the detector fit diagnostic."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/scratch_smallfit_20261020"
LABELS = {"initial": "起点检测器", "damage_only": "仅破损图训练", "paired_structure": "保留配对负样本"}
CATS = {"dark": "暗色变化", "bright": "亮色变化", "weak": "弱变化",
        "thin_proxy": "细长形状", "structure": "复杂正常结构"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def percent(value):
    return f"{value*100:.2f}%"


def main():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    p, dataset, summary = (read(OUT / (name+".json")) for name in ("protocol", "dataset", "summary"))
    verify = read(OUT / "verification.json")
    assert verify["status"] == "passed" and verify["summary_sha256"] == sha(OUT / "summary.json")
    methods = ("initial", "damage_only", "paired_structure")
    scores, curves = {}, {}
    for method in methods:
        if method == "initial":
            scores[method] = read(OUT / "initial/scores.json")
        else:
            runtime = read(OUT / method / "runtime.json")
            curves[method] = [read(OUT / "initial/scores.json")] + [
                read(OUT / method / f"epoch_{e:03d}/scores.json") for e in runtime["assessments"]]
            scores[method] = curves[method][-1]
    assets = OUT / "report_assets"
    assets.mkdir(exist_ok=True)
    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.facecolor": "#f5f7fb", "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), dpi=150)
    colors = {"damage_only": "#2383a5", "paired_structure": "#b65a23"}
    for ax, metric, title in zip(axes, ("macro_f1", "macro_recall"), ("F1：训练样本与观察样本", "召回：训练样本与观察样本")):
        for method, history in curves.items():
            for group, style in (("fit", "-"), ("probe", "--")):
                ax.plot([s["epoch"] for s in history], [s["groups"]["0.50"][group][metric]*100 for s in history],
                        style, color=colors[method], marker="o", markersize=3,
                        label=LABELS[method]+(" · 训练" if group == "fit" else " · 观察"))
        ax.set_ylim(0, 100)
        ax.set_xlabel("完整遍历这 20 个样本的轮数", fontproperties=font)
        ax.set_ylabel("%")
        ax.set_title(title, fontproperties=font)
        ax.grid(alpha=.18)
        ax.legend(prop=font, fontsize=8)
    fig.tight_layout()
    fig.savefig(assets / "learning_curves.png")
    plt.close(fig)
    category_rows = []
    for group in ("fit", "probe"):
        for category in CATS:
            for method in methods:
                rows = [r for r in scores[method]["records"] if r["group"] == group and r["category"] == category and r["threshold"] == .5]
                category_rows.append(dict(group=group, category=category, method=method,
                    recall=statistics.mean(r["recall"] for r in rows),
                    f1=statistics.mean(r["f1"] for r in rows),
                    precision=sum(r["tp"] for r in rows)/max(1, sum(r["tp"]+r["fp"] for r in rows))))
    observability = []
    for row in dataset["samples"]:
        reference = np.array(Image.open(ROOT / row["paths"]["reference"]).convert("RGB"))
        damaged = np.array(Image.open(ROOT / row["paths"]["damaged"]).convert("RGB"))
        support = np.array(Image.open(ROOT / row["paths"]["truth"])) > 0
        gray_delta = (np.array(Image.fromarray(damaged).convert("L"), np.int16)
                      - np.array(Image.fromarray(reference).convert("L"), np.int16))
        rgb_delta = damaged.astype(np.int16)-reference.astype(np.int16)
        observability.append(dict(id=row["id"], group=row["group"], category=row["category"],
            support=int(support.sum()), gray_identical_inside_support=int((support & (gray_delta == 0)).sum()),
            weak_inside_support=int((support & (abs(gray_delta) < 3)).sum()),
            rgb_identical_inside_support=int((support & np.all(rgb_delta == 0, axis=2)).sum()),
            whole_gray_input_identical=bool(np.all(gray_delta == 0)),
            median_abs_gray_change=float(np.median(abs(gray_delta[support]))),
            median_max_rgb_change=float(np.median(np.max(abs(rgb_delta[support]), axis=1)))))
    (OUT / "observability.json").write_text(json.dumps(observability, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    x = np.arange(len(CATS))
    for ax, group in zip(axes, ("fit", "probe")):
        for i, method in enumerate(methods):
            values = [next(r["f1"] for r in category_rows if r["group"] == group and r["category"] == c and r["method"] == method) for c in CATS]
            ax.bar(x+(i-1)*.25, np.array(values)*100, width=.24, label=LABELS[method],
                   color={"initial": "#aab4c2", **colors}[method])
        ax.set_ylim(0, 100)
        ax.set_ylabel("F1 (%)")
        ax.set_xticks(x, list(CATS.values()), fontproperties=font, fontsize=9)
        ax.set_title("参与训练的 20 个裁块" if group == "fit" else "本轮未更新的 10 个裁块", fontproperties=font)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, prop=font, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(assets / "category_f1.png")
    plt.close(fig)
    repairs = read(OUT / "repair_records.json")
    lookup = {(r["method"], r["id"], r["threshold"], r["kind"]): r for r in repairs}
    pilfont = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    sheets = []
    for row in dataset["samples"]:
        for threshold in (.5, .78):
            sheet = Image.new("RGB", (1084, 930), "#f4f7fb")
            draw = ImageDraw.Draw(sheet)
            draw.text((12, 8), f'{row["id"]} · {row["row"]["source_id"]} · threshold {threshold:.2f} · native 256 crop', font=pilfont, fill="#162534")
            truth = np.array(Image.open(ROOT / row["paths"]["truth"])) > 0
            paired_mask = np.array(Image.open(ROOT / lookup["paired_structure", row["id"], threshold, "damaged"]["mask_path"])) > 0
            error = np.zeros((256, 256, 3), np.uint8)
            error[truth & paired_mask] = (45, 168, 100)
            error[truth & ~paired_mask] = (244, 187, 48)
            error[~truth & paired_mask] = (219, 62, 65)
            cells = [
                ("参考图（弱负标签）", ROOT / row["paths"]["reference"]),
                ("受损输入", ROOT / row["paths"]["damaged"]),
                ("保存的损伤标签", ROOT / row["paths"]["truth"]),
                ("负样本组：绿=检出 黄=漏检 红=误检", Image.fromarray(error)),
            ]
            cells += [(LABELS[m]+" · 检测", ROOT / lookup[m, row["id"], threshold, "damaged"]["mask_path"]) for m in methods]
            cells += [("负样本组 · 参考图响应", ROOT / lookup["paired_structure", row["id"], threshold, "reference"]["mask_path"])]
            cells += [(LABELS[m]+" · Telea", ROOT / lookup[m, row["id"], threshold, "damaged"]["telea_path"]) for m in methods]
            cells += [("负样本组 · 参考图修复后", ROOT / lookup["paired_structure", row["id"], threshold, "reference"]["telea_path"])]
            for i, (label, source) in enumerate(cells):
                left, top = 12+(i % 4)*268, 40+(i // 4)*294
                draw.text((left, top), label, font=pilfont, fill="#162534")
                image = source if isinstance(source, Image.Image) else Image.open(source)
                sheet.paste(image.convert("RGB"), (left, top+26))
            path = assets / f'{row["id"]}_{threshold:.2f}.png'
            sheet.save(path)
            sheets.append(dict(id=row["id"], threshold=threshold, path=path.relative_to(OUT).as_posix()))
    (OUT / "category_summary.json").write_text(json.dumps(category_rows, indent=2), encoding="utf-8")
    build_page(p, dataset, summary, verify, scores, category_rows, lookup, sheets)


def build_page(p, dataset, summary, verify, scores, category_rows, lookup, sheets):
    page = []
    page.append("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>划痕检测 · 小样本拟合诊断</title><style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#17283c;font:16px/1.75 "Microsoft YaHei",sans-serif}
main{max-width:1200px;margin:auto;padding:36px 24px}h1{font-size:32px;margin:0 0 16px}h2{font-size:23px;margin-top:36px}h3{font-size:18px}
.card{background:white;border:1px solid #dce3ec;border-radius:14px;padding:22px;margin:18px 0}.note{border-left:4px solid #b65a23;padding:12px 18px;background:#fff6ee}
.small{font-size:14px;color:#546578}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #e2e7ee}
th{background:#edf2f7}.scroll{overflow:auto}img{max-width:100%;height:auto}a{color:#126e96}select{padding:9px;border:1px solid #acbbca;border-radius:6px;margin:6px}
.case{background:white;border:1px solid #dce3ec;border-radius:12px;margin:20px 0;padding:18px}.case img{display:block;margin:auto}
summary{cursor:pointer;font-weight:bold}code{word-break:break-all;font-size:12px}button{cursor:pointer;padding:8px 16px}
</style><main>""")
    page.append("<h1>检测器能不能学会现有素材里的划痕？</h1><p>固定流程：照片 → 检测掩码 → Telea 修复。本次只诊断检测器的拟合能力。</p>")
    fit0 = summary["methods"]["initial"]["fixed05"]["fit"]
    fits = [summary["methods"][m]["fixed05"]["fit"] for m in ("damage_only", "paired_structure")]
    passed = [LABELS[m] for m in ("damage_only", "paired_structure") if summary["methods"][m]["fit_criterion_met"]]
    title = "达到预设的小样本拟合标准" if passed else "有学习收益，但未达到全部小样本拟合标准"
    page.append(f'<div class="card"><h2 style="margin-top:0">{title}</h2><p>训练集平均召回从 {percent(fit0["macro_recall"])} 变为 {percent(fits[0]["macro_recall"])}（仅破损图）与 {percent(fits[1]["macro_recall"])}（配对负样本）。详细结果按类别、误检和修复效果分别列出。</p>')
    page.append('<p class="note">这是刻意反复训练同一批样本的诊断。训练成绩不能作为新照片效果；观察组也曾出现在起点模型的历史训练中，只能观察本轮更新的迁移与退化。</p></div>')
    interpretation = OUT / "interpretation.json"
    if interpretation.exists():
        notes = read(interpretation)
        page.append('<div class="card"><h2 style="margin-top:0">诊断结论与下一步</h2>')
        for line in notes["findings"]:
            page.append("<p>"+html.escape(line)+"</p>")
        page.append("<p><strong>下一步：</strong>"+html.escape(notes["next_step"])+"</p></div>")
    page.append('<h2>固定阈值 0.50 的检测结果</h2><p class="small">所有方法使用同一阈值；这里只比较同一组裁块，不能与之前整图实验的百分比直接比较。精确率合并像素计算；召回和 F1 按样本平均。</p>')
    for group, label in (("fit", "参与训练：20 个来源，各一个裁块"), ("probe", "本轮未更新：10 个其他来源，各一个裁块")):
        page.append(f'<div class="card"><h3>{label}</h3><div class="scroll"><table><tr><th>方法</th><th>轮数</th><th>精确率</th><th>召回率</th><th>F1</th><th>正常像素误检</th><th>参考图响应面积</th></tr>')
        for method, result in summary["methods"].items():
            r = result["fixed05"][group]
            page.append(f'<tr><td>{LABELS[method]}</td><td>{result["epoch"]}</td>'+''.join(f'<td>{percent(r[k])}</td>' for k in ("pixel_precision", "macro_recall", "macro_f1", "normal_fpr", "reference_coverage"))+'</tr>')
        page.append("</table></div></div>")
    page.append('<h2>学习曲线与损伤类型</h2><p>实线为反复训练的样本，虚线为本轮未更新的样本。明暗、弱变化和细长形状均是数据诊断分组，不能解释为人工标注的划痕类别。</p><img src="report_assets/learning_curves.png" alt="学习曲线"><img src="report_assets/category_f1.png" alt="按类别的 F1">')
    page.append('<details class="card"><summary>弱变化样本：输入里有多少可见信号？</summary><p>当前 U-Net 读取灰度图。下面统计标签内像素在灰度转换后的变化；“灰度不变”只描述单个像素，周围仍可能提供线索，不能据此证明整段划痕不可检测。</p><div class="scroll"><table><tr><th>训练样本</th><th>灰度变化小于 3</th><th>灰度完全不变</th><th>灰度变化中位数</th><th>RGB 最大通道变化中位数</th></tr>')
    for r in read(OUT / "observability.json"):
        if r["group"] == "fit" and r["category"] == "weak":
            page.append(f'<tr><td>{r["id"]}</td><td>{percent(r["weak_inside_support"]/r["support"])}</td><td>{percent(r["gray_identical_inside_support"]/r["support"])}</td><td>{r["median_abs_gray_change"]:.1f}</td><td>{r["median_max_rgb_change"]:.1f}</td></tr>')
    page.append('</table></div></details>')
    page.append('<h2>继续沿用检测后修复的结果</h2><p class="small">每张图都只使用该检测器预测的掩码；没有把真实掩码或配对参考图传给检测器。MSE 越低越好。参考图并非无瑕疵金标准，相关指标表示对参考内容的保留。</p><div class="scroll"><table><tr><th>分组</th><th>方法</th><th>输入误差</th><th>修复后整图</th><th>损伤区</th><th>正常区</th><th>参考图误改</th></tr>')
    for group in ("fit", "probe"):
        for method, result in summary["methods"].items():
            r = result["repair"][group]["damaged"]
            page.append(f'<tr><td>{"训练" if group=="fit" else "观察"}</td><td>{LABELS[method]}</td>'+''.join(f'<td>{r[k]:.3f}</td>' for k in ("input_mse", "full_mse", "masked_mse", "normal_mse"))+f'<td>{result["repair"][group]["reference"]["full_mse"]:.3f}</td></tr>')
    page.append("</table></div>")
    page.append('<h2>全部样本对照</h2><p>每张图包含原始配对、真实支持区域、三种检测结果及其 Telea 修复。绿色表示检出，黄色表示漏检，红色表示误检。点击图片查看原尺寸。</p><label>样本<select id="group"><option value="">全部</option><option value="fit">参与训练</option><option value="probe">本轮未更新</option></select></label><label>分组<select id="category"><option value="">全部</option>')
    for key, value in CATS.items():
        page.append(f'<option value="{key}">{value}</option>')
    page.append('</select></label><label>阈值<select id="threshold"><option value="0.50">0.50（主要诊断）</option><option value="0.78">0.78（固定辅助对照）</option></select></label><span id="count"></span>')
    for row in dataset["samples"]:
        page.append(f'<article class="case" data-group="{row["group"]}" data-category="{row["category"]}"><h3>{html.escape(row["id"])} · {html.escape(row["row"]["source_id"])}</h3><p class="small">{CATS[row["category"]]}；{row["row"]["level"]}；原图裁切位置 {row["bbox"]}。')
        for method in ("damage_only", "paired_structure"):
            r = next(r for r in scores[method]["records"] if r["id"] == row["id"] and r["threshold"] == .5)
            page.append(f'{LABELS[method]}：召回 {percent(r["recall"])}，F1 {percent(r["f1"])}。')
        page.append("</p>")
        for threshold in (.5, .78):
            path = f'report_assets/{row["id"]}_{threshold:.2f}.png'
            page.append(f'<a class="comparison" data-threshold="{threshold:.2f}" href="{path}" target="_blank" {"hidden" if threshold==.78 else ""}><img loading="lazy" src="{path}" alt="{html.escape(row["id"])} 对照"></a>')
        page.append("</article>")
    page.append('<details class="card"><summary>实验设置、预设标准与复核</summary>')
    page.append(f'<p>初始权重为上一轮全层微调 U-Net 的最终权重。20 个训练裁块与 10 个观察裁块均来自原训练池、来源互不重叠。256×256 原生裁切，无缩放、无增强。两组使用相同顺序、随机种子和初始权重；学习率 1e-4、权重衰减为 0、全部非 BatchNorm 参数训练。</p><p>最多 96 轮，每轮 20 次更新。预设标准：阈值 0.50 下精确率、平均召回、平均 F1 均至少 90%，且至少 80% 样本 F1 达到 0.85；连续两次预定检查达标才提前结束。观察组不参与停止或选型。</p>')
    page.append(f'<p>独立复核：{verify["checked_segmentation_records"]} 条检测评分、{verify["independent_forward_replays"]} 次独立 CPU 推理、{verify["checked_repair_records"]} 条修复记录全部通过。CPU/GPU 最大响应差 {verify["cpu_gpu_max_absolute_error"]:.8f}；容差内阈值翻转像素计数 {verify["cpu_gpu_threshold_flips_within_tolerance"]}。</p>')
    page.append('<p>限制：标签是既有合成纹理的支持区域，含线、点和磨损；参考图可能自带旧损伤。裁切保留像素尺度，但改变上下文与边界。单种子、小样本结果不证明真实照片泛化。模型未导出为生产配置。</p>')
    for filename, label in (("protocol.json", "冻结协议"), ("dataset.json", "样本与来源"),
                            ("summary.json", "完整结果"), ("verification.json", "独立复核"),
                            ("preparation/visual_review.json", "训练前视觉审查"),
                            ("visual_review.json", "结果视觉检查")):
        page.append(f'<p><a href="{filename}">{label}</a></p>')
    page.append(f'<p>协议 SHA-256：<code>{sha(OUT / "protocol.json")}</code></p></details>')
    page.append("""<script>
const controls=['group','category','threshold'].map(x=>document.getElementById(x));
function filter(){let n=0;const[g,c,t]=controls.map(x=>x.value);
document.querySelectorAll('.case').forEach(el=>{el.hidden=(g&&el.dataset.group!==g)||(c&&el.dataset.category!==c);if(!el.hidden)n++;
el.querySelectorAll('.comparison').forEach(x=>x.hidden=x.dataset.threshold!==t)});
document.getElementById('count').textContent=`显示 ${n} / 30 个样本`;}
controls.forEach(x=>x.addEventListener('change',filter));filter();
</script></main></html>""")
    document = "\n".join(page)
    (OUT / "index.html").write_text(document, encoding="utf-8")
    links = re.findall(r'(?:src|href)="([^"]+)"', document)
    for link in links:
        assert (OUT / link).is_file(), "Broken report reference: " + link
    manifest = dict(status="built", summary_sha256=sha(OUT / "summary.json"),
                    index_sha256=sha(OUT / "index.html"), checked_local_links=len(links),
                    verification_sha256=sha(OUT / "verification.json"),
                    interpretation_sha256=sha(OUT / "interpretation.json"),
                    visual_review_sha256=sha(OUT / "visual_review.json"),
                    report_script_sha256=sha(Path(__file__)),
                    assets={p.relative_to(OUT).as_posix(): sha(p) for p in assets_in_report()},
                    result_sheets=sheets)
    (OUT / "report_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(status="built", links=len(links), sheets=len(sheets), report=str(OUT / "index.html"))))


def assets_in_report():
    return sorted((OUT / "report_assets").glob("*.png"))


if __name__ == "__main__":
    main()
