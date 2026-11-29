"""Inspectable Chinese report for the fixed-epoch source-pixel crop comparison."""
from __future__ import annotations
import html
import os
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.evaluation import evaluate_original_pixel_crops as ev

exp, OUT = ev.exp, ev.OUT
STYLE = """body{font-family:system-ui,'Microsoft Yahei',sans-serif;background:#101821;color:#e6edf4;margin:0 auto;max-width:1450px;padding:28px;line-height:1.65}a{color:#91ceff}h1{font-size:30px}h2{margin-top:35px}p{max-width:1100px}.note{padding:16px;background:#1c2d3d;border-left:4px solid #eeb65c}table{border-collapse:collapse;width:100%;margin:18px 0}td,th{border:1px solid #3b4c5c;padding:10px;text-align:right}th:first-child,td:first-child{text-align:left}img{max-width:100%;height:auto;border:1px solid #3b4c5c}details{margin:18px 0}code{overflow-wrap:anywhere}small{color:#c0cbd7}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:16px}@media(max-width:700px){body{padding:14px}table{font-size:12px}td,th{padding:4px}.gallery{display:block}}"""


def link(path, base=OUT):
    return quote(os.path.relpath(path, base).replace("\\", "/"), safe="/._-")


def doc(title, body):
    return f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{STYLE}</style><body><h1>{html.escape(title)}</h1>{body}</body></html>'


def table(results):
    rows = []
    for arm in exp.ARMS:
        r = results[arm]
        m = r["metrics"]
        repair = r["repairs"]["all"]
        rows.append(f'<tr><td>{ev.NAMES[arm]}</td><td>{r["threshold"]}</td><td>{m["fragments"]["rates"]["precision"]:.2%}</td><td>{m["fragments"]["source_macro_recall"]:.2%}</td><td>{m["legacy"]["rates"]["precision"]:.2%}</td><td>{m["legacy"]["source_macro_recall"]:.2%}</td><td>{m["rates"]["normal_fpr"]:.4%}</td><td>{m["control_area"]:.4%}</td><td>{repair["whole_mse"]:.4f}</td><td>{repair["normal_mse"]:.4f}</td></tr>')
    return '<div style="overflow:auto"><table><tr><th>训练底图</th><th>阈值</th><th>短划痕精确率</th><th>短划痕来源平均召回</th><th>长划痕精确率</th><th>长划痕来源平均召回</th><th>弱正常区误检率</th><th>对照选区比例</th><th>整图Telea误差↓</th><th>弱正常区误差↓</th></tr>' + ''.join(rows) + '</table></div>'


def examples(p):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    manifest = []
    for domain, split in (("native_confirmation", p["evaluation"]["confirmation"]), ("scaled_confirmation", p["scaled_evaluation"]["confirmation"])):
        groups = ("thin_bright", "weak_dark", "broken_bright", "broken_dark", "faint_bright", "faint_dark") if domain == "native_confirmation" else ("faint_bright", "faint_dark")
        first = split[0]["source_id"]
        for group in groups:
            row = next(r for r in split if r["source_id"] == first and r["group"] == group)
            image = exp.rgb(row["files"]["input"]["path"])
            truth = exp.gray(row["files"]["truth"]["path"])
            board = Image.new("RGB", (4 * 256, 2 * 286), (22, 29, 38))
            draw = ImageDraw.Draw(board)
            for j, suffix in enumerate(("mask", "repair")):
                panels = [("输入", image), ("精确注入位置", ev.overlay(image, truth, (40, 230, 100)))]
                for arm in exp.ARMS:
                    folder = OUT / arm / domain / "outputs" / row["id"]
                    panel = ev.overlay(image, exp.gray(folder / "mask.png")) if suffix == "mask" else exp.rgb(folder / "repair.png")
                    panels.append((ev.NAMES[arm] + (" 检测" if j == 0 else " Telea"), panel))
                for i, (title, array) in enumerate(panels):
                    x, y = i * 256, j * 286
                    draw.text((x + 4, y + 4), title, font=font, fill="white")
                    board.paste(Image.fromarray(array[128:384, 128:384]), (x, y + 30))
            path = OUT / "examples" / f"{domain}_{group}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            board.save(path)
            manifest.append({"domain": domain, "group": group, "id": row["id"], "source_id": row["source_id"], "box": [128, 128, 384, 384], "path": str(path), "sha256": exp.sha(path), "selection": "first protocol source; fixed groups; centered256pixels, no output-based selection"})
    exp.write(OUT / "examples/manifest.json", manifest)
    return manifest


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    history = exp.read(OUT / "original512/learning_curve.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axes[0].plot([r["epoch"] for r in history], [r["loss"] for r in history], marker=".")
    axes[0].set(title="Native crop training loss", xlabel="Epoch (fixed stop at20)", ylabel="Mean loss")
    axes[1].plot([r["epoch"] for r in history], [r["metrics"]["fragments"]["source_macro_recall"] if r["eligible"] else np.nan for r in history], marker=".", label="Native dev, eligible thresholds")
    baseline = exp.read(OUT / "scaled512/selection.json")
    if baseline["eligible"]:
        axes[1].axhline(baseline["metrics"]["fragments"]["source_macro_recall"], color="#f28936", linestyle="--", label="Scaled endpoint20 on native dev")
    axes[1].set(title="Development diagnostics (no epoch selection)", xlabel="Epoch", ylabel="Short source-macro recall", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(OUT / "learning_curves.png", dpi=145)
    plt.close(fig)


def report():
    p = exp.check()
    result = exp.read(OUT / "confirmation.json")["domains"]
    native = result["native_confirmation"]
    comp = native["comparison"]
    examples_ = examples(p)
    plot()
    rows = exp.read(OUT / "real_review/records.json")
    observations_path = OUT / "real_review/observations.json"
    observations = exp.read(observations_path) if observations_path.exists() else {"summary": "视觉复核尚未完成，不能据此判定真实提升。", "by_id": {}}
    real_body = '<p><a href="../index.html">返回实验总览</a>。全部7张原始导出文件，未缩小输入；每张展示相同的两组检测器及固定Telea结果。红色为模型预测选区。覆盖面积不是准确率。</p><p class="note">' + html.escape(observations["summary"]) + '</p>'
    for row in rows:
        folder = OUT / "real_review" / row["id"]
        real_body += f'<h2>{html.escape(row["id"])} · {row["shape"][1]}×{row["shape"][0]}</h2><p>' + html.escape(observations.get("by_id", {}).get(row["id"], "待视觉复核")) + '</p>'
        real_body += '<p>' + '；'.join(f'{ev.NAMES[a]}选区 {row["methods"][a]["coverage"]:.4%}' for a in exp.ARMS) + '</p>'
        real_body += f'<a href="{link(folder / "contact.png", OUT / "real_review")}"><img loading="lazy" src="{link(folder / "contact.png", OUT / "real_review")}" alt="全图检测与修复对照"></a>'
        for name, title in (("native_center.png", "中心384原始像素"), ("native_detail.png", "固定划痕密集区域")):
            if (folder / name).exists():
                real_body += f'<details open><summary>{title}（图像未插值，可点击放大）</summary><a href="{link(folder / name, OUT / "real_review")}"><img loading="lazy" src="{link(folder / name, OUT / "real_review")}" alt="{title}"></a></details>'
        real_body += '<p>' + ' · '.join(f'<a href="{link(folder / f"{a}_{s}.png", OUT / "real_review")}">{ev.NAMES[a]} {t}</a>' for a in exp.ARMS for s, t in (("mask", "原尺寸掩膜"), ("repair", "原尺寸修复"))) + '</p>'
    (OUT / "real_review/index.html").write_text(doc("原图裁块实验：7张真实照片", real_body), encoding="utf-8")
    decision = "通过本轮预设合成门槛" if comp["all_synthetic_gates_passed"] else "未通过本轮预设合成门槛"
    body = f'<p class="note"><strong>原图裁块方案{decision}。</strong>短划痕来源平均召回变化 {comp["mean_differences"][0] * 100:+.2f} 个百分点，54个来源中 {comp["source_recall_wins"]} 个提高。两组均固定第20轮，3449569参数；默认检测器未更改。</p>'
    body += '<h2>原始像素验证（主对照）</h2><p>54个历史确认来源，每个12类注入和1张未额外注入对照，共702张。阈值只在另12个来源的156张原图裁块上选择，之后冻结。精确率按有效像素合并，召回按来源平均，二者统计粒度不同。真实原有损伤可能被记为误检，参考图不是无损真值。</p>'
    body += table(native["arms"])
    body += '<p>预设门槛：短划痕精确率≥90%、长划痕≥95%；弱正常区误检≤0.2%、对照选区≤0.1%；短划痕召回至少增加3个百分点、长划痕下降≤1个百分点；整图及弱正常区Telea误差均不增加。</p><ul>'
    translations = {"development_eligible": "开发集约束通过", "fragment_precision90": "短划痕精确率90%", "legacy_precision95": "长划痕精确率95%", "normal_fp_budget": "弱正常区误检预算", "control_budget": "对照选区预算", "fragment_recall_gain3points": "短划痕召回增加3个百分点", "legacy_recall_drop_at_most1point": "长划痕召回下降不超过1个百分点", "whole_Telea_mse_no_worse": "整图Telea误差不增加", "normal_Telea_mse_no_worse": "弱正常区误差不增加"}
    body += ''.join(f'<li>{translations[k]}：{"通过" if v else "未通过"}</li>' for k, v in comp["gate_clauses"].items()) + '</ul>'
    ci = comp["conditional_source_bootstrap95"][0]
    body += f'<p>来源重采样的条件95%区间：短划痕召回变化 [{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}] 个百分点。该区间不包含训练随机种子、阈值选择等不确定性。</p>'
    body += '<details><summary>同一权重的更高精确率阈值（开发集要求两类≥95%，确认前冻结）</summary><table><tr><th>组别</th><th>阈值</th><th>开发集合格</th><th>确认短划痕精确率</th><th>确认短划痕来源召回</th></tr>'
    for a in exp.ARMS:
        r = native["arms"][a]["precision95"]
        body += f'<tr><td>{ev.NAMES[a]}</td><td>{r["threshold"]}</td><td>{r["eligible_on_development"]}</td><td>{r["metrics"]["fragments"]["rates"]["precision"]:.2%}</td><td>{r["metrics"]["fragments"]["source_macro_recall"]:.2%}</td></tr>'
    body += '</table></details><h2>历史缩小底图验证（迁移检查）</h2><p>仍使用上面的原图开发集阈值，未在这组输入上另行调节。与上一轮报告的最佳轮次和阈值不同，不能把数值直接当作上一轮结果的复现。</p>' + table(result["scaled_confirmation"]["arms"])
    body += '<h2>真实照片</h2><p>' + html.escape(observations["summary"]) + '</p><p><a href="real_review/index.html">查看全部7张原尺寸输入、自动检测和Telea修复</a></p>'
    body += '<h2>控制条件与数据追踪</h2><p>571训练 /12开发 /54确认，按来源和内容组隔离；637个旧底图均可逐像素重建，新裁块均与原始导出对应区域一致。原图先按EXIF确定方向，再在旧中心方形范围内直接截取中心512像素，不经过缩放。旧方案使用整个中心方形缩小到512，因此照片视野不同，这不是严格只改变像素分辨率的因果对照。</p><p>两组使用完全相同的初始化、11420次更新、输入顺序、旋转翻转、注入种子、正常对照比例、优化器和损失。缩小底图组复用上一轮“忽略冲突”第20轮权重（并非最佳第19轮）；原图组从同一初始权重重新训练。局部忽略区按原图坐标映射，新增可见注入仍作为正样本。未使用上一轮无效的外观模板。</p>'
    body += '<p>这轮只有1个随机种子、固定20轮，未宣称训练收敛。确认来源已在历史实验中看过；合成标签只准确表示新注入像素，不能替代真实划痕完整标注。7张真实照片仅作定性复核，不参与选择。修复始终只读模型掩膜，使用Telea半径3，掩膜外像素保持原样。</p>'
    body += '<p><a href="protocol.json">冻结方案</a> · <a href="sources.json">637来源与坐标</a> · <a href="preflight.json">复用前检查</a> · <a href="frozen_selections.json">冻结权重与阈值</a> · <a href="confirmation.json">完整结果</a> · <a href="verification.json">验证记录</a></p>'
    body += '<details><summary>训练底图及忽略区预览（原像素512）</summary>' + ''.join(f'<p>{html.escape(r["source_id"])}</p><img loading="lazy" src="{link(r["path"])}" alt="缩小与直接裁块对比">' for r in exp.read(OUT / "previews/manifest.json")) + '</details>'
    body += '<h2>训练曲线</h2><p>曲线仅作诊断，不用于选取较早轮次；主结果统一使用第20轮。未满足精确率/误检约束的轮次不画召回点。</p><img src="learning_curves.png" alt="训练损失与开发集诊断">'
    body += '<h2>固定合成例图</h2><p>每个域固定使用清单首个来源及预先指定类别，展示中心256×256原像素，不按结果挑图。绿色是新注入真值，红色是预测。</p>'
    body += ''.join(f'<details open><summary>{r["domain"]} / {r["group"]}</summary><img loading="lazy" src="{link(r["path"])}" alt="固定合成例图"></details>' for r in examples_)
    (OUT / "index.html").write_text(doc("原始像素裁块：检测与固定Telea对照", body), encoding="utf-8")
    print("Reports generated; 8fixed synthetic boards,7original real photos", flush=True)


if __name__ == "__main__":
    report()
