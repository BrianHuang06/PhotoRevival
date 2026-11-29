"""Real sparse-supervision trial report, native contact sheets and final checks."""
from __future__ import annotations
import argparse
import html
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image
from scripts.evaluation import evaluate_real_segformer_original_loss as ev

exp, OUT = ev.exp, ev.OUT
STYLE = "body{font-family:system-ui,'Microsoft Yahei',sans-serif;background:#101821;color:#e6edf4;max-width:1450px;margin:auto;padding:28px;line-height:1.7}a{color:#91ceff}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;margin:15px 0}td,th{padding:9px;border:1px solid #405163;text-align:right}td:first-child,th:first-child{text-align:left}.note{padding:16px;background:#1c2d3d;border-left:4px solid #eeb65c}details{margin:20px 0}small{color:#b9c6d2}code{overflow-wrap:anywhere}@media(max-width:700px){body{padding:12px}td,th{padding:3px;font-size:12px}}"


def document(title, body):
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + html.escape(title) + '</title><style>' + STYLE + '</style><body><h1>' + html.escape(title) + '</h1>' + body + '</body></html>'


def boards(p):
    manifest = []
    for row in p["evaluation"]["confirmation"]:
        image = exp.rgb(row["image"])
        arrays = {}
        folder = OUT / "real_confirmation" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder / "input.png")
        for arm in exp.ARMS:
            d = OUT / arm / "real_confirmation/outputs" / row["id"]
            arrays[arm] = {"overlay": ev.overlay(image, exp.gray(d / "mask.png")), "repair": exp.rgb(d / "repair.png")}
        ev.board(folder, "contact.png", image, arrays, (0, 0, 512, 512), True)
        label = exp.gray(row["label"])
        ys, xs = np.where(label == 1)
        cx, cy = (round((xs.min() + xs.max()) / 2), round((ys.min() + ys.max()) / 2)) if len(xs) else (256, 256)
        left, top = max(0, min(256, cx - 128)), max(0, min(256, cy - 128))
        box = (left, top, left + 256, top + 256)
        ev.board(folder, "native_detail.png", image, arrays, box)
        manifest.append({"id": row["id"], "path": str(folder / "native_detail.png"), "sha256": exp.sha(folder / "native_detail.png"),
                         "box": list(box), "selection": "all6confirmationsources;256detailcenteredonprespecifiedlabelbbox, normalonlycasesfixedcenter; not selected by prediction"})
    exp.write(OUT / "real_confirmation/boards.json", manifest)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for arm in ("synthetic", "mixed_real"):
        logs = exp.read(OUT / arm / "training_log.json")
        # Loss magnitudes differ with the changed data distribution; not a quality ranking.
        blocks = [logs[i:i + 100] for i in range(0, len(logs), 100)]
        axes[0].plot([b[-1]["trial_epoch"] + b[-1]["index"] / 571 - 1 for b in blocks], [np.mean([r["loss"] for r in b]) for b in blocks], label=arm)
    result = exp.read(OUT / "confirmation.json")["arms"]
    names = list(exp.ARMS)
    x = np.arange(3)
    axes[1].bar(x - .17, [result[a]["real"]["metrics"]["core_source_macro_recall"] for a in names], .34, label="Real confirmation core recall")
    axes[1].bar(x + .17, [result[a]["real"]["fixed05"]["core_source_macro_recall"] for a in names], .34, label="Same fixed threshold 0.5")
    axes[0].set(title="Training diagnostics", xlabel="Epoch", ylabel="Mean training loss")
    axes[1].set(title="Only 3 positive confirmation sources", xticks=x, xticklabels=names, ylabel="Marked core source-macro recall", ylim=(0, 1))
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=7)
    fig.savefig(OUT / "comparison.png", dpi=145)
    plt.close(fig)


def report():
    p = exp.check()
    results = exp.read(OUT / "confirmation.json")
    frozen = exp.read(OUT / "frozen_selections.json")
    boards(p)
    plot()
    observations = exp.read(OUT / "observations.json") if (OUT / "observations.json").exists() else {"summary": "结果尚待目视复核。", "by_id": {}, "real7": {}}
    comparison = results["comparison"]
    body = '<p><a href="../index.html">前置：4个真实来源的小样本拟合诊断</a> · <a href="../mixed_trial/index.html">保留的类别平衡损失试验</a></p><p class="note"><strong>沿用原有损失的补充对照；预设数值综合门槛：' + ('通过' if comparison["numeric_gates_passed"] else '未通过') + '。</strong>' + html.escape(observations["summary"]) + '</p>'
    body += '<p>上一轮类别平衡损失下，纯合成组本身也严重过检。本轮只把B/C共同损失恢复为原图20轮训练使用的BCE正类权重3加0.5Dice，正常对照只用BCE；未知像素仍排除。初始化、样本、标签、更新、替换位置和学习率与上一轮相同。确认来源已在上一轮看过，本补充对照不能称新的盲测。</p>'
    body += '<p>小样本阶段已证明275个已标划痕核心能被记住，但仍出现未标衣领误选。这里检验加入这4个真实来源后，是否改善另外6个来源的已标划痕检出并控制结构误选。确认有3个正来源、723个正核心像素；助手标注不是独立人工真值，不能报告全图精确率或完整划痕召回。</p>'
    body += '<h2>来源隔离的真实确认</h2><p>三组只在另6个调参来源选择阈值，要求每张已标正常误选≤0.5%、整裁块选区≤10%，再最大化有正标签来源的平均核心检出。由于一处枯草/划痕争议被降为未知，调参实际只有2个正来源、191个正像素；阈值迁移存在较大不确定性，确认后未重调。</p>'
    body += '<table><tr><th>方案</th><th>阈值</th><th>调参合格</th><th>已标核心来源平均检出</th><th>已标核心像素检出</th><th>已标正常误选</th><th>最差单来源误选</th><th>最大裁块选区</th></tr>'
    for arm in exp.ARMS:
        r = results["arms"][arm]["real"]["metrics"]
        body += f'<tr><td>{ev.NAMES[arm]}</td><td>{frozen[arm]["threshold"]}</td><td>{frozen[arm]["eligible"]}</td><td>{r["core_source_macro_recall"]:.2%}</td><td>{r["core_pixel_recall"]:.2%}</td><td>{r["marked_normal_fpr"]:.4%}</td><td>{r["worst_source_normal_fpr"]:.4%}</td><td>{r["max_crop_coverage"]:.2%}</td></tr>'
    body += '</table><details><summary>相同固定阈值0.5的补充对照</summary><table><tr><th>方案</th><th>已标核心来源平均检出</th><th>已标正常误选</th><th>最差单来源误选</th></tr>'
    for arm in exp.ARMS:
        r = results["arms"][arm]["real"]["fixed05"]
        body += f'<tr><td>{ev.NAMES[arm]}</td><td>{r["core_source_macro_recall"]:.2%}</td><td>{r["marked_normal_fpr"]:.4%}</td><td>{r["worst_source_normal_fpr"]:.4%}</td></tr>'
    body += '</table></details><h2>逐条判断：C相对B</h2><ul>'
    translations = {"calibration_eligible": "调参工作点合格", "real_core_source_recall_gain5points": "真实核心来源召回增加至少5个百分点", "every_real_normal_source_budget": "每个真实确认来源正常误选≤0.5%", "real_crop_anti_flooding": "每个确认裁块选区≤10%", "synthetic_fragment_recall_drop_at_most2points": "合成短碎来源召回下降不超过2个百分点", "synthetic_normal_repair_mse_no_increase": "合成参考正常区Telea误差不增加"}
    body += ''.join(f'<li>{translations[k]}：{"通过" if value else "未通过"}</li>' for k, value in comparison["clauses"].items()) + '</ul>'
    body += '<h2>原图裁块合成能力保留检查</h2><p>相同54来源702张历史合成输入；直接使用上面冻结的真实调参阈值，没有另选合成工作点。参考照片可能含原有破损，非注入区域只是弱正常。</p><table><tr><th>方案</th><th>短碎精确率</th><th>短碎来源召回</th><th>长线来源召回</th><th>整图Telea误差↓</th><th>弱正常区误差↓</th></tr>'
    for arm in exp.ARMS:
        r = results["arms"][arm]["synthetic"]
        body += f'<tr><td>{ev.NAMES[arm]}</td><td>{r["metrics"]["fragments"]["rates"]["precision"]:.2%}</td><td>{r["metrics"]["fragments"]["source_macro_recall"]:.2%}</td><td>{r["metrics"]["legacy"]["source_macro_recall"]:.2%}</td><td>{r["repairs"]["all"]["whole_mse"]:.4f}</td><td>{r["repairs"]["all"]["normal_mse"]:.4f}</td></tr>'
    body += '</table><h2>全部6个确认来源的预测与固定Telea</h2><p>红色为自动预测；裁块原像素不缩放用于推理。局部展示按预定标记位置居中，与预测好坏无关。无干净真实原件，不报告真实全参考修复误差。</p>'
    for row in p["evaluation"]["confirmation"]:
        body += f'<h3>{row["id"]} · 正核心{row["positive_pixels"]} / 正常{row["normal_pixels"]}像素</h3><p>{html.escape(observations.get("by_id", {}).get(row["id"], "待目视复核"))}</p>'
        body += f'<img loading="lazy" src="real_confirmation/{row["id"]}/contact.png" alt="四栏原图检测与修复"><details open><summary>256×256原像素局部</summary><a href="real_confirmation/{row["id"]}/native_detail.png"><img loading="lazy" src="real_confirmation/{row["id"]}/native_detail.png" alt="原像素局部"></a></details>'
        body += '<details><summary>逐来源已标区检出与误选</summary><table><tr><th>方案</th><th>已标核心检出</th><th>已标正常误选</th><th>全裁块选区</th></tr>'
        for arm in exp.ARMS:
            r = next(r for r in results["arms"][arm]["real"]["records"] if r["id"] == row["id"])["thresholds"][str(frozen[arm]["threshold"])]
            body += f'<tr><td>{ev.NAMES[arm]}</td><td>{r["tp"]}/{r["positive_pixels"]}</td><td>{r["fp_on_marked_normal"]}/{r["normal_pixels"]}</td><td>{r["whole_crop_coverage"]:.2%}</td></tr>'
        body += '</table></details>'
    body += '<h2>7张历史真实原图</h2><p>全部保持原始导出尺寸，512滑窗推理，与4个真实训练来源无重合；仍是历史看过的照片，仅定性展示。</p><p><a href="real7/index.html">打开全部7张完整照片及原像素细节</a></p>'
    body += '<h2>固定条件与解释范围</h2><p>A不更新；B/C均从相同原图训练第20轮权重开始，各4轮2284次更新、571次正常对照。C按固定哈希替换577个训练位置，其中R04/R09/R16正例148/142/147次，R19正常例140次，保持总更新和正负任务角色。没有使用小样本拟合后的权重。其余同一原生512RGB、旋转翻转、优化器、学习率计划和原有BCE(pos3)+0.5Dice，未知不作为负例。</p>'
    body += '<p>这是仅4个真实训练来源、单种子和固定4轮的有限预算试验。稀疏核心并非完整边界，未标正常结构仍可能误选。来源历史上已被查看，6个留出来源只是本轮训练隔离，不能称完全盲测；小样本拟合成功不能替代来源泛化。B对A含继续训练及新学习率日程，真实监督作用主要以C对B判断。默认检测器不变。</p>'
    body += '<img src="comparison.png" alt="训练诊断与真实确认指标"><p>训练损失因数据分布不同，不作为质量排名。</p><p><a href="protocol.json">冻结协议</a> · <a href="frozen_selections.json">冻结权重与阈值</a> · <a href="confirmation.json">全部结果</a> · <a href="data_verification.json">数据回放</a> · <a href="output_verification.json">输出回放</a> · <a href="verification.json">最终检查</a></p>'
    (OUT / "index.html").write_text(document("沿用原有损失：真实划痕监督三组对照", body), encoding="utf-8")
    real_body = '<p><a href="../index.html">返回三组实验</a>。同一原始图输入，只用模型预测掩膜做固定Telea。选区面积是描述，不是准确率。</p>'
    for row in exp.read(OUT / "real7/records.json"):
        real_body += '<h2>' + row["id"] + '</h2><p>' + html.escape(observations.get("real7", {}).get(row["id"], "待目视复核")) + '</p>'
        real_body += '<p>' + '；'.join(f'{ev.NAMES[a]}选区{row["methods"][a]["coverage"]:.4%}' for a in exp.ARMS) + '</p>'
        for name, title in (("contact.png", "全图对照"), ("native_center.png", "中心384原始像素"), ("native_detail.png", "重度划痕固定局部")):
            path = OUT / "real7" / row["id"] / name
            if path.exists():
                real_body += f'<details open><summary>{title}</summary><a href="{row["id"]}/{name}"><img loading="lazy" src="{row["id"]}/{name}" alt="{title}"></a></details>'
    (OUT / "real7/index.html").write_text(document("真实7图：冻结、继续合成与混合真实监督", real_body), encoding="utf-8")
    print("Three-arm report and all6confirmation/7original-photo boards ready", flush=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(v for k, v in attrs if k in ("src", "href") and v)


def finalize():
    exp.check()
    assert exp.read(OUT / "data_verification.json")["status"] == exp.read(OUT / "output_verification.json")["status"] == exp.read(exp.pilot.OUT / "pilot/verification.json")["status"] == "passed"
    observations = exp.read(OUT / "observations.json")
    assert set(observations["by_id"]) == {r["id"] for r in exp.read(OUT / "protocol.json")["evaluation"]["confirmation"]}
    assert len(observations["real7"]) == 7
    assert len(observations["viewed"]["real_confirmation_native_detail"]) == 6
    assert len(observations["viewed"]["real7_contact"]) == 7
    assert len(observations["viewed"]["real7_native_detail"]) == 2
    if not (OUT / "verification.json").exists():
        exp.write(OUT / "verification.json", {"status": "checking_report"})
    pilot_report = exp.pilot.OUT / "index.html"
    pilot_html = pilot_report.read_text(encoding="utf-8")
    if 'href="matched_original_loss/index.html"' not in pilot_html:
        pilot_report.write_text(pilot_html.replace('<h1>真实划痕监督：先检查小样本拟合</h1>', '<h1>真实划痕监督：先检查小样本拟合</h1><p><a href="matched_original_loss/index.html">已完成沿用原损失的三组对照，查看最终结果</a></p>'), encoding="utf-8")
    # The pilot page is shared navigation. Refresh only the prior report hashes
    # after its link changes; its numeric/data verification remains untouched.
    from scripts.evaluation import report_real_segformer_supervision as previous_report
    previous_report.finalize()
    pages, resources = {}, 0
    for path in (exp.pilot.OUT / "index.html", OUT / "index.html", OUT / "real7/index.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        for url in parser.urls:
            if url.startswith(("https://", "http://", "data:", "#")):
                continue
            target = (path.parent / unquote(urlparse(url).path)).resolve()
            assert target.is_file(), (path, url, target)
            resources += 1
        pages[str(path.relative_to(exp.pilot.OUT))] = exp.sha(path)
    value = {"status": "passed", "data_verification_sha256": exp.sha(OUT / "data_verification.json"), "output_verification_sha256": exp.sha(OUT / "output_verification.json"),
             "pilot_verification_sha256": exp.sha(exp.pilot.OUT / "pilot/verification.json"), "report_sha256": pages, "local_report_resources": resources,
             "browser_render_tested": False, "protocol_sha256": exp.sha(OUT / "protocol.json"), "observations_sha256": exp.sha(OUT / "observations.json"),
             "visual_review": {"real_confirmation_native_details": 6, "real7_overviews": 7, "real7_heavy_native_details": 2, "comparison_plot": True},
             "numeric_adoption_gates_passed": exp.read(OUT / "confirmation.json")["comparison"]["numeric_gates_passed"], "product_default_changed": False}
    exp.write(OUT / "verification.json", value)
    exp.write(OUT / "status.json", {"status": "completed", "verification": "passed", "product_default_changed": False})
    exp.write(exp.pilot.OUT / "status.json", {"status": "completed", "pilot_gate_passed": True, "mixed_trial_completed": True, "original_loss_followup_completed": True, "verification": "passed", "product_default_changed": False})
    exp.write(exp.pilot.OUT / "verification.json", {"status": "passed", "pilot": "pilot/verification.json", "balanced_loss_trial": "mixed_trial/verification.json", "original_loss_trial": "matched_original_loss/verification.json",
                                                  "balanced_loss_verification_sha256": exp.sha(exp.pilot.OUT / "mixed_trial/verification.json"), "original_loss_verification_sha256": exp.sha(OUT / "verification.json"), "product_default_changed": False})
    print("Completed real-supervision pipeline; verification passed", resources, "report resources", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("report", "finalize"))
    args = ap.parse_args()
    {"report": report, "finalize": finalize}[args.stage]()
