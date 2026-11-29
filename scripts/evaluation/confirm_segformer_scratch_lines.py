"""Confirm frozen native512 line models, render comparisons and replay outputs."""
from __future__ import annotations
import argparse
import gc
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import compare_segformer_scratch_lines as exp
from photo_revival import line_method_models as models

OUT = exp.OUT
LABELS = {"unet_rgb": "U-Net 全层训练", "segformer_b0": "SegFormer-B0 + 细节分支"}
GROUP_LABELS = {"thin_bright": "细亮划痕", "thin_dark": "细暗划痕", "thick_bright": "粗亮划痕",
                "thick_dark": "粗暗划痕", "weak_bright": "弱亮划痕", "weak_dark": "弱暗划痕"}


def audit_data():
    p = exp.check()
    counts, unchanged_outside, invisible = {}, 0, 0
    for section in ("development", "confirmation"):
        exp.check(section)
        for row in p["evaluation"][section]:
            if row["control"]:
                assert row["files"]["input"]["sha256"] == row["clean_sha256"]
                continue
            clean = exp.rgb(row["clean_path"])
            damaged = exp.rgb(row["files"]["input"]["path"])
            truth = exp.gray(row["files"]["truth"]["path"]) > 0
            ignore = exp.gray(row["files"]["ignore"]["path"]) > 0
            difference = np.max(np.abs(damaged.astype(np.int16) - clean.astype(np.int16)), axis=2)
            assert np.array_equal(truth, difference >= 3), row["id"]
            assert not np.any(truth & ignore)
            assert np.all(difference[~truth & ~ignore] == 0)
            invisible += int(ignore.sum())
            unchanged_outside += int((~truth & ~ignore).sum())
            counts[section] = counts.get(section, 0) + 1
    sets = [{r["source_id"] for r in rows} for rows in
            (p["train"], p["evaluation"]["development"], p["evaluation"]["confirmation"])]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    exp.write(OUT / "preparation/data_audit.json", {"status": "passed", "native_size": [512, 512],
                 "visible_truth_equals_RGB_difference_at_least3": counts,
                 "outside_support_unchanged_pixels": unchanged_outside,
                 "ignored_invisible_support_pixels": invisible, "source_disjoint": True,
                 "confirmation_model_scores_opened": False})
    # Visual QA uses development only, before either model is selected.
    rows = [r for r in p["evaluation"]["development"] if r["group"] in ("thin_dark", "weak_bright")][:2]
    canvas = Image.new("RGB", (1536, 1072), (17, 30, 42))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    for index, row in enumerate(rows):
        clean = exp.rgb(row["clean_path"])
        damaged = exp.rgb(row["files"]["input"]["path"])
        truth = exp.gray(row["files"]["truth"]["path"])
        for column, (label, panel) in enumerate((("合成前参考", clean), (row["group"], damaged),
                                                ("精确可见位置", overlay(damaged, truth, (50, 235, 90))))):
            x, y = column * 512, index * 536
            draw.text((x + 6, y + 3), label, font=font, fill="white")
            canvas.paste(Image.fromarray(panel), (x, y + 24))
    canvas.save(OUT / "preparation/development_data_examples.png")
    print("Audited", counts, "exact visible masks; unchanged outside injected support.", flush=True)


def load(arm, device="cpu"):
    import torch
    frozen = exp.read(OUT / "frozen_selections.json")[arm]
    assert exp.sha(OUT / arm / "best.pt") == frozen["checkpoint_sha256"]
    assert exp.sha(OUT / arm / "selection.json") == frozen["selection_sha256"]
    state = torch.load(OUT / arm / "best.pt", map_location="cpu", weights_only=True)
    assert state["arm"] == arm and state["protocol_sha256"] == exp.sha(OUT / "protocol.json")
    model = models.build(arm, pretrained=False)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device).float().eval().requires_grad_(False)


def mse(a, b, selected=None):
    difference = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if selected is not None:
        difference = difference[selected]
    return float(difference.mean()) if difference.size else 0.


def repair(image, mask):
    result = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
    result[mask == 0] = image[mask == 0]
    return result


def repair_cases(arm, rows, records, threshold):
    lookup = {r["id"]: r for r in rows}
    results = []
    for record in records:
        sid = record["id"]
        row = lookup[sid]
        damaged = exp.rgb(row["files"]["input"]["path"])
        clean = exp.rgb(row["clean_path"])
        score_path = OUT / arm / "confirmation/scores" / f"{sid}.npz"
        with np.load(score_path) as values:
            mask = (values["score"] >= threshold).astype(np.uint8) * 255
        result = repair(damaged, mask)
        folder = OUT / arm / "confirmation/outputs" / sid
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(folder / "mask.png")
        Image.fromarray(result).save(folder / "repair.png")
        item = {"id": sid, "source_id": row["source_id"], "group": row["group"], "control": row["control"],
                "input_mse": mse(damaged, clean), "repair_mse": mse(result, clean),
                "selected_pixels": int((mask > 0).sum()),
                "mask_sha256": exp.sha(folder / "mask.png"), "repair_sha256": exp.sha(folder / "repair.png")}
        if not row["control"]:
            truth = exp.gray(row["files"]["truth"]["path"]) > 0
            ignore = exp.gray(row["files"]["ignore"]["path"]) > 0
            normal = ~truth & ~ignore
            item.update(normal_mse=mse(result, clean, normal), scratch_mse=mse(result, clean, truth))
        results.append(item)
    damaged = [r for r in results if not r["control"]]
    controls = [r for r in results if r["control"]]
    return {"cases": results,
            "mean_input_mse": float(np.mean([r["input_mse"] for r in damaged])),
            "mean_repair_mse": float(np.mean([r["repair_mse"] for r in damaged])),
            "mean_normal_mse": float(np.mean([r["normal_mse"] for r in damaged])),
            "mean_scratch_mse": float(np.mean([r["scratch_mse"] for r in damaged])),
            "mean_control_mse": float(np.mean([r["repair_mse"] for r in controls])),
            "better_than_input": sum(r["repair_mse"] < r["input_mse"] for r in damaged)}


def gate(result):
    old, new = (result[arm] for arm in models.ARMS)
    a, b = old["metrics"], new["metrics"]
    return {"normal_fp_budget": b["rates"]["normal_fpr"] <= exp.FP_BUDGET,
            "control_area_budget": b["control_area"] <= exp.CONTROL_BUDGET,
            "recall_gain_5_points": b["source_macro_recall"] >= a["source_macro_recall"] + .05,
            "f1_no_worse": b["rates"]["f1"] >= a["rates"]["f1"],
            "all_groups_recall_within_2_points": all(b["group_rates"][g]["recall"] >= a["group_rates"][g]["recall"] - .02 for g in exp.GROUPS),
            "whole_repair_mse_no_worse": new["repair"]["mean_repair_mse"] <= old["repair"]["mean_repair_mse"],
            "normal_repair_mse_no_worse": new["repair"]["mean_normal_mse"] <= old["repair"]["mean_normal_mse"]}


def source_comparison(result):
    old, new = (result[arm] for arm in models.ARMS)
    a = [r for r in old["records"] if not r["control"]]
    b = [r for r in new["records"] if not r["control"]]
    sources = sorted({r["source_id"] for r in a})
    differences = []
    for source in sources:
        ca = exp.summed([r["curve"][str(old["threshold"])] for r in a if r["source_id"] == source])
        cb = exp.summed([r["curve"][str(new["threshold"])] for r in b if r["source_id"] == source])
        differences.append(exp.rates(cb)["recall"] - exp.rates(ca)["recall"])
    rng = np.random.default_rng(20261023)
    bootstrap = np.asarray(differences)[rng.integers(0, len(sources), (4000, len(sources)))].mean(axis=1)
    return {"source_recall_differences": dict(zip(sources, differences)),
            "recall_source_wins": sum(d > 0 for d in differences),
            "recall_mean_difference": float(np.mean(differences)),
            "conditional_source_bootstrap_95pct": np.quantile(bootstrap, [.025, .975]).tolist(),
            "limits": "Conditional on selected checkpoints/thresholds; historical source reuse and model-selection uncertainty excluded"}


def previous_reference(rows):
    """Fixed prior candidate for context; never participates in new selection."""
    from photo_revival.synthetic_line_hard_negative_detection import HardNegativeSyntheticLineDetector, CHECKPOINT
    import photo_revival.synthetic_line_hard_negative_detection as prior_module
    frozen = exp.read(OUT / "previous_reference_protocol.json")
    assert frozen["threshold"] == .45 and frozen["checkpoint_sha256"] == exp.sha(CHECKPOINT)
    assert frozen["implementation_sha256"] == exp.sha(prior_module.__file__)
    folder = OUT / "previous_candidate"
    if (folder / "result.json").exists():
        return exp.read(folder / "result.json")
    detector = HardNegativeSyntheticLineDetector(.45)
    records = []
    for index, row in enumerate(rows, 1):
        score = detector.response(exp.rgb(row["files"]["input"]["path"]))
        sid = row["id"]
        path = folder / "confirmation/scores" / f"{sid}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, score=score)
        record = {"id": sid, "source_id": row["source_id"], "group": row["group"], "control": row["control"],
                  "score_sha256": exp.sha(path)}
        if row["control"]:
            record.update(pixels=int(score.size), selected={"0.45": int((score >= .45).sum())})
        else:
            truth = exp.gray(row["files"]["truth"]["path"]) > 0
            ignore = exp.gray(row["files"]["ignore"]["path"]) > 0
            record["curve"] = {"0.45": exp.counts(score >= .45, truth, ignore)}
        records.append(record)
        if index % 50 == 0:
            print("Frozen previous reference", index, "/", len(rows), flush=True)
    item = {"role": "historical fixed reference, excluded from model selection and architecture gate",
            "threshold": .45, "checkpoint_sha256": exp.sha(CHECKPOINT),
            "implementation_sha256": exp.sha(prior_module.__file__), "records": records,
            "metrics": exp.aggregate(records, .45),
            "repair": repair_cases("previous_candidate", rows, records, .45)}
    exp.write(folder / "result.json", item)
    return item


def confirm():
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    p = exp.check("confirmation")
    assert (OUT / "frozen_selections.json").exists(), "Freeze both selections first"
    assert not (OUT / "confirmation.json").exists(), "Preserve completed confirmation"
    frozen_hash = exp.sha(OUT / "frozen_selections.json")
    precision_points = {}
    for arm in models.ARMS:
        development_choice = exp.read(OUT / arm / "selection.json")
        available = [r for r in development_choice["curve"] if r["eligible"] and r["rates"]["precision"] >= .95]
        if available:
            point = max(available, key=lambda r: (r["source_macro_recall"], r["rates"]["f1"], r["threshold"]))
            precision_points[arm] = {"threshold": point["threshold"], "development_metrics": point,
                                      "role": "Supplementary P>=95% development point; no change to primary gate"}
    exp.write(OUT / "high_precision_selections.json", precision_points)
    exp.write(OUT / "confirmation_opening.json", {"protocol_sha256": exp.sha(OUT / "protocol.json"),
                                               "selections_sha256": frozen_hash,
                                               "high_precision_selections_sha256": exp.sha(OUT / "high_precision_selections.json"),
                                               "evaluation_script_sha256": exp.sha(Path(__file__)),
                                               "sources": 54, "images": 378})
    result = {}
    for arm in models.ARMS:
        choice = exp.read(OUT / arm / "selection.json")
        model = load(arm, "cuda")
        print("Confirming", arm, "epoch", choice["epoch"], "threshold", choice["threshold"], flush=True)
        records = exp.evaluate(model, p["evaluation"]["confirmation"], score_dir=OUT / arm / "confirmation/scores")
        metrics = exp.aggregate(records, choice["threshold"])
        repairs = repair_cases(arm, p["evaluation"]["confirmation"], records, choice["threshold"])
        result[arm] = {"threshold": choice["threshold"], "epoch": choice["epoch"],
                       "checkpoint_sha256": exp.sha(OUT / arm / "best.pt"),
                       "records": records, "metrics": metrics, "repair": repairs,
                       "runtime": exp.read(OUT / arm / "runtime.json")}
        if arm in precision_points:
            threshold = precision_points[arm]["threshold"]
            result[arm]["high_precision"] = {"threshold": threshold, "metrics": exp.aggregate(records, threshold)}
        exp.write(OUT / arm / "confirmation/result.json", result[arm])
        print(arm, metrics["rates"], "macro_recall", metrics["source_macro_recall"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert exp.sha(OUT / "frozen_selections.json") == frozen_hash
    clauses = gate(result)
    exp.write(OUT / "confirmation.json", {"status": "completed", "sources": 54, "damaged_images": 324,
                                          "reference_controls": 54, "arms": result,
                                          "gate_clauses": clauses, "synthetic_gate": all(clauses.values()),
                                          "source_comparison": source_comparison(result),
                                          "selections_sha256": frozen_hash})
    exp.write(OUT / "status.json", {"status": "confirmed", "synthetic_gate": all(clauses.values())})
    previous_reference(p["evaluation"]["confirmation"])
    report()


def overlay(image, mask, color=(254, 64, 74)):
    output = image.copy()
    selected = mask > 0
    output[selected] = np.rint(.4 * output[selected] + .6 * np.asarray(color)).astype(np.uint8)
    return output


def board(row):
    sid = row["id"]
    damaged = exp.rgb(row["files"]["input"]["path"])
    panels = [("输入", damaged)]
    old_folder = OUT / "unet_rgb/confirmation/outputs" / sid
    new_folder = OUT / "segformer_b0/confirmation/outputs" / sid
    if row["control"]:
        panels += [("U-Net 检测", overlay(damaged, exp.gray(old_folder / "mask.png"))),
                   ("SegFormer 检测", overlay(damaged, exp.gray(new_folder / "mask.png")))]
    else:
        truth = exp.gray(row["files"]["truth"]["path"])
        panels += [("精确注入位置", overlay(damaged, truth, (50, 235, 90))),
                   ("U-Net 检测", overlay(damaged, exp.gray(old_folder / "mask.png"))),
                   ("SegFormer 检测", overlay(damaged, exp.gray(new_folder / "mask.png"))),
                   ("U-Net + Telea", exp.rgb(old_folder / "repair.png")),
                   ("SegFormer + Telea", exp.rgb(new_folder / "repair.png"))]
    height = 536 if row["control"] else 1072
    canvas = Image.new("RGB", (1536, height), (17, 30, 42))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    for index, (label, picture) in enumerate(panels):
        x, y = (index % 3) * 512, (index // 3) * 536
        draw.text((x + 6, y + 3), label, font=font, fill="white")
        canvas.paste(Image.fromarray(picture), (x, y + 24))
    path = OUT / "boards" / f"{sid}.png"
    path.parent.mkdir(exist_ok=True)
    canvas.save(path)


def plot_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for arm, label in (("unet_rgb", "U-Net"), ("segformer_b0", "SegFormer-B0 + detail")):
        curve = exp.read(OUT / arm / "learning_curve.json")
        axes[0].plot([r["epoch"] for r in curve], [r["mean_training_loss"] for r in curve], label=label)
        line = axes[1].plot([r["epoch"] for r in curve], [max(0, r["recall_at_budget"]) for r in curve], marker=".", label=label)[0]
        best = exp.read(OUT / arm / "selection.json")["epoch"]
        selected = next(r for r in curve if r["epoch"] == best)
        axes[1].axvline(best, alpha=.2, color=line.get_color(), linestyle="--")
        axes[1].scatter([best], [max(0, selected["recall_at_budget"])], marker="*", s=100,
                        color=line.get_color(), zorder=4)
    axes[0].set(xlabel="训练轮数", ylabel="平均训练损失", title="相同原生512数据与损失")
    axes[1].set(xlabel="训练轮数", ylabel="开发集来源平均召回", title="固定误选预算下的学习曲线", ylim=(0, 1))
    for axis in axes:
        axis.legend()
        axis.grid(alpha=.2)
    figure.savefig(OUT / "learning_curves.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(6, 5), constrained_layout=True)
    for arm, label in (("unet_rgb", "U-Net"), ("segformer_b0", "SegFormer-B0 + detail")):
        selected = exp.read(OUT / arm / "selection.json")
        curve = selected["curve"]
        line = axis.plot([r["rates"]["recall"] for r in curve], [r["rates"]["precision"] for r in curve], label=label)[0]
        point = selected["metrics"]["rates"]
        axis.scatter([point["recall"]], [point["precision"]], marker="*", s=120, color=line.get_color(), zorder=4)
    axis.set(xlabel="开发集合并像素召回", ylabel="开发集合并像素精确率", xlim=(0, 1), ylim=(0, 1),
             title="固定选中权重：开发集阈值曲线（星号为选定档位）")
    axis.legend()
    axis.grid(alpha=.2)
    figure.savefig(OUT / "development_precision_recall.png", dpi=150)
    plt.close(figure)


def report():
    p = exp.check()
    result = exp.read(OUT / "confirmation.json")
    arms = result["arms"]
    plot_curves()
    cases = [r for r in p["evaluation"]["confirmation"] if not r["control"]]
    sources = sorted({r["source_id"] for r in cases})
    chosen = [next(r for r in cases if r["source_id"] == s and r["group"] == exp.GROUPS[i % 6]) for i, s in enumerate(sources[:12])]
    control_data = [r for r in arms["segformer_b0"]["repair"]["cases"] if r["control"]]
    control_ids = {r["id"] for r in sorted(control_data, key=lambda x: -x["selected_pixels"])[:8]}
    chosen_controls = [r for r in p["evaluation"]["confirmation"] if r["id"] in control_ids]
    for row in chosen + chosen_controls:
        board(row)
    table = ""
    precision_table = ""
    if (OUT / "previous_candidate/result.json").exists():
        reference = exp.read(OUT / "previous_candidate/result.json")
        m, r = reference["metrics"], reference["repair"]
        table += f'<tr><td>上一轮短微调候选（固定参考）</td><td>原归档权重</td><td>0.45</td><td>{m["rates"]["precision"]:.1%}</td><td>{m["source_macro_recall"]:.1%}</td><td>{m["rates"]["f1"]:.1%}</td><td>{m["rates"]["normal_fpr"]:.3%}</td><td>{m["control_area"]:.3%}</td><td>{r["mean_repair_mse"]:.3f}</td><td>{r["mean_normal_mse"]:.3f}</td></tr>'
    for arm in models.ARMS:
        item = arms[arm]
        m, repair_metrics, runtime = item["metrics"], item["repair"], item["runtime"]
        table += f'<tr><td>{LABELS[arm]}</td><td>{runtime["epochs"]} / {item["epoch"]}</td><td>{item["threshold"]}</td><td>{m["rates"]["precision"]:.1%}</td><td>{m["source_macro_recall"]:.1%}</td><td>{m["rates"]["f1"]:.1%}</td><td>{m["rates"]["normal_fpr"]:.3%}</td><td>{m["control_area"]:.3%}</td><td>{repair_metrics["mean_repair_mse"]:.3f}</td><td>{repair_metrics["mean_normal_mse"]:.3f}</td></tr>'
        if "high_precision" in item:
            point = item["high_precision"]
            m = point["metrics"]
            precision_table += f'<tr><td>{LABELS[arm]}</td><td>{point["threshold"]}</td><td>{m["rates"]["precision"]:.1%}</td><td>{m["source_macro_recall"]:.1%}</td><td>{m["rates"]["f1"]:.1%}</td><td>{m["rates"]["normal_fpr"]:.3%}</td><td>{m["control_area"]:.3%}</td></tr>'
    groups = "".join(f'<tr><td>{GROUP_LABELS[g]}</td><td>{arms["unet_rgb"]["metrics"]["group_rates"][g]["recall"]:.1%}</td><td>{arms["segformer_b0"]["metrics"]["group_rates"][g]["recall"]:.1%}</td></tr>' for g in exp.GROUPS)
    check_labels = {"normal_fp_budget": "正常区域误选符合预算", "control_area_budget": "参考图选中面积符合预算",
                    "recall_gain_5_points": "来源平均召回至少提高5个百分点", "f1_no_worse": "合并F1不下降",
                    "all_groups_recall_within_2_points": "每类划痕召回下降不超过2个百分点",
                    "whole_repair_mse_no_worse": "整图修复误差不增加", "normal_repair_mse_no_worse": "正常区域修复误差不增加"}
    checks = "".join(f'<li>{check_labels[name]}：{"通过" if passed else "未通过"}</li>' for name, passed in result["gate_clauses"].items())
    images = "".join(f'<article><h3>{html.escape(r["id"])}</h3><img loading="lazy" src="boards/{r["id"]}.png"></article>' for r in chosen)
    control_images = "".join(f'<article><h3>{html.escape(r["id"])}</h3><img loading="lazy" src="boards/{r["id"]}.png"></article>' for r in chosen_controls)
    stop_labels = {"development_plateau": "开发集停止改善", "maximum_budget": "达到训练预算"}
    stop = "；".join(f'{LABELS[a]}：{stop_labels[arms[a]["runtime"]["stop"]]}' for a in models.ARMS)
    real_link = '<a href="real_review/index.html">7张真实照片原尺寸对照</a> · ' if (OUT / "real_review/index.html").exists() else ""
    real_summary = ""
    if (OUT / "real_review/observations.json").exists():
        observation = exp.read(OUT / "real_review/observations.json")
        real_summary = '<p class="lead">真实照片目视结果：' + html.escape(observation["summary"]) + '</p>'
    precision_note = ""
    if (OUT / "precision_audit/summary.json").exists():
        audit = exp.read(OUT / "precision_audit/summary.json")
        flips = [audit["arms"][a]["threshold_flip_pixels"] for a in models.ARMS]
        precision_note = f'<p>数值复核：原保存结果使用FP32张量、允许TF32卷积。关闭TF32后对全部确认图重算，U-Net / SegFormer分别有{flips[0]} / {flips[1]}个阈值翻转像素，主要指标和预设判断均保持一致。原结果未覆盖；<a href="precision_audit/summary.json">完整数值敏感性记录</a>。</p>'
    verdict = "SegFormer 通过本轮合成线条比较门槛，仍需真实照片验证。" if result["synthetic_gate"] else "SegFormer 没有通过本轮全部比较门槛；不能据此替换现用检测器。"
    failed = [name for name, passed in result["gate_clauses"].items() if not passed]
    if failed == ["recall_gain_5_points"] and arms["unet_rgb"]["metrics"]["source_macro_recall"] > .95:
        verdict = "SegFormer 在保持高召回的同时明显减少误选。除召回再提高5个百分点外，其余预设条件均满足；U-Net召回已超过95%，该增幅目标超出剩余空间。原始综合门槛仍记为未通过，不用这条不可达目标否定实测改善。真实照片效果另行查看。"
    interval = result["source_comparison"]["conditional_source_bootstrap_95pct"]
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>原生512划痕检测：SegFormer 对照</title><style>
body{{font:17px system-ui,"Microsoft YaHei",sans-serif;background:#10202a;color:#edf6f7;margin:0}}main{{max-width:1560px;margin:auto;padding:28px}}a{{color:#8de3f7}}p{{line-height:1.7}}article{{border-top:1px solid #435964;padding:24px 0}}img{{width:100%}}table{{border-collapse:collapse;font-size:15px}}td,th{{padding:8px;border-bottom:1px solid #435964;text-align:left}}.lead{{background:#244652;padding:18px;border-radius:8px}}.scroll{{overflow:auto}}</style><main>
<h1>同数据、原生 512：U-Net 与 SegFormer 划痕检测</h1><p class="lead">{verdict} 571 个训练来源、12 个开发来源、54 个固定确认来源；确认集包含 324 张精确合成划痕图和 54 张未注入线条的参考图。</p>
{real_summary}
<p>两组都从各自的预训练编码器开始，使用同一逐轮数据、精确划痕生成、原生 512 RGB、损失和训练停止规则。U-Net 全层参与训练，SegFormer-B0 连接新建的原分辨率细节分支。使用模型适配的归一化与学习率，因此比较的是完整方法。下表另将上一轮固定候选直接运行在本轮相同确认图片上作参照；它不参与选型。旧候选与本轮还改变了训练数据和分辨率，架构优劣应以本轮两组公平训练的对照判断。</p>
<p>模型参数量：U-Net 约3763万，SegFormer含细节分支约345万。本轮为单种子比较，未检验重复训练的稳定性。</p>
<p>开发阶段约束：标注外正常像素选中率至多 0.20%，未注入线条参考图选中面积至多 0.10%；在约束内最大化来源平均召回。两个阈值和最佳轮次都在确认前固定。停止状态：{stop}。达到最大预算不等于已收敛。</p>
<p>这是单种子、有限轮次和固定阈值网格的比较。若选中最低档0.02，说明更低阈值尚未验证，不能声称已找到全局最佳档位；阈值也不是可直接解释的破损概率。</p>
<div class="scroll"><table><tr><th>方法</th><th>训练轮 / 选中轮</th><th>阈值</th><th>精确率</th><th>来源平均召回</th><th>合并F1</th><th>正常区误选</th><th>参考图面积</th><th>Telea整图MSE</th><th>正常区MSE</th></tr>{table}</table></div>
<h2>补充：开发集精确率至少95%的档位</h2><p>仍使用上述选中权重，阈值在确认推理前只用开发集选定。下表显示其实际确认结果，不保证确认精确率仍超过95%。它不改变主判断；下方修复图使用主比较档位。</p><table><tr><th>方法</th><th>阈值</th><th>确认精确率</th><th>来源平均召回</th><th>合并F1</th><th>正常区误选</th><th>参考图面积</th></tr>{precision_table}</table>
<p>SegFormer − U-Net 的来源平均召回差，自助法条件 95% 区间为 {interval[0]:+.1%} 到 {interval[1]:+.1%}；仅针对已选配置，不包含历史复用与选型不确定性。</p>
<img src="learning_curves.png"><img src="development_precision_recall.png" style="max-width:750px"><table><tr><th>划痕类别</th><th>U-Net 召回</th><th>SegFormer 召回</th></tr>{groups}</table><ul>{checks}</ul>
<p>每张图推理只输入受损 RGB，标注与原图仅用于训练或事后评分。合成线条可见位置准确，原照片可能已有真实破损，标注外预测并非全部可证实误检。开发和确认背景在历史研究中出现过，不能称新盲测。合成优势不能证明真实老照片修复已完成。</p>
{precision_note}
<p>{real_link}<a href="protocol.json">固定方案</a> · <a href="preparation/data_audit.json">像素标注核查</a> · <a href="frozen_selections.json">确认前选型</a> · <a href="confirmation.json">确认计数</a> · <a href="verification.json">独立回放</a> · <a href="unet_rgb/learning_curve.json">U-Net学习曲线</a> · <a href="segformer_b0/learning_curve.json">SegFormer学习曲线</a> · <a href="https://huggingface.co/nvidia/mit-b0">编码器来源</a></p>
<h2>检测掩码 → 同条件 Telea</h2>{images}<h2>未注入划痕的参考图：残留误选</h2>{control_images}</main></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("Rendered", OUT / "index.html", flush=True)


def verify():
    import torch
    torch.set_num_threads(4)
    p = exp.check("confirmation")
    result = exp.read(OUT / "confirmation.json")
    assert exp.sha(OUT / "frozen_selections.json") == result["selections_sha256"]
    opening = exp.read(OUT / "confirmation_opening.json")
    assert exp.sha(OUT / "high_precision_selections.json") == opening["high_precision_selections_sha256"]
    for section in ("development", "confirmation"):
        exp.check(section)
        for row in p["evaluation"][section]:
            if row["control"]:
                continue
            generated = exp.line_pair(exp.rgb(row["clean_path"]), row["seed"], row["group"])
            assert np.array_equal(generated[0], exp.rgb(row["files"]["input"]["path"]))
            assert np.array_equal(generated[1], exp.gray(row["files"]["truth"]["path"]) > 0)
            assert np.array_equal(generated[2], exp.gray(row["files"]["ignore"]["path"]) > 0)
    logs = [exp.read(OUT / arm / "training_log.json") for arm in models.ARMS]
    schedule_keys = ("epoch", "index", "source_id", "control", "seed", "rotate", "flip")
    for a, b in zip(*logs):
        assert all(a[k] == b[k] for k in schedule_keys), "Training schedules differ"
    precision_audit = exp.read(OUT / "precision_audit/summary.json")
    assert precision_audit["status"] == "passed" and precision_audit["original_and_strict_gate_clauses_identical"]
    replayed, max_cpu_difference, max_saved_cpu_difference, cpu_flips, strict_cpu_flips = 0, 0., 0., 0, 0
    for arm in models.ARMS:
        choice = exp.read(OUT / arm / "selection.json")
        runtime = exp.read(OUT / arm / "runtime.json")
        assert runtime["training_log_sha256"] == exp.sha(OUT / arm / "training_log.json")
        assert runtime["learning_curve_sha256"] == exp.sha(OUT / arm / "learning_curve.json")
        history = exp.read(OUT / arm / "learning_curve.json")
        exact_best = max(history, key=lambda h: (h["recall_at_budget"], h["f1"], h["choice"]))
        assert choice["epoch"] == exact_best["epoch"], "Selected checkpoint is not the exact best development result"
        dev_cases = exp.read(OUT / arm / "development/records.json")
        assert exp.select(dev_cases)["threshold"] == choice["threshold"]
        assert exp.select(dev_cases)["metrics"] == choice["metrics"]
        item = result["arms"][arm]
        assert exp.aggregate(item["records"], item["threshold"]) == item["metrics"]
        if "high_precision" in item:
            frozen_point = exp.read(OUT / "high_precision_selections.json")[arm]
            eligible = [r for r in choice["curve"] if r["eligible"] and r["rates"]["precision"] >= .95]
            expected_point = max(eligible, key=lambda r: (r["source_macro_recall"], r["rates"]["f1"], r["threshold"]))
            assert expected_point == frozen_point["development_metrics"]
            assert item["high_precision"]["threshold"] == frozen_point["threshold"]
            assert exp.aggregate(item["records"], frozen_point["threshold"]) == item["high_precision"]["metrics"]
        lookup = {r["id"]: r for r in p["evaluation"]["confirmation"]}
        repaired_lookup = {r["id"]: r for r in item["repair"]["cases"]}
        for record in item["records"]:
            sid = record["id"]
            row = lookup[sid]
            score_path = OUT / arm / "confirmation/scores" / f"{sid}.npz"
            assert exp.sha(score_path) == record["score_sha256"]
            with np.load(score_path) as saved:
                score = saved["score"]
            if row["control"]:
                assert record["selected"] == {str(t): int((score >= t).sum()) for t in exp.THRESHOLDS}
            else:
                truth = exp.gray(row["files"]["truth"]["path"]) > 0
                ignore = exp.gray(row["files"]["ignore"]["path"]) > 0
                assert record["curve"] == {str(t): exp.counts(score >= t, truth, ignore) for t in exp.THRESHOLDS}
            folder = OUT / arm / "confirmation/outputs" / sid
            mask, restored = exp.gray(folder / "mask.png"), exp.rgb(folder / "repair.png")
            damaged, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
            assert np.array_equal(mask, (score >= item["threshold"]).astype(np.uint8) * 255)
            assert np.array_equal(restored, repair(damaged, mask))
            assert np.array_equal(restored[mask == 0], damaged[mask == 0])
            entry = repaired_lookup[sid]
            assert abs(mse(restored, clean) - entry["repair_mse"]) < 1e-10
            assert exp.sha(folder / "mask.png") == entry["mask_sha256"]
            assert exp.sha(folder / "repair.png") == entry["repair_sha256"]
            replayed += 1
        # Independently run four images on CPU; keep any threshold flips visible.
        model = load(arm, "cpu")
        for row in p["evaluation"]["confirmation"][:4]:
            with torch.inference_mode():
                score = model(models.tensor(exp.rgb(row["files"]["input"]["path"]))).sigmoid()[0, 0].numpy()
            with np.load(OUT / arm / "confirmation/scores" / f'{row["id"]}.npz') as saved:
                original = saved["score"]
            with np.load(OUT / "precision_audit" / arm / f'{row["id"]}.npz') as saved:
                strict_reference = saved["score"]
            max_saved_cpu_difference = max(max_saved_cpu_difference, float(np.abs(score - original).max()))
            difference = float(np.abs(score - strict_reference).max())
            max_cpu_difference = max(max_cpu_difference, difference)
            assert difference <= .001, (arm, row["id"], difference)
            strict_flipped = (score >= item["threshold"]) != (strict_reference >= item["threshold"])
            assert not np.any(strict_flipped & (np.abs(strict_reference - item["threshold"]) > .001))
            strict_cpu_flips += int(strict_flipped.sum())
            cpu_flips += int(((score >= item["threshold"]) != (original >= item["threshold"])).sum())
        del model
        gc.collect()
    assert gate(result["arms"]) == result["gate_clauses"]
    assert all(result["gate_clauses"].values()) == result["synthetic_gate"]
    reference_replayed = 0
    if (OUT / "previous_candidate/result.json").exists():
        reference = exp.read(OUT / "previous_candidate/result.json")
        assert exp.aggregate(reference["records"], .45) == reference["metrics"]
        lookup = {r["id"]: r for r in p["evaluation"]["confirmation"]}
        repair_lookup = {r["id"]: r for r in reference["repair"]["cases"]}
        for record in reference["records"]:
            sid = record["id"]
            row = lookup[sid]
            path = OUT / "previous_candidate/confirmation/scores" / f"{sid}.npz"
            assert exp.sha(path) == record["score_sha256"]
            with np.load(path) as saved:
                score = saved["score"]
            selected = score >= .45
            if row["control"]:
                assert int(selected.sum()) == record["selected"]["0.45"]
            else:
                truth = exp.gray(row["files"]["truth"]["path"]) > 0
                ignore = exp.gray(row["files"]["ignore"]["path"]) > 0
                assert exp.counts(selected, truth, ignore) == record["curve"]["0.45"]
            directory = OUT / "previous_candidate/confirmation/outputs" / sid
            mask, restored = exp.gray(directory / "mask.png"), exp.rgb(directory / "repair.png")
            assert np.array_equal(mask, selected.astype(np.uint8) * 255)
            assert np.array_equal(restored, repair(exp.rgb(row["files"]["input"]["path"]), mask))
            assert exp.sha(directory / "mask.png") == repair_lookup[sid]["mask_sha256"]
            assert exp.sha(directory / "repair.png") == repair_lookup[sid]["repair_sha256"]
            reference_replayed += 1
    exp.write(OUT / "verification.json", {"status": "passed", "source_counts": [571, 12, 54],
                                          "exact_synthetic_inputs_rebuilt": 396,
                                          "matched_schedule_updates_checked": min(map(len, logs)),
                                          "masks_and_repairs_replayed": replayed,
                                          "fixed_previous_reference_replayed": reference_replayed,
                                          "cpu_image_forwards": 8, "maximum_cpu_strict_gpu_score_difference": max_cpu_difference,
                                          "maximum_cpu_saved_tf32_score_difference": max_saved_cpu_difference,
                                          "cpu_threshold_flip_pixels": cpu_flips,
                                          "strict_cpu_threshold_flip_pixels": strict_cpu_flips,
                                          "all_confirmation_tf32_sensitivity_verified": True,
                                          "threshold_selection_recomputed": True,
                                          "report_sha256": exp.sha(OUT / "index.html")})
    exp.write(OUT / "status.json", {"status": "verified", "synthetic_gate": result["synthetic_gate"]})
    print("Verified", replayed, "masks/repairs; strict CPU/GPU score difference", max_cpu_difference,
          "saved TF32/CPU threshold flips", cpu_flips, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "confirm", "report", "verify"))
    {"audit": audit_data, "confirm": confirm, "report": report, "verify": verify}[parser.parse_args().action]()
