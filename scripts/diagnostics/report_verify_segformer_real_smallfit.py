"""Independent fitting checks and native-pixel comparison report."""
from __future__ import annotations
import argparse
import html
from html.parser import HTMLParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.diagnostics import segformer_real_smallfit as exp

OUT = exp.OUT


def verify():
    import torch
    exp.configure()
    p = exp.check()
    dataset = exp.read(p["dataset"])
    label_checks = []
    source_sets = {"ids": set(), "groups": set(), "hashes": set()}
    for row in p["items"]:
        image, label = exp.rgb(row["image"]), exp.gray(row["label"])
        assert exp.sha(row["image"]) == row["image_sha256"] and exp.sha(row["label"]) == row["label_sha256"]
        assert exp.sha(row["source_path"]) == row["source_sha256"] and exp.sha(row["old_label"]) == row["old_label_sha256"]
        x, y, width, height = row["roi"]
        assert np.array_equal(image, exp.rgb(row["source_path"])[y:y + height, x:x + width])
        assert image.shape == (512, 512, 3) and set(np.unique(label)) <= {0, 1, 255}
        prior = exp.gray(row["old_label"])
        positive = np.zeros((512, 512), bool)
        normal = np.zeros((512, 512), bool)
        # Independent per-pixel coordinate reconstruction of the selected label regions.
        for yy in range(512):
            for xx in range(512):
                positive[yy, xx] = prior[yy, xx] == 1 and any(l <= xx < r and t <= yy < b for l, t, r, b in row["definition"]["positive_boxes"])
                normal[yy, xx] = (prior[yy, xx] == 0 and any(l <= xx < r and t <= yy < b for l, t, r, b in row["definition"]["normal_boxes"])) or any(l <= xx < r and t <= yy < b for l, t, r, b in row["definition"]["new_normal_boxes"])
        assert np.array_equal(label == 1, positive) and np.array_equal(label == 0, normal)
        assert not (positive & normal).any()
        assert int(positive.sum()) == row["positive_pixels"] and int(normal.sum()) == row["normal_pixels"]
        label_checks.append({"id": row["id"], "core_pixels": int(positive.sum()), "normal_pixels": int(normal.sum()), "unknown_pixels": int((label == 255).sum())})
        source_sets["ids"].add(row["source_id"])
        source_sets["groups"].add(row["content_group"])
        source_sets["hashes"].add(row["source_sha256"])
    assert all(len(values) == 4 for values in source_sets.values())
    logs = exp.read(OUT / "pilot/training_log.json")
    rng = np.random.default_rng(exp.SEED)
    expected = [int(i) for _ in range(exp.STEPS // 4) for i in rng.permutation(4)]
    assert len(logs) == exp.STEPS
    for step, (index, row) in enumerate(zip(expected, logs), 1):
        assert row["step"] == step and row["source_index"] == index and row["id"] == p["items"][index]["id"] and np.isfinite(row["loss"]) and np.isfinite(row["grad_norm"])
    runtime = exp.read(OUT / "pilot/runtime.json")
    assert runtime["steps"] == exp.STEPS and all(n == 300 for n in runtime["presentations_each"].values())
    assert runtime["final_checkpoint_sha256"] == exp.sha(OUT / "pilot/step_1200.pt") and runtime["skipped_updates"] == 0
    replays = 0
    decisions = []
    for step in exp.CHECKPOINTS:
        records = exp.read(OUT / "pilot" / f"step_{step:04d}/metrics.json")
        for row in p["items"]:
            folder = OUT / "pilot" / f"step_{step:04d}" / row["id"]
            record = records[row["id"]]
            assert exp.sha(folder / "score.npz") == record["score_sha256"]
            with np.load(folder / "score.npz") as z:
                score = z["score"]
            assert score.shape == (512, 512) and score.dtype == np.float32 and np.isfinite(score).all()
            image, label = exp.rgb(row["image"]), exp.gray(row["label"])
            for threshold in exp.THRESHOLDS:
                selected = score >= threshold
                m = record["thresholds"][str(threshold)]
                tp = int(((label == 1) & selected).sum())
                fp = int(((label == 0) & selected).sum())
                assert tp == m["tp"] and fp == m["fp_on_marked_normal"]
                assert m["fn"] == int(((label == 1) & ~selected).sum())
                assert m["unknown_selected"] == int(((label == 255) & selected).sum()) and m["whole_crop_coverage"] == float(selected.mean())
                assert m["normal_fpr"] == fp / int((label == 0).sum())
                if (label == 1).any():
                    assert m["core_recall"] == tp / int((label == 1).sum())
                    assert m["marked_precision"] == (tp / (tp + fp) if tp + fp else 0.)
                mask = exp.gray(folder / f"mask_{threshold}.png")
                restored = exp.rgb(folder / f"repair_{threshold}.png")
                assert np.array_equal(mask, selected.astype(np.uint8) * 255)
                assert np.array_equal(restored, exp.repair(image, mask)) and np.array_equal(restored[~selected], image[~selected])
                assert exp.sha(folder / f"mask_{threshold}.png") == m["mask_sha256"] and exp.sha(folder / f"repair_{threshold}.png") == m["repair_sha256"]
                replays += 1
            if step in (800, 1200):
                m = record["thresholds"]["0.5"]
                conditions = {"marked_normal_fpr": m["normal_fpr"] <= .005, "whole_crop_anti_flooding": m["whole_crop_coverage"] <= .10}
                if m["positive_pixels"]:
                    conditions.update(core_recall=m["core_recall"] >= .95, marked_precision=m["marked_precision"] >= .90)
                decisions.append({"step": step, "id": row["id"], "conditions": conditions, "passed": all(conditions.values())})
    decision = exp.read(OUT / "pilot/decision.json")
    assert decisions == decision["clauses"] and decision["passed"] == all(r["passed"] for r in decisions)
    cpu_checks = []
    for step, path in ((0, p["initialization"]["path"]), (1200, str(OUT / "pilot/step_1200.pt"))):
        model = exp.parent.previous.load_model(path, "cpu").requires_grad_(False)
        for row in p["items"]:
            with torch.inference_mode():
                score = model(exp.models.tensor(exp.rgb(row["image"]), "cpu")).sigmoid()[0, 0].numpy()
            with np.load(OUT / "pilot" / f"step_{step:04d}" / row["id"] / "score.npz") as z:
                gpu_score = z["score"]
            difference = float(np.max(np.abs(score - gpu_score)))
            assert difference < 1e-3
            flips = {str(t): int(((score >= t) != (gpu_score >= t)).sum()) for t in exp.THRESHOLDS}
            cpu_checks.append({"step": step, "id": row["id"], "max_score_difference": difference, "threshold_pixel_differences": flips})
        del model
    # Check sparse-loss gradients on a full shaped input, not only the three-scalar preflight.
    logits = torch.zeros((1, 1, 512, 512), requires_grad=True)
    label = torch.from_numpy(exp.gray(p["items"][0]["label"]).astype(np.int64))[None, None]
    loss = exp.partial_loss(logits, label)
    loss.backward()
    assert torch.all(logits.grad[label == 255] == 0) and torch.all(logits.grad[label == 1] < 0) and torch.all(logits.grad[label == 0] > 0)
    result = {"status": "passed", "source_crops_and_sparse_labels": label_checks, "all_native_crops_exact": True, "all_prior_files_unchanged": True,
              "training_order_and_updates_checked": len(logs), "automatic_mask_and_Telea_replays": replays, "cpu_gpu_checks": cpu_checks,
              "gate_independently_recomputed": True, "unknown_direct_loss_gradient_zero": True, "unknown_labels_never_used_as_negative": True,
              "protocol_sha256": exp.sha(OUT / "protocol.json"), "verifier_sha256": exp.sha(__file__), "real_generalization_claimed": False}
    exp.write(OUT / "pilot/verification.json", result)
    print("Real fitting verification passed", replays, "mask/repair replays,8CPUchecks", flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = exp.check()
    records = {step: exp.read(OUT / "pilot" / f"step_{step:04d}/metrics.json") for step in exp.CHECKPOINTS}
    logs = exp.read(OUT / "pilot/training_log.json")
    decision = exp.read(OUT / "pilot/decision.json")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    boards = []
    for row in p["items"]:
        sid = row["id"]
        image = exp.rgb(row["image"])
        for threshold in exp.THRESHOLDS:
            board = Image.new("RGB", (3 * 512, 2 * 548), (22, 29, 38))
            draw = ImageDraw.Draw(board)
            for j, kind in enumerate(("overlay", "repair")):
                parts = [("原始512像素", Image.fromarray(image))]
                for step, title in ((0, "当前原图训练权重"), (1200, "真实小样本拟合后")):
                    path = OUT / "pilot" / f"step_{step:04d}" / sid / f"{kind}_{threshold}.png"
                    parts.append((title + (" 检测" if j == 0 else " Telea"), Image.open(path).convert("RGB")))
                for i, (title, panel) in enumerate(parts):
                    x, y = i * 512, j * 548
                    draw.text((x + 4, y + 6), title, font=font, fill="white")
                    board.paste(panel, (x, y + 36))
            path = OUT / "pilot" / f"{sid}_comparison_{threshold}.png"
            board.save(path)
            boards.append({"id": sid, "threshold": threshold, "path": str(path), "sha256": exp.sha(path)})
    exp.write(OUT / "pilot/boards.json", boards)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for row in p["items"]:
        values = [r for r in logs if r["id"] == row["id"]]
        axes[0].plot([r["step"] for r in values], [r["loss"] for r in values], label=row["id"], alpha=.65)
        ms = [records[s][row["id"]]["thresholds"]["0.5"] for s in exp.CHECKPOINTS]
        if row["positive_pixels"]:
            axes[1].plot(exp.CHECKPOINTS, [r["core_recall"] for r in ms], marker=".", label=row["id"])
        axes[2].plot(exp.CHECKPOINTS, [r["normal_fpr"] * 100 for r in ms], marker=".", label=row["id"])
    axes[0].set(title="Partial supervised loss", xlabel="Updates", ylabel="Loss")
    axes[1].set(title="Marked scratch core recall", xlabel="Updates", ylabel="Recall", ylim=(0, 1.02))
    axes[2].set(title="Marked normal false selections", xlabel="Updates", ylabel="Percent")
    axes[2].axhline(.5, color="red", linestyle="--")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(OUT / "pilot/learning_curves.png", dpi=140)
    plt.close(fig)
    observations = exp.read(OUT / "pilot/observations.json") if (OUT / "pilot/observations.json").exists() else {"summary": "结果尚待目视复核。"}
    body = f'<p class="note"><strong>四来源训练拟合门槛：{"通过" if decision["passed"] else "未通过"}。</strong>固定阈值0.5，在800和1200步逐张检查；辅助0.83不改变主判定。{html.escape(observations["summary"])}</p>'
    body += '<p>当前SegFormer-B0，3449569参数，从上一轮原图训练第20轮权重继续。4张原始512裁块：3张提供275个明确划痕核心，4张合计38688个明确正常像素，其他未知；未标像素不参与损失或评分。标签经助手重新目视核查，仍非独立人工真值，无法据此报告全图精确率或完整划痕召回。</p>'
    body += '<p>原生RGB、不缩放、无增强，固定1200次更新，每张300次；仅已标像素的类别平衡BCE，编码器1e-5/检测头1e-4。主门槛：三张已标核心召回≥95%、已标区精确率≥90%，四张已标正常误选≤0.5%、整裁块选区≤10%，在800和1200步均满足。10%选区仅防大片扩散，不能替代真实精确率。</p>'
    body += '<table><tr><th>裁块</th><th>步数</th><th>阈值</th><th>已标核心召回</th><th>已标区精确率</th><th>已标正常误选</th><th>全裁块选区</th></tr>'
    def percent(value):
        return "—" if value is None else f"{value:.2%}"
    for row in p["items"]:
        for step in (0, 800, 1200):
            for threshold in exp.THRESHOLDS:
                m = records[step][row["id"]]["thresholds"][str(threshold)]
                body += f'<tr><td>{row["id"]}</td><td>{step}</td><td>{threshold}</td><td>{percent(m["core_recall"])}</td><td>{percent(m["marked_precision"])}</td><td>{percent(m["normal_fpr"])}</td><td>{percent(m["whole_crop_coverage"])}</td></tr>'
    body += '</table><h2>学习曲线</h2><img src="pilot/learning_curves.png" alt="训练与拟合指标"><h2>逐图原像素检测与固定Telea</h2><p>红色仅为模型预测，不是手工修复范围。Telea半径3，掩膜外像素不变；没有干净真实原件，不计算真实全参考修复分数。点击可查看原尺寸。</p>'
    for row in p["items"]:
        body += f'<h3>{row["id"]}</h3><p>{html.escape(row["definition"]["note"])}</p><details><summary>新监督区域：红核心、青正常、其余未知</summary><img src="review/{row["id"]}_revised.png" alt="重新核查标签"></details>'
        for threshold in exp.THRESHOLDS:
            path = f'pilot/{row["id"]}_comparison_{threshold}.png'
            body += f'<details open><summary>固定阈值{threshold}</summary><a href="{path}"><img loading="lazy" src="{path}" alt="检测和Telea对比"></a></details>'
    body += '<h2>解释范围</h2><p>训练拟合只回答能否学会这些标记，可能记忆固定内容，不证明新照片泛化。训练来源排除原合成571/12/54及历史真实7图；这些4个真实来源曾被旧响应分类器使用，不能称全新盲测。原18/6/6真实来源分组未改变，6个留出来源未用于本阶段训练或选择。</p><p>若主门槛失败，按预定规则停止扩样；若通过，三组混合训练均从原始起点权重重新开始，小样本权重不作为三组起点。默认检测器不变。</p>'
    body += '<p><a href="protocol.json">冻结协议</a> · <a href="pilot/decision.json">逐项判断</a> · <a href="pilot/verification.json">独立核查</a> · <a href="source_overlap.json">来源隔离</a></p>'
    style = "body{font-family:system-ui,'Microsoft Yahei',sans-serif;background:#101821;color:#e6edf4;max-width:1500px;margin:auto;padding:28px;line-height:1.7}a{color:#91ceff}img{max-width:100%;height:auto}.note{padding:15px;background:#1c2d3d;border-left:4px solid #eeb65c}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #405163;text-align:right}details{margin:16px 0}"
    (OUT / "index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SegFormer真实小样本拟合</title><style>' + style + '</style><body><h1>真实划痕监督：先检查小样本拟合</h1>' + body + '</body></html>', encoding="utf-8")
    print("Four-source fitting report and8native comparison boards ready", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("verify", "report"))
    args = ap.parse_args()
    {"verify": verify, "report": report}[args.stage]()
