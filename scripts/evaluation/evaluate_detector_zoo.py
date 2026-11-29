"""Confirm four frozen detectors and review native-size automatic Telea outputs."""
from __future__ import annotations
import argparse
import gc
import html
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import compare_detector_zoo as exp
from scripts.evaluation.confirm_segformer_scratch_lines import repair, mse, overlay
from photo_revival import native_zoo_detection as adapter
from photo_revival.native_zoo_detection import NativeZooScratchDetector, _load

OUT = exp.OUT
NAMES = {"segformer_b0": "SegFormer-B0", "unetpp_r18": "U-Net++ / ResNet18", "deeplabv3p_mobile": "DeepLabv3+ / MobileNetV3", "hrnet_w18": "HRNet-W18 Small"}
GROUP_NAMES = {"thin_bright": "细亮长线", "thin_dark": "细暗长线", "thick_bright": "粗亮长线", "thick_dark": "粗暗长线", "weak_bright": "弱亮长线", "weak_dark": "弱暗长线", "short_bright": "短亮细痕", "short_dark": "短暗细痕", "broken_bright": "断续亮痕", "broken_dark": "断续暗痕", "faint_bright": "细碎弱亮痕", "faint_dark": "细碎弱暗痕"}
DETAIL_BOXES = {"damaged_obvious_000759": (260, 190, 600, 710), "damaged_obvious_000803": (235, 140, 650, 750)}
GATE_NAMES = {"development_eligible": "开发约束", "fragment_precision90": "短碎精确率90%", "legacy_precision95": "长线精确率95%",
              "normal_fp_budget": "标注外误选预算", "control_budget": "参考图选中预算", "fragment_recall_gain3points": "短碎召回提高3个百分点",
              "legacy_recall_drop_at_most1point": "长线召回下降不超过1个百分点", "whole_Telea_mse_no_worse": "整图修复误差不增加", "normal_Telea_mse_no_worse": "正常区修复误差不增加"}


def load(arm, device="cuda"):
    frozen = exp.read(OUT / "frozen_selections.json")[arm]
    assert exp.sha(OUT / arm / "best.pt") == frozen["checkpoint_sha256"]
    assert exp.sha(OUT / arm / "selection.json") == frozen["selection_sha256"]
    return exp.load(arm, OUT / arm / "best.pt", device).requires_grad_(False)


def summarize_repairs(cases):
    def group_summary(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in ("input_mse", "whole_mse", "normal_mse", "scratch_mse")}
    damaged = [r for r in cases if not r["control"]]
    return {"all": group_summary(damaged), "legacy": group_summary([r for r in damaged if r["group"] in exp.base.GROUPS]),
            "fragments": group_summary([r for r in damaged if r["group"] in exp.NEW_GROUPS]),
            "control_mse": float(np.mean([r["whole_mse"] for r in cases if r["control"]]))}


def repair_cases(arm, rows, threshold):
    cases = []
    for index, row in enumerate(rows, 1):
        sid = row["id"]
        original, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
        with np.load(OUT / arm / "confirmation/scores" / f"{sid}.npz") as saved:
            mask = (saved["score"] >= threshold).astype(np.uint8) * 255
        restored = repair(original, mask)
        folder = OUT / arm / "confirmation/outputs" / sid
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(folder / "mask.png")
        Image.fromarray(restored).save(folder / "repair.png")
        record = {k: row[k] for k in ("id", "source_id", "group", "control")}
        record.update(input_mse=mse(original, clean), whole_mse=mse(restored, clean), mask_sha256=exp.sha(folder / "mask.png"), repair_sha256=exp.sha(folder / "repair.png"))
        if not row["control"]:
            truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
            record.update(normal_mse=mse(restored, clean, ~truth & ~ignore), scratch_mse=mse(restored, clean, truth))
        cases.append(record)
        if index % 200 == 0:
            print(arm, "fixed Telea", index, "/", len(rows), flush=True)
    return {"cases": cases, **summarize_repairs(cases)}


def gate(arms, arm):
    a, b = arms["segformer_b0"], arms[arm]
    old, new = a["metrics"], b["metrics"]
    limits = exp.read(OUT / "comparison_rules.json")["candidate_gates"]
    return {"development_eligible": exp.read(OUT / arm / "selection.json")["eligible"],
            "fragment_precision90": new["fragments"]["rates"]["precision"] >= limits["confirmation_fragment_precision_floor"],
            "legacy_precision95": new["legacy"]["rates"]["precision"] >= limits["confirmation_legacy_precision_floor"],
            "normal_fp_budget": new["rates"]["normal_fpr"] <= limits["normal_fpr_budget"], "control_budget": new["control_area"] <= limits["control_area_budget"],
            "fragment_recall_gain3points": new["fragments"]["source_macro_recall"] >= old["fragments"]["source_macro_recall"] + limits["fragment_source_recall_gain"],
            "legacy_recall_drop_at_most1point": new["legacy"]["source_macro_recall"] >= old["legacy"]["source_macro_recall"] - limits["legacy_source_recall_drop_limit"],
            "whole_Telea_mse_no_worse": b["repairs"]["all"]["whole_mse"] <= a["repairs"]["all"]["whole_mse"],
            "normal_Telea_mse_no_worse": b["repairs"]["all"]["normal_mse"] <= a["repairs"]["all"]["normal_mse"]}


def paired_sources(arms, arm):
    def values(method):
        r = arms[method]
        key = str(r["threshold"])
        records = [x for x in r["records"] if x["group"] in exp.NEW_GROUPS]
        sources = sorted({x["source_id"] for x in records})
        repairs = [x for x in r["repairs"]["cases"] if not x["control"]]
        return {sid: [exp.base.rates(exp.base.summed([x["curve"][key] for x in records if x["source_id"] == sid]))["recall"],
                      float(np.mean([x["whole_mse"] for x in repairs if x["source_id"] == sid])),
                      float(np.mean([x["normal_mse"] for x in repairs if x["source_id"] == sid]))] for sid in sources}
    a, b = values("segformer_b0"), values(arm)
    differences = np.array([np.array(b[s]) - np.array(a[s]) for s in a])
    rng = np.random.default_rng(exp.SEED)
    draws = differences[rng.integers(0, len(a), (4000, len(a)))].mean(axis=1)
    return {"fragment_recall_source_wins": int((differences[:, 0] > 0).sum()), "mean_differences": differences.mean(axis=0).tolist(),
            "columns": ["fragment_source_recall", "whole_Telea_MSE", "normal_Telea_MSE"],
            "conditional_source_bootstrap95": np.quantile(draws, [.025, .975], axis=0).T.tolist(),
            "limits": "Conditional on selected checkpoint/threshold and synthetic generator; excludes model selection, historical reuse and single-seed uncertainty"}


def confirm():
    import torch
    exp.configure()
    p = exp.check()
    assert not (OUT / "confirmation.json").exists(), "Preserve completed confirmation"
    assert exp.sha(OUT / "comparison_rules.json") == (OUT / "comparison_rules.sha256").read_text().strip()
    frozen = exp.read(OUT / "frozen_selections.json")
    opening = {"protocol_sha256": exp.sha(OUT / "protocol.json"), "frozen_selections_sha256": exp.sha(OUT / "frozen_selections.json"),
               "evaluation_script_sha256": exp.sha(__file__), "adapter_sha256": exp.sha(adapter.__file__),
               "comparison_rules_sha256": exp.sha(OUT / "comparison_rules.json"), "sources": 54, "images": 702}
    if (OUT / "confirmation_opening.json").exists():
        assert exp.read(OUT / "confirmation_opening.json") == opening
    else:
        exp.write(OUT / "confirmation_opening.json", opening)
    arms = {}
    for arm in exp.ARMS:
        path = OUT / arm / "confirmation/result.json"
        if path.exists():
            arms[arm] = exp.read(path)
            continue
        model = load(arm)
        threshold = frozen[arm]["threshold"]
        points = tuple(sorted({threshold, frozen[arm]["precision95_threshold"]}))
        speed_input = exp.models.tensor(exp.rgb(p["evaluation"]["development"][0]["files"]["input"]["path"]), "cuda")
        with torch.inference_mode():
            for _ in range(5):
                model(speed_input)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(20):
                model(speed_input)
            torch.cuda.synchronize()
        latency = (time.perf_counter() - started) * 1000 / 20
        print("Confirming", arm, "threshold", threshold, "GPUms512", round(latency, 2), flush=True)
        records = exp.evaluate(model, p["evaluation"]["confirmation"], score_dir=OUT / arm / "confirmation/scores", thresholds=points)
        repairs = repair_cases(arm, p["evaluation"]["confirmation"], threshold)
        metrics = exp.aggregate(records, threshold)
        secondary = {"eligible_on_development": frozen[arm]["precision95_eligible"], "threshold": frozen[arm]["precision95_threshold"],
                     "metrics": exp.aggregate(records, frozen[arm]["precision95_threshold"])}
        arms[arm] = {"threshold": threshold, "epoch": exp.read(OUT / arm / "selection.json")["epoch"], "metrics": metrics,
                     "records": records, "repairs": repairs, "precision95": secondary, "runtime": exp.read(OUT / arm / "runtime.json"),
                     "gpu_forward_ms_native512": latency, "latency_scope": "Strict FP32 single512 tensor,20 forwards after5 warmups; no IO/tiling/startup",
                     "checkpoint_sha256": frozen[arm]["checkpoint_sha256"]}
        exp.write(path, arms[arm])
        print(arm, "new P/R", metrics["fragments"]["rates"]["precision"], metrics["fragments"]["source_macro_recall"], "old R", metrics["legacy"]["source_macro_recall"], "repair MSE", repairs["all"]["whole_mse"], flush=True)
        del model, speed_input
        gc.collect()
        torch.cuda.empty_cache()
    gates = {arm: gate(arms, arm) for arm in exp.ARMS if arm != "segformer_b0"}
    comparisons = {arm: paired_sources(arms, arm) for arm in exp.ARMS if arm != "segformer_b0"}
    exp.write(OUT / "confirmation.json", {"arms": arms, "gate_clauses": gates, "source_comparisons": comparisons,
                                          "synthetic_gate_passed": {a: all(g.values()) for a, g in gates.items()}, "product_default_changed": False})
    exp.write(OUT / "status.json", {"status": "confirmed", "product_default_changed": False})


def export_config(arm):
    p, frozen = exp.check(), exp.read(OUT / "frozen_selections.json")[arm]
    config = {"schema": "native512_detector_zoo_research_v1", "arm": arm, "threshold": frozen["threshold"],
              "checkpoint": str(OUT / arm / "best.pt"), "checkpoint_sha256": frozen["checkpoint_sha256"],
              "protocol": str(OUT / "protocol.json"), "protocol_sha256": exp.sha(OUT / "protocol.json"),
              "model_implementation_sha256": p["model_implementation_sha256"], "line_models_sha256": p["line_models_sha256"],
              "resize": False, "tile_size": 512, "stride": 384, "research_only": True, "real_validation": "Qualitative only; no real pixel truth"}
    path = OUT / f"{arm}_research_detector.json"
    exp.write(path, config)
    if frozen["precision95_eligible"]:
        exp.write(OUT / f"{arm}_precision95_research_detector.json", {**config, "threshold": frozen["precision95_threshold"],
                  "operating_point": "Supplementary development both-family precision95, actual confirmation precision reported separately"})
    return path


def real_review():
    import torch
    exp.configure()
    p = exp.check()
    assert (OUT / "confirmation.json").exists()
    assert not (OUT / "real_review/records.json").exists(), "Preserve completed real review"
    configs = {a: export_config(a) for a in exp.ARMS}
    records = []
    for row in p["real_cohort"]:
        assert exp.sha(row["path"]) == row["sha256"]
        original = exp.rgb(row["path"])
        folder = OUT / "real_review" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["path"], folder / "input.png")
        record = {**row, "shape": list(original.shape), "methods": {}}
        for arm, config in configs.items():
            detector = NativeZooScratchDetector(config, "cuda")
            detail = detector.detect_with_details(original)
            restored = repair(original, detail.mask)
            Image.fromarray(detail.mask).save(folder / f"{arm}_mask.png")
            Image.fromarray(overlay(original, detail.mask)).save(folder / f"{arm}_overlay.png")
            Image.fromarray(restored).save(folder / f"{arm}_repair.png")
            np.savez_compressed(folder / f"{arm}_score.npz", score=detail.score)
            record["methods"][arm] = {"coverage": float((detail.mask > 0).mean()), "metadata": detail.metadata,
                                      "mask_sha256": exp.sha(folder / f"{arm}_mask.png"), "repair_sha256": exp.sha(folder / f"{arm}_repair.png")}
        records.append(record)
        h, w = original.shape[:2]
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
        crops = [((0, 0, w, h), "comparison.png")]
        if row["id"] in DETAIL_BOXES:
            crops.append((DETAIL_BOXES[row["id"]], "native_detail.png"))
        for box, filename in crops:
            cw, ch = box[2] - box[0], box[3] - box[1]
            board = Image.new("RGB", (cw * 4, (ch + 28) * 2), (18, 28, 38))
            draw = ImageDraw.Draw(board)
            for i, arm in enumerate(exp.ARMS):
                for j, kind in enumerate(("overlay", "repair")):
                    draw.text((i * cw + 5, j * (ch + 28) + 3), NAMES[arm] + (" 检测" if j == 0 else " Telea"), font=font, fill="white")
                    board.paste(Image.open(folder / f"{arm}_{kind}.png").crop(box), (i * cw, j * (ch + 28) + 28))
            board.save(folder / filename)
        print("Real review", row["id"], {a: round(v["coverage"], 5) for a, v in record["methods"].items()}, flush=True)
    exp.write(OUT / "real_review/records.json", records)
    _load.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


STYLE = "body{font:17px system-ui,'Microsoft YaHei',sans-serif;background:#10202a;color:#edf4f7;margin:0}main{max-width:1600px;margin:auto;padding:28px}a{color:#8be3f5}p{line-height:1.75}table{border-collapse:collapse;width:100%}.scroll{overflow:auto}td,th{border-bottom:1px solid #435768;text-align:left;padding:10px;white-space:nowrap}article{padding:22px 0;border-top:1px solid #435768}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}figure{margin:0}img{max-width:100%;height:auto}.note{background:#244451;padding:16px}.warn{color:#ffc38b}summary{padding:12px;cursor:pointer}@media(max-width:850px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}main{padding:14px}}"


def plot_learning():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    plt.rcParams["font.family"] = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for arm, color in zip(exp.ARMS, ("#557da1", "#b66535", "#3a9368", "#925bb3")):
        rows = exp.read(OUT / arm / "learning_curve.json")
        for ax, family in zip(axes, ("fragments", "legacy")):
            ax.plot([r["epoch"] for r in rows], [r["metrics"][family]["source_macro_recall"] * 100 for r in rows], "o-", markersize=3, color=color, label=NAMES[arm])
    for ax, title in zip(axes, ("短碎划痕", "原有长划痕")):
        ax.set(title=title, xlabel="训练轮数", ylabel="开发集来源平均召回（%）", ylim=(0, 100), xticks=[1, 5, 10, 15, 20])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("四种检测方法：相同样本、训练预算和分类精确率约束")
    fig.savefig(OUT / "learning_curves.png", dpi=160)
    plt.close(fig)


def synthetic_examples():
    """Input/group-selected native crops, not chosen using model responses."""
    p = exp.check()
    rows = [next(r for r in p["evaluation"]["confirmation"] if r["group"] == group)
            for group in ("thin_dark", "weak_bright", "short_bright", "faint_dark")]
    folder = OUT / "examples"
    folder.mkdir(exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    names = {"segformer_b0": "SegFormer", "unetpp_r18": "U-Net++", "deeplabv3p_mobile": "DeepLabv3+", "hrnet_w18": "HRNet"}
    examples = []
    box = (128, 128, 384, 384)
    for row in rows:
        image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
        truth = exp.gray(row["files"]["truth"]["path"])
        panels = [[("输入", image), ("注入真值", overlay(image, truth, (35, 235, 90)))], [("参考", clean), ("输入", image)]]
        for arm in exp.ARMS:
            output = OUT / arm / "confirmation/outputs" / row["id"]
            panels[0].append((names[arm] + " 检测", overlay(image, exp.gray(output / "mask.png"))))
            panels[1].append((names[arm] + " Telea", exp.rgb(output / "repair.png")))
        board = Image.new("RGB", (6 * 256, 2 * 284), (18, 28, 38))
        draw = ImageDraw.Draw(board)
        for j, parts in enumerate(panels):
            for i, (name, array) in enumerate(parts):
                draw.text((i * 256 + 4, j * 284 + 3), name, font=font, fill="white")
                board.paste(Image.fromarray(array).crop(box), (i * 256, j * 284 + 28))
        path = folder / f'{row["id"]}.png'
        board.save(path)
        examples.append({"id": row["id"], "group": row["group"], "native_crop": list(box), "path": str(path), "sha256": exp.sha(path), "input": row["files"]["input"]["path"]})
    exp.write(folder / "manifest.json", {"selection": "First confirmation source in each of4predeclared groups, fixed middle256crop; no score-based selection", "inference_uses_truth": False, "metric_computation_uses_truth": True, "truth_overlay_for_display": True, "examples": examples})
    return examples


def report():
    plot_learning()
    examples = synthetic_examples()
    result = exp.read(OUT / "confirmation.json")
    arms = result["arms"]
    observations = exp.read(OUT / "real_review/observations.json") if (OUT / "real_review/observations.json").exists() else {"summary": "真实图尚待目视复核，不能据合成分数验收。", "cases": {}}
    detection, restoration, supplementary = [], [], []
    for arm in exp.ARMS:
        r, run = arms[arm], arms[arm]["runtime"]
        m = r["metrics"]
        new, old = m["fragments"], m["legacy"]
        detection.append(f'<tr><td>{NAMES[arm]}</td><td title="{run["parameters"]:,}个">{run["parameters"]/1e4:.0f}万</td><td>{r["epoch"]}</td><td>{r["threshold"]}</td><td>{new["rates"]["precision"]:.2%}</td><td>{new["source_macro_recall"]:.2%}</td><td>{new["rates"]["f1"]:.2%}</td><td>{old["rates"]["precision"]:.2%}</td><td>{old["source_macro_recall"]:.2%}</td></tr>')
        restored = r["repairs"]
        restoration.append(f'<tr><td>{NAMES[arm]}</td><td>{restored["all"]["whole_mse"]:.4f}</td><td>{restored["all"]["normal_mse"]:.4f}</td><td>{restored["fragments"]["whole_mse"]:.4f}</td><td>{restored["fragments"]["normal_mse"]:.4f}</td><td>{m["rates"]["normal_fpr"]:.4%}</td><td>{m["control_area"]:.4%}</td><td>{r["gpu_forward_ms_native512"]:.1f}ms</td><td>{run["peak_reserved_GiB"]:.2f}GiB</td></tr>')
        second = r["precision95"]
        ns, os = second["metrics"]["fragments"], second["metrics"]["legacy"]
        supplementary.append(f'<tr><td>{NAMES[arm]}</td><td>{"可用" if second["eligible_on_development"] else "开发不达标，仅诊断"}</td><td>{second["threshold"]}</td><td>{ns["rates"]["precision"]:.2%}</td><td>{ns["source_macro_recall"]:.2%}</td><td>{os["rates"]["precision"]:.2%}</td><td>{os["source_macro_recall"]:.2%}</td></tr>')
    def table(header, rows):
        return '<div class="scroll"><table><tr>' + "".join(f"<th>{s}</th>" for s in header) + "</tr>" + "".join(rows) + "</table></div>"
    t1 = table(("检测器", "完整参数", "选中轮次", "阈值", "短碎精确率", "短碎来源召回", "短碎F1", "长线精确率", "长线来源召回"), detection)
    t2 = table(("检测器", "整图MSE↓", "正常区MSE↓", "短碎图MSE↓", "短碎图正常区MSE↓", "标注外误选", "参考图选中", "512 GPU前向", "训练峰值预留"), restoration)
    t3 = table(("检测器", "开发双95档", "阈值", "短碎精确率", "短碎来源召回", "长线精确率", "长线来源召回"), supplementary)
    groups = table(("划痕类型", *(NAMES[a] for a in exp.ARMS)), ["<tr><td>" + GROUP_NAMES[g] + "</td>" + "".join(f'<td>{arms[a]["metrics"]["group_rates"][g]["recall"]:.2%}</td>' for a in exp.ARMS) + "</tr>" for g in exp.GROUPS])
    gates = "".join(f'<li>{NAMES[a]}：{"全部通过" if all(v.values()) else "未全部通过"}（未通过：{html.escape("、".join(GATE_NAMES[k] for k, ok in v.items() if not ok)) or "无"}）</li>' for a, v in result["gate_clauses"].items())
    warm = exp.read(exp.data.OUT / "confirmation.json")["arms"]["mixed_fragments"]
    family = exp.read(exp.data.OUT / "family_metrics_diagnostic.json")["arms"]["mixed_fragments"]["fragments"]
    summary = html.escape(observations["summary"])
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四种划痕检测器同条件对比</title><style>{STYLE}</style><main><h1>四种划痕检测器同条件对比</h1><p class="note">{summary}</p><p>流程固定：受损照片 → 自动检测掩码 → Telea修复（半径3，掩码外不改动）。四组都从各自ImageNet编码器和新建划痕输出头开始，原生512 RGB，同571个训练来源、相同增强/随机种子/损失/学习率规则，固定20轮、各11,420次更新。每组最佳轮次与阈值仅在12个开发来源上选择。</p><p>固定54个确认来源，共648张合成受损图＋54张参考控制图，包含原六类长线和新增六类短、断续、细弱亮/暗划痕。这些背景在历史实验中已被观察，不能称全新盲测。标签只精确描述新增合成损伤，参考图可能仍有原生损伤。</p><p><a href="real_review/index.html">查看7张真实照片检测与修复</a> · <a href="protocol.json">冻结训练方案</a> · <a href="comparison_rules.json">确认判断规则</a> · <a href="confirmation.json">完整结果</a> · <a href="verification.json">独立复核</a></p><h2>检测结果</h2><p>开发主档要求长线精确率≥95%、短碎精确率≥90%，并满足标注外误选≤0.2%、参考图选中≤0.1%，最大化新旧两类来源召回的等权平均。确认集精确率可能低于开发门槛，实际数值全部保留。参数包含完整检测头；召回按来源平均，精确率/F1按该类型合并像素。</p>{t1}<h2>固定Telea修复与资源开销</h2>{t2}<p>MSE越低越好。正常区指新增划痕标签外、忽略区域之外，并非人工确认的真实无损区。GPU前向为相同设备上预热5次后20次单512张量的严格FP32平均，仅计算模型，不含读图/裁块/启动；训练预留显存与参数量不等价。相同更新数也不等于相同计算量或充分收敛。</p><h2>更严格的双95%补充档</h2><p>在各自已选权重上，仅用开发集固定另一个阈值，要求新旧两类精确率均≥95%。本表只作补充，不改变主判断或修复图。</p>{t3}<h2>各类合并像素召回</h2>{groups}<h2>训练曲线</h2><a href="learning_curves.png"><img src="learning_curves.png" alt="开发集学习曲线"></a><p>{' · '.join(f'<a href="{a}/learning_curve.json">{NAMES[a]}逐轮记录</a>' for a in exp.ARMS)}</p><h2>预设合成门槛</h2><p>相对本轮同预算SegFormer，要求短碎召回增加至少3个百分点、长线召回下降不超过1个百分点，两项分类精确率和误选预算达标，整图及正常区修复MSE不增加。所有条款原样保留，合成通过也不代表真实照片已经合格。</p><ul>{gates}</ul><h2>历史热启动候选仅供背景</h2><p>上一轮SegFormer补强候选：短碎来源召回{warm["metrics"]["fragment_source_recall"]:.2%}、短碎精确率{family["precision"]:.2%}、Telea整图MSE {warm["repairs"]["all"]["whole_mse"]:.4f}。该候选的训练经历和阈值选择约束不同，未参与本轮四组胜负判断。</p><h2>方法范围</h2><p>本地适配的U-Net++采用ResNet18编码器、密集嵌套解码和原分辨率细节分支，没有辅助深监督；DeepLabv3+采用MobileNetV3编码器、紧凑ASPP和细节分支；HRNet保留多分辨率特征并接新输出头。输出头使用GroupNorm，CNN编码器的BatchNorm统计/参数固定。各自预训练配方和归一化类型不同，属于完整方法比较，不能将差异全部归因于架构。</p><p>方法来源：<a href="https://arxiv.org/abs/1807.10165">U-Net++</a> · <a href="https://arxiv.org/abs/1802.02611">DeepLabv3+</a> · <a href="https://github.com/HRNet/HRNet-Image-Classification">HRNet</a>。本页结果来自本地实验，不是论文中的官方划痕成绩。</p><p>单种子、固定预算、同一合成生成器和历史背景复用仍有限制。7张真实图没有像素真值，只能目视查看漏检与可疑结构选中；产品默认未修改。</p></main></html>'''
    examples_html = '<h2>固定合成样例的原生像素局部</h2><p>每类取确认顺序第一个来源，固定中央256×256、不缩放；按输入/类型预定，不按模型好坏挑图。这里只裁切展示，完整512图参与检测和评分，绿色为注入真值、红色为自动预测。</p>' + "".join(f'<article><h3>{GROUP_NAMES[r["group"]]} · {html.escape(r["id"])}</h3><a href="examples/{r["id"]}.png"><img loading="lazy" src="examples/{r["id"]}.png"></a></article>' for r in examples)
    page = page.replace('<h2>训练曲线</h2>', examples_html + '<h2>训练曲线</h2>')
    (OUT / "index.html").write_text(page, encoding="utf-8")
    cards = []
    for row in exp.read(OUT / "real_review/records.json"):
        sid = row["id"]
        figures = ""
        for kind, label in (("overlay", "检测"), ("repair", "Telea")):
            figures += '<div class="grid">' + "".join(f'<figure><figcaption>{NAMES[a]} {label}（{arms[a]["threshold"]}）</figcaption><a href="{sid}/{a}_{kind}.png" target="_blank"><img loading="lazy" src="{sid}/{a}_{kind}.png"></a></figure>' for a in exp.ARMS) + "</div>"
        note = html.escape(observations["cases"].get(sid, "待目视复核"))
        coverage = "；".join(f'{NAMES[a]} {row["methods"][a]["coverage"]:.2%}' for a in exp.ARMS)
        detail = f' · <a href="{sid}/native_detail.png">原生像素人像局部对照</a>' if sid in DETAIL_BOXES else ""
        cards.append(f'<article><h2>{sid}</h2><p>{note}</p><p>选中面积：{coverage}。面积仅作描述，不能视为准确率。</p><p><a href="{sid}/input.png" target="_blank">原图 {row["shape"][1]}×{row["shape"][0]}</a> · <a href="{sid}/comparison.png">完整拼图</a>{detail}</p>{figures}</article>')
    realpage = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四种检测器真实照片对照</title><style>{STYLE}</style><main><h1>真实照片：四种检测器 → Telea</h1><p class="note">{summary}</p><p>7张历史观察图、无真实像素真值。四组权重/阈值均先用合成开发集冻结，原生512重叠裁块、步长384、不缩放、没有手绘掩码。点击图片可看原尺寸。</p><p><a href="../index.html">合成确认结果</a> · <a href="observations.json">目视记录</a> · <a href="records.json">输入/模型记录</a></p>{"".join(cards)}</main></html>'
    (OUT / "real_review/index.html").write_text(realpage, encoding="utf-8")
    print("Reports written", OUT / "index.html", flush=True)


def verify():
    import torch
    from html.parser import HTMLParser
    from urllib.parse import unquote, urlsplit
    exp.configure()
    p, result = exp.check(), exp.read(OUT / "confirmation.json")
    assert exp.sha(OUT / "preflight.json") == p["preflight_sha256"]
    assert exp.sha(OUT / "training_script_snapshot.py") == p["training_script_sha256"]
    opening = exp.read(OUT / "confirmation_opening.json")
    assert exp.sha(OUT / "frozen_selections.json") == opening["frozen_selections_sha256"]
    assert exp.sha(__file__) == opening["evaluation_script_sha256"] and exp.sha(adapter.__file__) == opening["adapter_sha256"]
    assert exp.sha(OUT / "comparison_rules.json") == opening["comparison_rules_sha256"]
    expected = [job for epoch in range(1, exp.EPOCHS + 1) for _, job in exp.schedule(epoch, p["train"])]
    assert len(expected) == 11420
    for key in ("source_id", "content_group", "clean_sha256"):
        values = [{r[key] for r in rows} for rows in (p["train"], p["evaluation"]["development"], p["evaluation"]["confirmation"])]
        assert not values[0] & values[1] and not values[0] & values[2] and not values[1] & values[2]
    exact_pairs = 0
    for rows in p["evaluation"].values():
        for row in rows:
            assert exp.sha(row["clean_path"]) == row["clean_sha256"]
            for asset in row["files"].values():
                assert exp.sha(asset["path"]) == asset["sha256"]
            if not row["control"]:
                damaged, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
                diff = np.max(np.abs(damaged.astype(np.int16) - clean.astype(np.int16)), axis=2)
                truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
                assert np.array_equal(truth, diff >= 3) and not np.any(truth & ignore)
                assert not np.any(diff[~truth & ~ignore])
                exact_pairs += 1
    replayed, max_difference, counts = 0, 0., {}
    adapter_parity, cpu_flips = {}, {}
    for arm in exp.ARMS:
        frozen = exp.read(OUT / "frozen_selections.json")[arm]
        choice = exp.read(OUT / arm / "selection.json")
        development = exp.read(OUT / arm / "development/records.json")
        assert exp.select(development) == {k: v for k, v in choice.items() if k != "epoch"}
        secondary = exp.read(OUT / arm / "precision95_selection.json")
        assert exp.select(development, .95) == secondary
        history, logs = exp.read(OUT / arm / "learning_curve.json"), exp.read(OUT / arm / "training_log.json")
        assert len(history) == 20 and len(logs) == len(expected)
        assert max(history, key=lambda r: tuple(r["rank"]))["epoch"] == choice["epoch"]
        for job, logged in zip(expected, logs):
            assert all(job[k] == logged[k] for k in job)
        r = result["arms"][arm]
        assert exp.aggregate(r["records"], choice["threshold"]) == r["metrics"]
        assert exp.aggregate(r["records"], frozen["precision95_threshold"]) == r["precision95"]["metrics"]
        assert summarize_repairs(r["repairs"]["cases"]) == {k: v for k, v in r["repairs"].items() if k != "cases"}
        for row, record, restored_record in zip(p["evaluation"]["confirmation"], r["records"], r["repairs"]["cases"]):
            sid = row["id"]
            assert sid == record["id"] == restored_record["id"]
            folder = OUT / arm / "confirmation/outputs" / sid
            score_path = OUT / arm / "confirmation/scores" / f"{sid}.npz"
            assert exp.sha(score_path) == record["score_sha256"]
            with np.load(score_path) as saved:
                score = saved["score"]
            original, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
            mask, restored = exp.gray(folder / "mask.png"), exp.rgb(folder / "repair.png")
            assert np.array_equal(mask, (score >= choice["threshold"]).astype(np.uint8) * 255)
            assert np.array_equal(restored, repair(original, mask)) and np.array_equal(restored[mask == 0], original[mask == 0])
            assert exp.sha(folder / "mask.png") == restored_record["mask_sha256"] and exp.sha(folder / "repair.png") == restored_record["repair_sha256"]
            assert mse(restored, clean) == restored_record["whole_mse"] and mse(original, clean) == restored_record["input_mse"]
            if not row["control"]:
                truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
                for threshold in {choice["threshold"], frozen["precision95_threshold"]}:
                    assert exp.base.counts(score >= threshold, truth, ignore) == record["curve"][str(threshold)]
                assert mse(restored, clean, ~truth & ~ignore) == restored_record["normal_mse"] and mse(restored, clean, truth) == restored_record["scratch_mse"]
            else:
                assert all(int((score >= t).sum()) == record["selected"][str(t)] for t in {choice["threshold"], frozen["precision95_threshold"]})
            replayed += 1
        model = load(arm, "cpu")
        parameters = sum(v.numel() for v in model.parameters())
        assert parameters == r["runtime"]["parameters"] == exp.read(OUT / "preflight.json")["arms"][arm]["parameters"]
        counts[arm] = parameters
        initial = torch.load(OUT / arm / "initial.pt", map_location="cpu", weights_only=True)["state_dict"]
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                for key, value in module.state_dict().items():
                    assert torch.equal(value, initial[f"{name}.{key}"])
        cpu_flips[arm] = 0
        for row in p["evaluation"]["confirmation"][-2:]:
            with torch.inference_mode():
                score = model(exp.models.tensor(exp.rgb(row["files"]["input"]["path"]))).sigmoid()[0, 0].numpy()
            with np.load(OUT / arm / "confirmation/scores" / f'{row["id"]}.npz') as saved:
                max_difference = max(max_difference, float(np.abs(score - saved["score"]).max()))
                cpu_flips[arm] += int(((score >= choice["threshold"]) != (saved["score"] >= choice["threshold"])).sum())
        del model, initial
        sample = p["evaluation"]["confirmation"][0]
        detail = NativeZooScratchDetector(OUT / f"{arm}_research_detector.json", "cuda").detect_with_details(exp.rgb(sample["files"]["input"]["path"]))
        with np.load(OUT / arm / "confirmation/scores" / f'{sample["id"]}.npz') as saved:
            difference = float(np.abs(detail.score - saved["score"]).max())
            assert difference < 1e-6 and np.array_equal(detail.mask, (saved["score"] >= choice["threshold"]).astype(np.uint8) * 255)
        adapter_parity[arm] = {"maximum_score_difference": difference, "mask_identical": True}
        if arm != "segformer_b0":
            assert gate(result["arms"], arm) == result["gate_clauses"][arm]
            assert all(result["gate_clauses"][arm].values()) == result["synthetic_gate_passed"][arm]
            assert paired_sources(result["arms"], arm) == result["source_comparisons"][arm]
        _load.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        print("Verified", arm, len(r["records"]), "synthetic repairs and matched11420updates", flush=True)
    assert max_difference < .001
    real_count = 0
    for record in exp.read(OUT / "real_review/records.json"):
        folder = OUT / "real_review" / record["id"]
        original = exp.rgb(folder / "input.png")
        assert exp.sha(folder / "input.png") == record["sha256"]
        for arm, item in record["methods"].items():
            mask, restored = exp.gray(folder / f"{arm}_mask.png"), exp.rgb(folder / f"{arm}_repair.png")
            with np.load(folder / f"{arm}_score.npz") as saved:
                assert np.array_equal(mask, (saved["score"] >= item["metadata"]["threshold"]).astype(np.uint8) * 255)
            assert mask.shape == original.shape[:2] and np.array_equal(restored, repair(original, mask)) and np.array_equal(restored[mask == 0], original[mask == 0])
            assert exp.sha(folder / f"{arm}_mask.png") == item["mask_sha256"] and exp.sha(folder / f"{arm}_repair.png") == item["repair_sha256"]
            real_count += 1
    for length in (1, 128, 511, 512, 513, 767, 1024, 1500):
        covered = np.zeros(max(512, length), bool)
        for x in NativeZooScratchDetector.positions(max(512, length)):
            covered[x:x + 512] = True
        assert covered[:length].all()
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ("src", "href") and value and not urlsplit(value).scheme:
                    self.items.append(value)
    resources = 0
    for path in (OUT / "index.html", OUT / "real_review/index.html"):
        parser = Links()
        parser.items = []
        parser.feed(path.read_text(encoding="utf-8"))
        for link in parser.items:
            target = (path.parent / unquote(urlsplit(link).path)).resolve()
            if target == OUT / "verification.json":
                continue
            assert target.is_file(), target
            resources += 1
    exp.write(OUT / "verification.json", {"status": "passed", "parameters": counts, "updates_each_arm": 11420,
                 "source_disjoint": True, "exact_injected_pairs": exact_pairs, "synthetic_repairs_replayed": replayed,
                 "real_repairs_replayed": real_count, "CPU_forwards": 8, "strict_CPU_GPU_max_score_difference": max_difference,
                 "CPU_sample_primary_threshold_flip_pixels": cpu_flips,
                 "native_adapter_parity": adapter_parity, "frozen_BN_unchanged": True, "native_tiling_coverage": True,
                 "outside_masks_unchanged": True, "report_local_resources": resources,
                 "reports_sha256": {"main": exp.sha(OUT / "index.html"), "real": exp.sha(OUT / "real_review/index.html")}, "product_default_changed": False})
    print("Verification passed", replayed, "synthetic", real_count, "real", "CPU/GPU", max_difference, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("confirm", "real", "report", "verify"))
    {"confirm": confirm, "real": real_review, "report": report, "verify": verify}[parser.parse_args().action]()
