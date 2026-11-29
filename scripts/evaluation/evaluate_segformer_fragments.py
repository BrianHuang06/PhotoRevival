"""Frozen confirmation, native real-photo review and verification of fragments."""
from __future__ import annotations
import argparse
import gc
import html
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import refine_segformer_fragments as exp
from scripts.training import compare_segformer_scratch_lines as base
from scripts.evaluation.confirm_segformer_scratch_lines import repair, mse, overlay
from photo_revival.native_line_method_detection import NativeLineMethodDetector, _load
from photo_revival import line_method_models as models

OUT = exp.OUT
NAMES = {"frozen_v1": "上一版 SegFormer", "continued_lines": "原线条继续训练", "mixed_fragments": "加入短碎划痕"}
GROUP_NAMES = {"thin_bright": "细亮长线", "thin_dark": "细暗长线", "thick_bright": "粗亮长线", "thick_dark": "粗暗长线", "weak_bright": "弱亮长线", "weak_dark": "弱暗长线", "short_bright": "短亮细痕", "short_dark": "短暗细痕", "broken_bright": "断续亮痕", "broken_dark": "断续暗痕", "faint_bright": "细碎弱亮痕", "faint_dark": "细碎弱暗痕"}
GATE_NAMES = {"eligible_on_development": "开发集满足预设精确率与误检约束", "confirmation_precision95": "确认精确率至少95%",
              "normal_fp_budget": "标注外误选不超过0.2%", "control_area_budget": "参考图选中不超过0.1%",
              "fragment_recall_gain_3points": "相对继续原训练，短碎线召回至少增加3个百分点",
              "legacy_recall_drop_at_most1point": "原长线召回下降不超过1个百分点",
              "whole_Telea_mse_no_worse": "整图修复误差不增加", "normal_Telea_mse_no_worse": "正常区修复误差不增加"}
DETAIL_BOXES = {"damaged_obvious_000759": (260, 190, 600, 710),
                "damaged_obvious_000803": (235, 140, 650, 750)}


def load(arm, device="cuda"):
    frozen = exp.read(OUT / "frozen_selections.json")[arm]
    assert exp.sha(OUT / arm / "best.pt") == frozen["checkpoint_sha256"]
    assert exp.sha(OUT / arm / "selection.json") == frozen["selection_sha256"]
    return exp.load_checkpoint(OUT / arm / "best.pt", device).requires_grad_(False)


def repairs(arm, rows, records, threshold):
    cases = []
    for row, record in zip(rows, records):
        assert row["id"] == record["id"]
        sid = row["id"]
        source, damaged = exp.rgb(row["clean_path"]), exp.rgb(row["files"]["input"]["path"])
        with np.load(OUT / arm / "confirmation/scores" / f"{sid}.npz") as saved:
            mask = (saved["score"] >= threshold).astype(np.uint8) * 255
        restored = repair(damaged, mask)
        folder = OUT / arm / "confirmation/outputs" / sid
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(folder / "mask.png")
        Image.fromarray(restored).save(folder / "repair.png")
        item = {"id": sid, "source_id": row["source_id"], "group": row["group"], "control": row["control"],
                "input_mse": mse(damaged, source), "whole_mse": mse(restored, source),
                "mask_sha256": exp.sha(folder / "mask.png"), "repair_sha256": exp.sha(folder / "repair.png")}
        if not row["control"]:
            truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
            item["normal_mse"] = mse(restored, source, ~truth & ~ignore)
            item["scratch_mse"] = mse(restored, source, truth)
        cases.append(item)
    def summary(items):
        return {key: float(np.mean([r[key] for r in items])) for key in ("input_mse", "whole_mse", "normal_mse", "scratch_mse")}
    damaged = [r for r in cases if not r["control"]]
    return {"cases": cases, "all": summary(damaged),
            "legacy": summary([r for r in damaged if r["group"] in base.GROUPS]),
            "fragments": summary([r for r in damaged if r["group"] in exp.NEW_GROUPS]),
            "control_mse": float(np.mean([r["whole_mse"] for r in cases if r["control"]]))}


def gate(results):
    old, new = results["continued_lines"], results["mixed_fragments"]
    a, b = old["metrics"], new["metrics"]
    return {"eligible_on_development": exp.read(OUT / "mixed_fragments/selection.json")["eligible"],
            "confirmation_precision95": b["rates"]["precision"] >= .95,
            "normal_fp_budget": b["rates"]["normal_fpr"] <= .002,
            "control_area_budget": b["control_area"] <= .001,
            "fragment_recall_gain_3points": b["fragment_source_recall"] >= a["fragment_source_recall"] + .03,
            "legacy_recall_drop_at_most1point": b["legacy_source_recall"] >= a["legacy_source_recall"] - .01,
            "whole_Telea_mse_no_worse": new["repairs"]["all"]["whole_mse"] <= old["repairs"]["all"]["whole_mse"],
            "normal_Telea_mse_no_worse": new["repairs"]["all"]["normal_mse"] <= old["repairs"]["all"]["normal_mse"]}


def paired_sources(results):
    source_recalls = {}
    for arm in ("continued_lines", "mixed_fragments"):
        key = str(results[arm]["threshold"])
        rows = [r for r in results[arm]["records"] if r["group"] in exp.NEW_GROUPS]
        source_recalls[arm] = {s: base.rates(base.summed([r["curve"][key] for r in rows if r["source_id"] == s]))["recall"] for s in sorted({r["source_id"] for r in rows})}
    differences = {s: source_recalls["mixed_fragments"][s] - r for s, r in source_recalls["continued_lines"].items()}
    values = np.array(list(differences.values()))
    rng = np.random.default_rng(exp.SEED)
    samples = values[rng.integers(0, len(values), (4000, len(values)))].mean(axis=1)
    return {"fragment_source_recall_differences": differences, "source_wins": int((values > 0).sum()),
            "mean_gain": float(values.mean()), "conditional_bootstrap95": np.quantile(samples, [.025, .975]).tolist(),
            "limits": "Conditional on selected checkpoint/threshold and synthetic generator; excludes historical reuse/selection uncertainty/single-seed uncertainty"}


def confirm():
    import torch
    exp.configure()
    p = exp.check()
    assert not (OUT / "confirmation.json").exists(), "Preserve completed confirmation"
    frozen_sha = exp.sha(OUT / "frozen_selections.json")
    opening = OUT / "confirmation_opening.json"
    if opening.exists():
        assert exp.read(opening)["frozen_selections_sha256"] == frozen_sha
    else:
        exp.write(opening, {"frozen_selections_sha256": frozen_sha, "protocol_sha256": exp.sha(OUT / "protocol.json"),
                            "evaluation_implementation_sha256": exp.sha(__file__), "sources": 54, "images": len(p["evaluation"]["confirmation"])})
    results = {}
    for arm in exp.ALL_ARMS:
        if (OUT / arm / "confirmation/result.json").exists():
            results[arm] = exp.read(OUT / arm / "confirmation/result.json")
            continue
        model = load(arm)
        choice = exp.read(OUT / arm / "selection.json")
        print("Confirming", arm, "threshold", choice["threshold"], flush=True)
        records = base.evaluate(model, p["evaluation"]["confirmation"], score_dir=OUT / arm / "confirmation/scores")
        metrics = exp.aggregate(records, choice["threshold"])
        restored = repairs(arm, p["evaluation"]["confirmation"], records, choice["threshold"])
        results[arm] = {"threshold": choice["threshold"], "epoch": choice["epoch"], "records": records,
                        "metrics": metrics, "repairs": restored,
                        "checkpoint_sha256": exp.sha(OUT / arm / "best.pt")}
        exp.write(OUT / arm / "confirmation/result.json", results[arm])
        print(arm, "P", metrics["rates"]["precision"], "legacy R", metrics["legacy_source_recall"], "fragment R", metrics["fragment_source_recall"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    clauses = gate(results)
    assert exp.sha(OUT / "frozen_selections.json") == frozen_sha
    exp.write(OUT / "confirmation.json", {"arms": results, "gate_clauses": clauses, "synthetic_gate_passed": all(clauses.values()), "paired_sources": paired_sources(results), "product_default_changed": False})
    exp.write(OUT / "status.json", {"status": "confirmed", "synthetic_gate_passed": all(clauses.values()), "product_default_changed": False})
    print("Synthetic gate", clauses, flush=True)


def export_config(arm):
    p = exp.check()
    frozen = exp.read(OUT / "frozen_selections.json")[arm]
    protocol = p["parent_protocol"] if arm == "frozen_v1" else str(OUT / "protocol.json")
    config = {"schema": "native512_line_research_detector_v1", "arm": "segformer_b0",
              "threshold": frozen["threshold"], "checkpoint": str(OUT / arm / "best.pt"),
              "checkpoint_sha256": frozen["checkpoint_sha256"], "protocol": protocol,
              "protocol_sha256": exp.sha(protocol), "model_implementation_sha256": p["model_implementation_sha256"],
              "status": "research_only", "real_photo_validation": "qualitative only, no real pixel truth",
              "resize": False, "tile_size": 512, "stride": 384, "experiment_arm": arm}
    path = OUT / f"{arm}_research_detector.json"
    exp.write(path, config)
    return path


def real_review():
    import torch
    exp.configure()
    p = exp.check()
    assert (OUT / "confirmation.json").exists()
    assert not (OUT / "real_review/records.json").exists(), "Preserve completed real review"
    results = []
    configs = {arm: export_config(arm) for arm in exp.ALL_ARMS}
    for row in p["real_cohort"]:
        assert exp.sha(row["path"]) == row["sha256"]
        original = exp.rgb(row["path"])
        folder = OUT / "real_review" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["path"], folder / "input.png")
        record = {**row, "shape": list(original.shape), "methods": {}}
        for arm, config in configs.items():
            detector = NativeLineMethodDetector(config, "cuda")
            detail = detector.detect_with_details(original)
            restored = repair(original, detail.mask)
            Image.fromarray(detail.mask).save(folder / f"{arm}_mask.png")
            Image.fromarray(overlay(original, detail.mask)).save(folder / f"{arm}_overlay.png")
            Image.fromarray(restored).save(folder / f"{arm}_repair.png")
            np.savez_compressed(folder / f"{arm}_score.npz", score=detail.score)
            record["methods"][arm] = {"coverage": float((detail.mask > 0).mean()), "metadata": detail.metadata,
                                      "mask_sha256": exp.sha(folder / f"{arm}_mask.png"), "repair_sha256": exp.sha(folder / f"{arm}_repair.png")}
        results.append(record)
        # Native-scale whole-photo contact sheet for inspection, no resizing.
        h, w = original.shape[:2]
        board = Image.new("RGB", (w * 3, (h + 28) * 2), (18, 28, 38))
        draw, font = ImageDraw.Draw(board), ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
        for index, arm in enumerate(exp.ALL_ARMS):
            for j, kind in enumerate(("overlay", "repair")):
                draw.text((index * w + 5, j * (h + 28) + 3), NAMES[arm] + (" 检测" if j == 0 else " Telea"), font=font, fill="white")
                board.paste(Image.open(folder / f"{arm}_{kind}.png"), (index * w, j * (h + 28) + 28))
        board.save(folder / "comparison.png")
        if row["id"] in DETAIL_BOXES:
            box = DETAIL_BOXES[row["id"]]
            cw, ch = box[2] - box[0], box[3] - box[1]
            detail_board = Image.new("RGB", (cw * 3, (ch + 28) * 2), (18, 28, 38))
            detail_draw = ImageDraw.Draw(detail_board)
            for index, arm in enumerate(exp.ALL_ARMS):
                for j, kind in enumerate(("overlay", "repair")):
                    detail_draw.text((index * cw + 5, j * (ch + 28) + 3), NAMES[arm] + (" 检测" if j == 0 else " Telea"), font=font, fill="white")
                    detail_board.paste(Image.open(folder / f"{arm}_{kind}.png").crop(box), (index * cw, j * (ch + 28) + 28))
            detail_board.save(folder / "native_detail.png")
        print("Reviewed real", row["id"], {k: round(v["coverage"], 5) for k, v in record["methods"].items()}, flush=True)
    exp.write(OUT / "real_review/records.json", results)
    _load.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


STYLE = "body{font:17px system-ui,'Microsoft YaHei',sans-serif;background:#10202a;color:#edf4f7;margin:0}main{max-width:1500px;margin:auto;padding:28px}a{color:#8be3f5}p{line-height:1.75}table{border-collapse:collapse;width:100%;overflow:auto;display:block}td,th{border-bottom:1px solid #435768;text-align:left;padding:12px;white-space:nowrap}article{padding:20px 0;border-top:1px solid #435768}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img{max-width:100%;height:auto}summary{cursor:pointer;padding:12px}.note{background:#244451;padding:16px}@media(max-width:800px){.grid{grid-template-columns:1fr}main{padding:14px}}"


def plot_learning():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    prop = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for arm, color in zip(exp.ARMS, ("#567fa3", "#bc5a2b")):
        curve = exp.read(OUT / arm / "learning_curve.json")
        epochs = [r["epoch"] for r in curve]
        axes[0].plot(epochs, [r["metrics"]["fragment_source_recall"] * 100 for r in curve], "o-", color=color, label=NAMES[arm])
        axes[1].plot(epochs, [r["metrics"]["legacy_source_recall"] * 100 for r in curve], "o-", color=color, label=NAMES[arm])
    baseline = exp.read(OUT / "frozen_v1/selection.json")["metrics"]
    for ax, key, title in zip(axes, ("fragment_source_recall", "legacy_source_recall"), ("新增短碎划痕", "原有长划痕")):
        ax.axhline(baseline[key] * 100, color="#888888", ls="--", label="上一版权重")
        ax.set(title=title, xlabel="继续训练轮数", ylabel="开发集来源平均召回（%）", xticks=range(1, 9))
        ax.grid(alpha=.2)
        ax.legend(loc="lower right")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(90, 100)
    fig.suptitle("同一精确率与误检约束下的开发集学习曲线")
    fig.savefig(OUT / "learning_curves.png", dpi=160)
    plt.close(fig)


def report():
    plot_learning()
    result = exp.read(OUT / "confirmation.json")
    arms = result["arms"]
    header = "<tr><th>方法</th><th>参数</th><th>阈值</th><th>精确率</th><th>原长线来源召回</th><th>短碎线来源召回</th><th>F1</th><th>标注外误选</th><th>参考图选中</th><th>Telea整图MSE</th><th>Telea正常区MSE</th></tr>"
    rows = []
    for arm, item in arms.items():
        m, r = item["metrics"], item["metrics"]["rates"]
        rows.append(f'<tr><td>{NAMES[arm]}</td><td>345万</td><td>{item["threshold"]}</td><td>{r["precision"]:.2%}</td><td>{m["legacy_source_recall"]:.2%}</td><td>{m["fragment_source_recall"]:.2%}</td><td>{r["f1"]:.2%}</td><td>{r["normal_fpr"]:.4%}</td><td>{m["control_area"]:.4%}</td><td>{item["repairs"]["all"]["whole_mse"]:.3f}</td><td>{item["repairs"]["all"]["normal_mse"]:.3f}</td></tr>')
    groups = "".join(f'<tr><td>{GROUP_NAMES[g]}</td>' + "".join(f'<td>{arms[a]["metrics"]["group_rates"][g]["recall"]:.2%}</td>' for a in exp.ALL_ARMS) + "</tr>" for g in exp.GROUPS)
    gate = "".join(f'<li>{GATE_NAMES[k]}：{"通过" if v else "未通过"}</li>' for k, v in result["gate_clauses"].items())
    observation = exp.read(OUT / "real_review/observations.json") if (OUT / "real_review/observations.json").exists() else {"summary": "真实照片尚待目视复核。", "cases": {}}
    summary = html.escape(observation["summary"])
    table = "<table>" + header + "".join(rows) + "</table>"
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SegFormer 短碎划痕补强</title><style>{STYLE}</style><main><h1>SegFormer：补强短、断续、细弱划痕</h1><p class="note">{summary}</p><p>三个方法均为3,449,569参数，原生512像素。冻结上一版权重作参考，另两组从同一权重继续8轮、各4,568次更新；仅正样本的划痕分布不同。流程固定为自动检测 → 预测掩码 → Telea（半径3）。</p><p>固定571训练来源、12开发来源、54确认来源；确认648张受损图＋54张参考图。旧六组保持原图不变，新六组为短、断续和细弱亮/暗划痕。三个阈值均仅用同一开发集选择，要求精确率≥95%、标注外误选≤0.2%、参考图选中≤0.1%，最大化新旧两类平均召回。新阈值与上一轮0.02/0.12不同，因此只在本页同口径比较。</p>{table}<p>“正常区”指新增损伤标签之外；参考素材可能已有原生损伤。历史来源重复使用，新挑战与训练使用同一生成器的不同种子和来源。分数只证明这些合成划痕上的结果，不能代替真实照片准确率。</p><p><a href="real_review/index.html">查看7张真实照片检测与修复</a> · <a href="protocol.json">冻结方案</a> · <a href="confirmation.json">确认数据</a> · <a href="verification.json">独立复核</a> · <a href="development_fragment_examples.png">新增样本与精确标签</a></p><h2>分类型召回</h2><table><tr><th>划痕类型</th>{''.join(f'<th>{NAMES[a]}</th>' for a in exp.ALL_ARMS)}</tr>{groups}</table><h2>预先固定的合成确认门槛</h2><p>总体：{"通过" if result["synthetic_gate_passed"] else "未全部通过"}；产品默认未修改。</p><ul>{gate}</ul><p>短碎线来源召回差的条件自助区间：{result["paired_sources"]["conditional_bootstrap95"]}。未包含模型选型、历史来源复用和单种子不确定性。</p><h2>训练记录</h2>{''.join(f'<p>{NAMES[a]}：<a href="{a}/learning_curve.json">逐轮开发指标</a> · <a href="{a}/selection.json">阈值与选中轮次</a> · <a href="{a}/runtime.json">训练预算</a></p>' for a in exp.ARMS)}</main></html>'''
    page = page.replace('<h2>训练记录</h2>', '<h2>训练记录</h2><p><a href="learning_curves.png"><img src="learning_curves.png" alt="开发集学习曲线"></a></p>')
    (OUT / "index.html").write_text(page, encoding="utf-8")
    cards = []
    for row in exp.read(OUT / "real_review/records.json"):
        sid = row["id"]
        figures = ""
        for kind, label in (("overlay", "检测"), ("repair", "Telea修复")):
            figures += '<div class="grid">' + "".join(f'<figure><figcaption>{NAMES[a]} {label}，阈值 {arms[a]["threshold"]}</figcaption><a href="{sid}/{a}_{kind}.png" target="_blank"><img loading="lazy" src="{sid}/{a}_{kind}.png"></a></figure>' for a in exp.ALL_ARMS) + "</div>"
        note = html.escape(observation["cases"].get(sid, "待复核"))
        areas = "；".join(f'{NAMES[a]} {row["methods"][a]["coverage"]:.2%}' for a in exp.ALL_ARMS)
        detail_link = f' · <a href="{sid}/native_detail.png">人像原生像素局部对照</a>' if sid in DETAIL_BOXES else ""
        cards.append(f'<article><h2>{sid}</h2><p>{note}</p><p>选中面积：{areas}。面积变化不等于准确率或召回。</p><p><a href="{sid}/input.png" target="_blank">查看原图 {row["shape"][1]}×{row["shape"][0]}</a> · <a href="{sid}/comparison.png">原尺寸对照拼图</a>{detail_link}</p>{figures}</article>')
    page = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实照片短碎划痕对照</title><style>{STYLE}</style><main><h1>真实照片：自动检测与Telea修复</h1><p class="note">{summary}</p><p>7张历史已观察照片，原生512重叠裁块、步长384、不缩放；权重和阈值在这批图像推理前固定。无手绘掩码、无真实像素真值。本页仅为目视对照。</p><p><a href="../index.html">返回合成确认</a> · <a href="observations.json">目视记录</a> · <a href="records.json">检测记录</a></p>{"".join(cards)}</main></html>'
    (OUT / "real_review/index.html").write_text(page, encoding="utf-8")
    print("Reports written", OUT / "index.html", flush=True)


def verify():
    import torch
    from html.parser import HTMLParser
    from urllib.parse import unquote, urlsplit
    exp.configure()
    p, result = exp.check(), exp.read(OUT / "confirmation.json")
    assert exp.sha(OUT / "frozen_selections.json") == exp.read(OUT / "confirmation_opening.json")["frozen_selections_sha256"]
    assert exp.sha(__file__) == exp.read(OUT / "confirmation_opening.json")["evaluation_implementation_sha256"]
    replayed = 0
    maximum_cpu_gpu_difference = 0.
    adapter_parity = {}
    for arm in exp.ALL_ARMS:
        choice = exp.read(OUT / arm / "selection.json")
        records = exp.read(OUT / arm / "development/records.json")
        assert exp.select(records) == {k: choice[k] for k in ("threshold", "eligible", "metrics", "curve")}
        if arm in exp.ARMS:
            history = exp.read(OUT / arm / "learning_curve.json")
            winner = max(history, key=lambda r: tuple(r["rank"]))
            assert winner["epoch"] == choice["epoch"]
            logs = exp.read(OUT / arm / "training_log.json")
            assert len(logs) == 4568
        saved_result = result["arms"][arm]
        assert exp.aggregate(saved_result["records"], choice["threshold"]) == saved_result["metrics"]
        for row, record, repair_record in zip(p["evaluation"]["confirmation"], saved_result["records"], saved_result["repairs"]["cases"]):
            sid = row["id"]
            assert sid == record["id"] == repair_record["id"]
            for asset in row["files"].values():
                assert exp.sha(asset["path"]) == asset["sha256"]
            folder = OUT / arm / "confirmation/outputs" / sid
            score_path = OUT / arm / "confirmation/scores" / f"{sid}.npz"
            assert exp.sha(score_path) == record["score_sha256"]
            with np.load(score_path) as saved:
                score = saved["score"]
            mask = exp.gray(folder / "mask.png")
            assert np.array_equal(mask, (score >= choice["threshold"]).astype(np.uint8) * 255)
            original = exp.rgb(row["files"]["input"]["path"])
            restored = exp.rgb(folder / "repair.png")
            assert np.array_equal(restored, repair(original, mask)) and np.array_equal(restored[mask == 0], original[mask == 0])
            assert exp.sha(folder / "mask.png") == repair_record["mask_sha256"] and exp.sha(folder / "repair.png") == repair_record["repair_sha256"]
            assert abs(mse(restored, exp.rgb(row["clean_path"])) - repair_record["whole_mse"]) < 1e-12
            if not row["control"]:
                truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
                assert base.counts(mask > 0, truth, ignore) == record["curve"][str(choice["threshold"])]
                clean = exp.rgb(row["clean_path"])
                assert mse(restored, clean, ~truth & ~ignore) == repair_record["normal_mse"]
                assert mse(restored, clean, truth) == repair_record["scratch_mse"]
            else:
                assert int((mask > 0).sum()) == record["selected"][str(choice["threshold"])]
            replayed += 1
        for section, allowed in (("all", base.GROUPS + exp.NEW_GROUPS), ("legacy", base.GROUPS), ("fragments", exp.NEW_GROUPS)):
            items = [r for r in saved_result["repairs"]["cases"] if r["group"] in allowed]
            for metric, value in saved_result["repairs"][section].items():
                assert float(np.mean([r[metric] for r in items])) == value
        cpu_model = load(arm, "cpu")
        for row in p["evaluation"]["confirmation"][-2:]:
            with torch.inference_mode():
                score = cpu_model(models.tensor(exp.rgb(row["files"]["input"]["path"]))).sigmoid()[0, 0].numpy()
            with np.load(OUT / arm / "confirmation/scores" / f'{row["id"]}.npz') as saved:
                maximum_cpu_gpu_difference = max(maximum_cpu_gpu_difference, float(np.abs(score - saved["score"]).max()))
        assert sum(v.numel() for v in cpu_model.parameters()) == 3449569
        del cpu_model
        sample = p["evaluation"]["confirmation"][0]
        detail = NativeLineMethodDetector(OUT / f"{arm}_research_detector.json", "cuda").detect_with_details(exp.rgb(sample["files"]["input"]["path"]))
        with np.load(OUT / arm / "confirmation/scores" / f'{sample["id"]}.npz') as saved:
            difference = float(np.abs(detail.score - saved["score"]).max())
            assert difference < 1e-6
            assert np.array_equal(detail.mask, (saved["score"] >= choice["threshold"]).astype(np.uint8) * 255)
        adapter_parity[arm] = {"max_score_difference": difference, "mask_identical": True}
        _load.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
    assert maximum_cpu_gpu_difference < .001
    logs = [exp.read(OUT / a / "training_log.json") for a in exp.ARMS]
    for i, (a, b) in enumerate(zip(*logs)):
        for k in ("epoch", "index", "source_id", "source_index", "control", "seed", "rotate", "flip"):
            assert a[k] == b[k], (i, k)
        if b["group"] in exp.NEW_GROUPS:
            assert not b["control"] and a["group"] == "legacy_lines"
    expected_jobs = [job for epoch in range(1, exp.EPOCHS + 1) for _, job in exp.schedule(epoch, p["train"])]
    for expected, actual in zip(expected_jobs, logs[0]):
        assert all(expected[k] == actual[k] for k in expected)
    assert sum(r["group"] in exp.NEW_GROUPS for r in logs[1]) == exp.read(OUT / "training_generator_audit.json")["all_scheduled_fragment_pairs_replayed"]
    assert gate(result["arms"]) == result["gate_clauses"]
    real_count = 0
    for record in exp.read(OUT / "real_review/records.json"):
        folder = OUT / "real_review" / record["id"]
        original = exp.rgb(folder / "input.png")
        assert exp.sha(folder / "input.png") == record["sha256"]
        for arm, item in record["methods"].items():
            mask, restored = exp.gray(folder / f"{arm}_mask.png"), exp.rgb(folder / f"{arm}_repair.png")
            with np.load(folder / f"{arm}_score.npz") as saved:
                assert np.array_equal(mask, (saved["score"] >= item["metadata"]["threshold"]).astype(np.uint8) * 255)
            assert mask.shape == original.shape[:2] and np.array_equal(restored, repair(original, mask))
            assert np.array_equal(restored[mask == 0], original[mask == 0])
            assert exp.sha(folder / f"{arm}_mask.png") == item["mask_sha256"] and exp.sha(folder / f"{arm}_repair.png") == item["repair_sha256"]
            real_count += 1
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
    exp.write(OUT / "verification.json", {"status": "passed", "exact_injected_pairs": exp.read(OUT / "data_audit.json")["exact_pairs"],
              "parameters_each_model": 3449569, "matched_updates_each_arm": 4568,
              "synthetic_masks_repairs_replayed": replayed, "real_masks_repairs_replayed": real_count,
              "cpu_forwards": 6, "strict_cpu_gpu_max_score_difference": maximum_cpu_gpu_difference,
              "native_adapter_parity": adapter_parity,
              "report_local_resources": resources, "reports_sha256": {"main": exp.sha(OUT / "index.html"), "real": exp.sha(OUT / "real_review/index.html")},
              "selection_development_only": True, "unmasked_pixels_unchanged": True, "product_default_changed": False})
    print("Verification passed", replayed, "synthetic repairs", real_count, "real repairs", "CPU/GPU", maximum_cpu_gpu_difference, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("confirm", "real", "report", "verify"))
    {"confirm": confirm, "real": real_review, "report": report, "verify": verify}[parser.parse_args().action]()
