"""Development-only synthetic diagnosis; no real labels or training updates.

Reuse frozen native-pixel scores and add a controlled synthetic factor probe.
All probe geometry is fixed by source, independent of predictions. Conclusions
are descriptive for historical development sources, not real-photo validation.
"""
from __future__ import annotations

import argparse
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
from scripts.training import compare_original_pixel_crops as base
from scripts.evaluation.confirm_segformer_scratch_lines import repair, mse

OUT = ROOT / "artifacts/evaluations/segformer_synthetic_diagnosis_20261025"
read, write, sha, rgb, gray = base.read, base.write, base.sha, base.rgb, base.gray
THRESHOLDS = (.39, .83)
BINS = ((3, 6), (6, 12), (12, 24), (24, 48), (48, 256))
GROUP_NAMES = {"thin": "细长", "thick": "粗长", "weak": "弱长线", "short": "短线", "broken": "断续", "faint": "细弱短碎"}


def seed_for(key):
    return int.from_bytes(hashlib.sha256(("2026102501:" + key).encode()).digest()[:8], "little")


def label(group):
    k, p = group.split("_")
    return GROUP_NAMES[k] + ("亮" if p == "bright" else "暗")


def counts(mask, truth, ignore):
    valid = ~ignore
    return dict(tp=int((mask & truth & valid).sum()), fp=int((mask & ~truth & valid).sum()),
                fn=int((~mask & truth & valid).sum()), tn=int((~mask & ~truth & valid).sum()))


def metric(rows):
    c = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    by_source = {}
    for r in rows:
        v = by_source.setdefault(r["source_id"], [0, 0])
        v[0] += r["tp"]
        v[1] += r["tp"] + r["fn"]
    return {**c, "precision": c["tp"] / max(1, c["tp"] + c["fp"]),
            "recall": c["tp"] / max(1, c["tp"] + c["fn"]),
            "source_macro_recall": float(np.mean([a / b for a, b in by_source.values() if b])) if any(b for a, b in by_source.values()) else None,
            "normal_fpr": c["fp"] / max(1, c["fp"] + c["tn"]), "sources": sum(b > 0 for a, b in by_source.values())}


def probe(clean, source_id, width, delta, broken, polarity):
    """Four separated tracks; identical positions and breaks at all settings.

    Delta is an additive RGB change before clipping, not an opacity or physical
    scratch model. Render native binary strokes; do not resize the photograph.
    """
    rng = np.random.default_rng(seed_for(source_id))
    canvas = Image.new("L", (512, 512))
    draw = ImageDraw.Draw(canvas)
    for cx, cy in ((128, 128), (384, 128), (128, 384), (384, 384)):
        angle = rng.uniform(0, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        t = np.linspace(-76, 76, 77)
        phase = rng.uniform(0, 2 * np.pi)
        drift = 4 * np.sin(np.linspace(0, 2 * np.pi, len(t)) + phase)
        points = np.rint(np.array([cx, cy]) + t[:, None] * direction + drift[:, None] * normal).astype(int)
        for j in range(len(points) - 1):
            if broken and j % 12 >= 7:
                continue
            draw.line([tuple(points[j]), tuple(points[j + 1])], fill=255, width=width)
    support = np.asarray(canvas) > 0
    changed = clean.astype(np.int16)
    changed[support] += delta if polarity == "bright" else -delta
    changed = changed.clip(0, 255).astype(np.uint8)
    difference = np.abs(changed.astype(np.int16) - clean.astype(np.int16)).max(2)
    truth, ignore = difference >= 3, support & (difference < 3)
    assert np.array_equal(changed[~support], clean[~support]) and truth.any()
    return changed, truth, ignore


def prepare():
    assert not (OUT / "protocol.json").exists(), "Preserve diagnosis"
    p = base.check()
    baseline = read(base.OUT / "original512_research_detector.json")
    assert baseline["threshold"] == THRESHOLDS[0]
    assert read(base.OUT / "original512/precision95_selection.json")["threshold"] == THRESHOLDS[1]
    assert sha(baseline["checkpoint"]) == baseline["checkpoint_sha256"]
    rows = p["evaluation"]["development"]
    sources = sorted({r["source_id"] for r in rows})
    assert len(rows) == 156 and len(sources) == 12
    selections = [{"id": r["id"], "window_rule": "largest truth area among four nonoverlapping256quadrants, ties top-left"}
                  for r in rows if r["source_id"] in sources[:2] and r["group"] in ("faint_bright", "faint_dark", "broken_bright", "broken_dark")]
    write(OUT / "protocol.json", {"schema": "synthetic_scratch_development_diagnosis_v1", "date": "2026-10-25",
        "script_sha256": sha(__file__), "parent_protocol": str(base.OUT / "protocol.json"),
        "parent_protocol_sha256": sha(base.OUT / "protocol.json"), "checkpoint": baseline["checkpoint"],
        "checkpoint_sha256": baseline["checkpoint_sha256"], "thresholds": list(THRESHOLDS),
        "evaluation": rows, "development_records_sha256": sha(base.OUT / "original512/development/records.json"),
        "contrast_bins_half_open": BINS, "examples": selections,
        "probe": {"widths": [1, 2, 3], "deltas": [6, 12, 24], "broken": [False, True], "polarities": ["bright", "dark"],
                  "sources": sources, "cases": 432, "generator": "same four curved tracks per source; additiveRGB delta before clipping; native strokes; no feathering"},
        "roles": {"new_real_annotations": False, "real_sparse_finetuning": False, "model_updates": 0,
                  "confirmation_scoring": False, "probe_used_for_development_diagnosis_only": True},
        "limits": ["12 historical development sources, not a new holdout", "Visible injected labels only; reference backgrounds may already contain damage",
                   "Contrast bins describe added RGB difference, not perceived contrast against texture", "Controlled probe differs from historical alpha generator; conclusions are conditional on its geometry and rendering",
                   "No result from this diagnosis alone establishes real-photo performance"]})
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    print("Prepared development156 + controlled probe432; no confirmation scoring", flush=True)


def check():
    p = read(OUT / "protocol.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert sha(__file__) == p["script_sha256"]
    assert sha(p["parent_protocol"]) == p["parent_protocol_sha256"]
    assert sha(p["checkpoint"]) == p["checkpoint_sha256"]
    return p


def diagnose():
    p = check()
    assert not (OUT / "existing.json").exists()
    old = {r["id"]: r for r in read(base.OUT / "original512/development/records.json")}
    assert sha(base.OUT / "original512/development/records.json") == p["development_records_sha256"]
    control_scores = {}
    for r in p["evaluation"]:
        if r["control"]:
            path = base.OUT / "original512/development/scores" / f'{r["id"]}.npz'
            assert sha(path) == old[r["id"]]["score_sha256"]
            with np.load(path) as z:
                control_scores[r["source_id"]] = z["score"].copy()
    records, bins, edges, controls = [], [], [], []
    for r in p["evaluation"]:
        assert sha(r["clean_path"]) == r["clean_sha256"]
        for item in r["files"].values():
            assert sha(item["path"]) == item["sha256"]
        image, clean = rgb(r["files"]["input"]["path"]), rgb(r["clean_path"])
        truth, ignore = gray(r["files"]["truth"]["path"]) > 0, gray(r["files"]["ignore"]["path"]) > 0
        difference = np.abs(image.astype(np.int16) - clean.astype(np.int16)).max(2)
        assert np.array_equal(truth, difference >= 3) and not (truth & ignore).any()
        score_path = base.OUT / "original512/development/scores" / f'{r["id"]}.npz'
        assert sha(score_path) == old[r["id"]]["score_sha256"]
        with np.load(score_path) as z:
            score = z["score"]
        assert score.dtype == np.float32 and np.isfinite(score).all()
        for threshold in THRESHOLDS:
            mask = score >= threshold
            c = counts(mask, truth, ignore)
            if r["control"]:
                assert np.array_equal(image, clean)
                assert int(mask.sum()) == old[r["id"]]["selected"][str(threshold)]
                controls.append({"source_id": r["source_id"], "threshold": threshold, "selected": int(mask.sum()), "pixels": mask.size})
                continue
            assert c == old[r["id"]]["curve"][str(threshold)]
            restored = repair(image, mask.astype(np.uint8) * 255)
            assert np.array_equal(restored[~mask], image[~mask])
            near = cv2.dilate((truth | ignore).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            fp = mask & ~truth & ~ignore
            control_mask = control_scores[r["source_id"]] >= threshold
            entry = {"id": r["id"], "source_id": r["source_id"], "group": r["group"], "threshold": threshold, **c,
                     "fp_within3px_support": int((fp & near).sum()), "fp_also_on_reference": int((fp & control_mask).sum()),
                     "tp_also_on_reference": int((truth & mask & control_mask).sum()),
                     "input_mse": mse(image, clean), "whole_mse": mse(restored, clean), "normal_mse": mse(restored, clean, ~truth & ~ignore)}
            records.append(entry)
            for lo, hi in BINS:
                pos = truth & (difference >= lo) & (difference < hi)
                bins.append({"source_id": r["source_id"], "group": r["group"], "threshold": threshold,
                             "bin": f"{lo}-{hi - 1}", "tp": int((mask & pos).sum()), "fn": int((~mask & pos).sum()), "fp": 0, "tn": 0})
            dist = cv2.distanceTransform(np.pad(truth.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
            for name, region in (("boundary_le1px", dist <= 1.01), ("inner_gt1px", dist > 1.01)):
                pos = truth & region
                edges.append({"source_id": r["source_id"], "group": r["group"], "threshold": threshold,
                              "bin": name, "tp": int((mask & pos).sum()), "fn": int((~mask & pos).sum()), "fp": 0, "tn": 0})
    summary = {}
    for t in THRESHOLDS:
        rs = [r for r in records if r["threshold"] == t]
        total = metric(rs)
        groups = {g: metric([r for r in rs if r["group"] == g]) for g in base.parent.GROUPS}
        for g, m in groups.items():
            m["miss_share"] = m["fn"] / total["fn"]
        summary[str(t)] = {"overall": total, "groups": groups,
            "contrast": {f"{lo}-{hi - 1}": metric([r for r in bins if r["threshold"] == t and r["bin"] == f"{lo}-{hi - 1}"]) for lo, hi in BINS},
            "support_position": {name: metric([r for r in edges if r["threshold"] == t and r["bin"] == name]) for name in ("boundary_le1px", "inner_gt1px")},
            "false_positive_location": {"within3px_share": sum(r["fp_within3px_support"] for r in rs) / max(1, total["fp"]),
                                        "also_on_reference_share": sum(r["fp_also_on_reference"] for r in rs) / max(1, total["fp"])},
            "control_area": sum(r["selected"] for r in controls if r["threshold"] == t) / sum(r["pixels"] for r in controls if r["threshold"] == t),
            "Telea": {k: float(np.mean([r[k] for r in rs])) for k in ("input_mse", "whole_mse", "normal_mse")}}
        assert sum(m["fn"] for m in groups.values()) == total["fn"]
        assert sum(v["tp"] + v["fn"] for v in summary[str(t)]["contrast"].values()) == total["tp"] + total["fn"]
    write(OUT / "existing.json", {"summary": summary, "records": records, "contrast_records": bins, "position_records": edges, "controls": controls})
    print(json.dumps({t: {"group_source_recall": {g: round(m["source_macro_recall"], 4) for g, m in v["groups"].items()},
                                "contrast_pixel_recall": {g: round(m["recall"], 4) for g, m in v["contrast"].items()},
                                "fp_location": v["false_positive_location"]} for t, v in summary.items()}, ensure_ascii=False), flush=True)


def run_probe():
    import torch
    p = check()
    assert not (OUT / "probe.json").exists()
    base.configure()
    model = base.previous.load_model(p["checkpoint"]).eval().requires_grad_(False)
    sources = sorted([r for r in p["evaluation"] if r["control"]], key=lambda r: r["source_id"])
    records, manifest = [], []
    folder = OUT / "probe_scores"
    folder.mkdir(exist_ok=True)
    with torch.inference_mode():
        for source in sources:
            clean = rgb(source["clean_path"])
            for width in (1, 2, 3):
                for delta in (6, 12, 24):
                    for broken in (False, True):
                        for polarity in ("bright", "dark"):
                            image, truth, ignore = probe(clean, source["source_id"], width, delta, broken, polarity)
                            score = model(base.models.tensor(image, "cuda")).sigmoid()[0, 0].cpu().numpy()
                            ident = f'{source["source_id"]}_w{width}_d{delta}_{int(broken)}_{polarity}'
                            path = folder / f"{ident}.npz"
                            np.savez_compressed(path, score=score)
                            common = {"id": ident, "source_id": source["source_id"], "width": width, "delta": delta, "broken": broken, "polarity": polarity}
                            manifest.append({**common, "image_digest": base.digest(image), "truth_digest": base.digest(truth), "ignore_digest": base.digest(ignore), "score_sha256": sha(path)})
                            for threshold in THRESHOLDS:
                                records.append({**common, "threshold": threshold, **counts(score >= threshold, truth, ignore)})
            print("Controlled probe", len(manifest), "/432", flush=True)
    assert len(manifest) == 432
    summaries = {}
    for t in THRESHOLDS:
        for broken in (False, True):
            for polarity in ("bright", "dark"):
                summaries[f"{t}:{int(broken)}:{polarity}"] = [{"width": w, "delta": d,
                    **metric([r for r in records if r["threshold"] == t and r["broken"] == broken and r["polarity"] == polarity and r["width"] == w and r["delta"] == d])}
                    for w in (1, 2, 3) for d in (6, 12, 24)]
    write(OUT / "probe.json", {"manifest": manifest, "records": records, "summary": summaries})


def verify():
    import torch
    p = check()
    base.configure()
    data, probe_data = read(OUT / "existing.json"), read(OUT / "probe.json")
    controls = {r["source_id"]: r for r in p["evaluation"] if r["control"]}
    rows = {r["id"]: r for r in p["evaluation"]}
    verified = 0
    for item in probe_data["manifest"]:
        image, truth, ignore = probe(rgb(controls[item["source_id"]]["clean_path"]), item["source_id"], item["width"], item["delta"], item["broken"], item["polarity"])
        assert base.digest(image) == item["image_digest"] and base.digest(truth) == item["truth_digest"] and base.digest(ignore) == item["ignore_digest"]
        path = OUT / "probe_scores" / f'{item["id"]}.npz'
        assert sha(path) == item["score_sha256"]
        with np.load(path) as z:
            score = z["score"]
        for t in THRESHOLDS:
            saved = next(r for r in probe_data["records"] if r["id"] == item["id"] and r["threshold"] == t)
            assert all(counts(score >= t, truth, ignore)[k] == saved[k] for k in ("tp", "fp", "fn", "tn"))
        verified += 1
    # Independent direct pixel arithmetic for all historical development rows.
    for t in THRESHOLDS:
        tp = fp = fn = tn = 0
        for item in [r for r in data["records"] if r["threshold"] == t]:
            row = rows[item["id"]]
            truth, ignore = gray(row["files"]["truth"]["path"]) > 0, gray(row["files"]["ignore"]["path"]) > 0
            with np.load(base.OUT / "original512/development/scores" / f'{row["id"]}.npz') as z:
                mask = z["score"] >= t
            valid = ~ignore
            tp += np.count_nonzero(mask[valid] & truth[valid]); fp += np.count_nonzero(mask[valid] & ~truth[valid])
            fn += np.count_nonzero(~mask[valid] & truth[valid]); tn += np.count_nonzero(~mask[valid] & ~truth[valid])
        assert dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn)) == {k: data["summary"][str(t)]["overall"][k] for k in ("tp", "fp", "fn", "tn")}
    model = base.previous.load_model(p["checkpoint"], device="cpu").eval().requires_grad_(False)
    checks = []
    with torch.inference_mode():
        for row in p["evaluation"][:3]:
            image = rgb(row["files"]["input"]["path"])
            score = model(base.models.tensor(image, "cpu")).sigmoid()[0, 0].numpy()
            with np.load(base.OUT / "original512/development/scores" / f'{row["id"]}.npz') as z:
                expected = z["score"]
            diff = float(np.max(np.abs(score - expected)))
            flips = [int(np.count_nonzero((score >= t) != (expected >= t))) for t in THRESHOLDS]
            assert diff < .0001
            checks.append({"id": row["id"], "max_score_difference": diff, "threshold_flips": flips})
    write(OUT / "verification.json", {"status": "passed", "existing_cases": 156, "existing_count_checks": 288,
        "controlled_probe_reconstructions": verified, "CPU_checks": checks,
        "all_input_and_cached_score_hashes_checked": True, "visible_injection_truth_directly_verified": True,
        "model_updates": 0, "new_real_annotations": 0, "confirmation_cases_scored": 0, "browser_render_tested": False})
    print("Verified156developmentcases,432controlledprobes,3CPU checks", flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    p = check()
    data, probe_data = read(OUT / "existing.json"), read(OUT / "probe.json")
    assert read(OUT / "verification.json")["status"] == "passed"
    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    plt.rcParams["font.family"] = font.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    summary = data["summary"]["0.39"]
    groups = list(base.parent.GROUPS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh([label(g) for g in groups], [100 * summary["groups"][g]["source_macro_recall"] for g in groups], color="#207d96")
    axes[0].set(xlim=(0, 100), xlabel="按来源平均的已注入像素召回（%）", title="12个开发来源 · 固定阈值0.39")
    names = list(summary["contrast"])
    axes[1].bar(names, [100 * summary["contrast"][n]["recall"] for n in names], color="#ce8543")
    axes[1].set(ylim=(0, 100), xlabel="注入前后最大RGB差（0–255）", ylabel="合并像素召回（%）", title="低数值变化与漏检的关系 · 描述性分组")
    fig.tight_layout(); fig.savefig(OUT / "existing.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, broken in enumerate((False, True)):
        for j, polarity in enumerate(("bright", "dark")):
            values = np.array([r["source_macro_recall"] for r in probe_data["summary"][f"0.39:{int(broken)}:{polarity}"]]).reshape(3, 3) * 100
            ax = axes[i, j]
            ax.imshow(values, vmin=0, vmax=100, cmap="YlGnBu")
            for y in range(3):
                for x in range(3):
                    ax.text(x, y, f"{values[y, x]:.1f}%", ha="center", va="center", color="white" if values[y, x] > 55 else "black")
            ax.set(xticks=[0, 1, 2], xticklabels=[6, 12, 24], yticks=[0, 1, 2], yticklabels=[1, 2, 3],
                   xlabel="设置的RGB增减量", ylabel="绘制宽度（像素）", title=("断续" if broken else "连续") + ("亮线" if polarity == "bright" else "暗线"))
    fig.suptitle("固定轨迹因素探针：12来源平均召回 · 阈值0.39"); fig.tight_layout(); fig.savefig(OUT / "probe.png", dpi=150); plt.close(fig)
    examples = []
    rows = {r["id"]: r for r in p["evaluation"]}
    board_font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    for chosen in p["examples"]:
        row = rows[chosen["id"]]
        clean, damaged = rgb(row["clean_path"]), rgb(row["files"]["input"]["path"])
        truth = gray(row["files"]["truth"]["path"]) > 0
        ignore = gray(row["files"]["ignore"]["path"]) > 0
        with np.load(base.OUT / "original512/development/scores" / f'{row["id"]}.npz') as z:
            mask = z["score"] >= THRESHOLDS[0]
        choices = [(x, y) for y in (0, 256) for x in (0, 256)]
        x, y = max(choices, key=lambda xy: truth[xy[1]:xy[1] + 256, xy[0]:xy[0] + 256].sum())
        gt = damaged.copy(); gt[truth] = np.rint(.3 * gt[truth] + .7 * np.array([45, 210, 255])).astype(np.uint8)
        err = damaged.copy()
        for region, color in ((mask & truth, (45, 210, 255)), (~mask & truth, (255, 210, 40)), (mask & ~truth & ~ignore, (255, 65, 65))):
            err[region] = np.rint(.25 * err[region] + .75 * np.array(color)).astype(np.uint8)
        board = Image.new("RGB", (1280, 296), (20, 29, 39))
        draw = ImageDraw.Draw(board)
        for col, (title, array) in enumerate((("原始底图", clean), ("合成受损图", damaged), ("青色：新增划痕", gt), ("黄漏检 / 红标注外选中", err), ("预测掩码→Telea", repair(damaged, mask.astype(np.uint8) * 255)))):
            draw.text((col * 256 + 5, 8), title, font=board_font, fill="white")
            board.paste(Image.fromarray(array[y:y + 256, x:x + 256]), (col * 256, 40))
        path = OUT / "examples" / f'{row["id"]}.png'
        path.parent.mkdir(exist_ok=True); board.save(path)
        examples.append({"id": row["id"], "roi": [x, y, 256, 256], "path": str(path), "sha256": sha(path)})
    write(OUT / "examples.json", examples)
    table = "".join(f'<tr><td>{label(g)}</td><td>{summary["groups"][g]["precision"]:.2%}</td><td>{summary["groups"][g]["source_macro_recall"]:.2%}</td><td>{summary["groups"][g]["miss_share"]:.2%}</td></tr>' for g in groups)
    cards = "".join(f'<figure><figcaption>{html.escape(e["id"])}</figcaption><img src="examples/{e["id"]}.png"></figure>' for e in examples)
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>合成划痕漏检诊断</title>
    <style>body{{max-width:1350px;margin:32px auto;padding:0 24px;font:16px/1.7 system-ui;color:#203040;background:#f5f7f9}}h1{{font-size:29px}}img{{width:100%;height:auto}}figure,section{{margin:22px 0;padding:20px;background:white;border:1px solid #dce4e9;border-radius:10px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:7px 14px;border-bottom:1px solid #dde4e9;text-align:left}}.note{{color:#536477}}</style>
    <h1>合成划痕漏检诊断</h1><p>原始像素 SegFormer · 345万参数 · 12个开发来源 · 不新增真实标注</p>
    <p>本轮无训练更新。固定历史工作点0.39，0.83补充数据保存在结果文件。54个确认来源未用于本轮评分。</p>
    <section><h2>现有合成任务</h2><img src="existing.png"><table><tr><th>类别</th><th>合并精确率</th><th>来源平均召回</th><th>全部漏检像素中的占比</th></tr>{table}</table></section>
    <section><h2>固定轨迹的因素探针</h2><p>共432个样本，仅改变绘制宽度、RGB增减量、连续/断续和明暗方向。使用同12个开发背景，不作独立泛化成绩。该绘制方式不同于原透明度生成器，结果只解释这组受控条件。</p><img src="probe.png"></section>
    <section><h2>预定原像素局部</h2><p>前两个来源的四类短碎样本；按真值覆盖最多的256象限展示，无缩放。选择不参考预测效果。青色检出、黄色漏检、红色标注外选中。</p>{cards}</section>
    <p class="note">合成真值只覆盖新增可见变化；底图可能已有破损。非注入区域的选中与改动不等同经真人确认的正常结构误检。所有推理只使用输入图，Telea使用预测掩码。</p>
    <p><a href="existing.json">分组数据</a> · <a href="probe.json">因素探针数据</a> · <a href="protocol.json">诊断方案</a> · <a href="verification.json">核验记录</a></p></html>'''
    (OUT / "index.html").write_text(body, encoding="utf-8")
    import re
    resources = re.findall(r'(?:src|href)="([^"#]+)"', body)
    assert all((OUT / path).exists() for path in resources)
    write(OUT / "status.json", {"status": "completed", "model_updates": 0, "report_resources": len(resources), "visual_review_pending": True})
    print("Report", OUT / "index.html", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("prepare", "diagnose", "probe", "verify", "report"))
    args = parser.parse_args()
    {"prepare": prepare, "diagnose": diagnose, "probe": run_probe, "verify": verify, "report": report}[args.stage]()
