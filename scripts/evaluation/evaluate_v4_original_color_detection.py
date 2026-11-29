"""Frozen scratch-detector transfer test on the user's v4 original-colour texture pairs.

The experiment does not train, tune thresholds, alter the dataset, or use the
reference image at inference.  Clean references and generated masks are used
only after prediction to score the frozen methods.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import joblib
import numpy as np
import psutil
from PIL import Image, ImageDraw
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))

import context_chain_verifier as context
import mixed_candidate_verifier as mixed_verifier
import scratch_candidate_verifier as candidate
from photo_revival import learned_scratch_detection as detector

DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
OUT = ROOT / "artifacts/evaluations/v4_original_color_detection_20260917"
LEVELS = ("light", "medium", "heavy")
SPLITS = ("validation", "test")
METHODS = ("base_raw", "mixed_raw", "context_safe", "context_f1", "single_safe", "single_f1")
TRUTHS = ("dataset_support", "visible_rgb3", "visible_luma3")


def sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path | str, value) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_gray(path: Path | str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def load_rgb(path: Path | str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def score(mask: np.ndarray, truth: np.ndarray) -> dict:
    mask = np.asarray(mask, bool)
    truth = np.asarray(truth, bool)
    tp = int(np.count_nonzero(mask & truth))
    fp = int(np.count_nonzero(mask & ~truth))
    fn = int(np.count_nonzero(~mask & truth))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "prediction_coverage": float(mask.mean()),
        "truth_coverage": float(truth.mean()),
    }


def classifier_mask(model, x: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    scores = model.predict_proba(x)[:, 1] if len(x) else np.zeros(0, np.float32)
    return np.r_[False, scores >= threshold][labels]


def stamp(path: Path | str) -> dict:
    path = Path(path)
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def make_sheet(source_id: str, rows: list[dict]) -> None:
    row = next(r for r in rows if r["source_id"] == source_id and r["level"] == "medium")
    clean = Image.open(row["clean_path"]).convert("RGB")
    damaged = Image.open(row["degraded_path"]).convert("RGB")
    truth = Image.open(OUT / row["truth_paths"]["visible_luma3"]).convert("RGB")
    panels = [(clean, "clean reference"), (damaged, "v4 original-colour degradation"), (truth, "visible luma truth >= 3")]
    for method in METHODS:
        panels.append((Image.open(OUT / row["outputs"][method]["mask_path"]).convert("RGB"), method))
    tile_w, tile_h, label_h = 360, 300, 28
    canvas = Image.new("RGB", (tile_w * 3, (tile_h + label_h) * 3), (244, 242, 234))
    draw = ImageDraw.Draw(canvas)
    for i, (im, label) in enumerate(panels):
        im.thumbnail((tile_w - 12, tile_h - 12), Image.Resampling.LANCZOS)
        x = (i % 3) * tile_w + (tile_w - im.width) // 2
        y = (i // 3) * (tile_h + label_h) + label_h + (tile_h - im.height) // 2
        canvas.paste(im, (x, y))
        draw.text(((i % 3) * tile_w + 8, (i // 3) * (tile_h + label_h) + 6), label, fill=(25, 45, 39))
    canvas.save(OUT / "review" / f"{source_id}.jpg", quality=91)


def aggregate(records: list[dict]) -> dict:
    result = {}
    for split in SPLITS:
        result[split] = {}
        for level in (*LEVELS, "all"):
            result[split][level] = {}
            chosen = [r for r in records if r["split"] == split and (level == "all" or r["level"] == level)]
            for truth_name in TRUTHS:
                result[split][level][truth_name] = {}
                for method in METHODS:
                    parts = [r["outputs"][method]["scores"][truth_name] for r in chosen]
                    tp, fp, fn = (sum(p[k] for p in parts) for k in ("tp", "fp", "fn"))
                    source_f1 = []
                    for source_id in sorted({r["source_id"] for r in chosen}):
                        group = [r["outputs"][method]["scores"][truth_name] for r in chosen if r["source_id"] == source_id]
                        stp, sfp, sfn = (sum(p[k] for p in group) for k in ("tp", "fp", "fn"))
                        source_f1.append(2 * stp / max(2 * stp + sfp + sfn, 1))
                    result[split][level][truth_name][method] = {
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "precision": tp / max(tp + fp, 1),
                        "recall": tp / max(tp + fn, 1),
                        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                        "source_macro_f1": float(np.mean(source_f1)),
                        "sources": len(source_f1),
                    }
    return result


def report(summary: dict) -> None:
    lines = [
        "# v4 原色纹理破损检测复验",
        "",
        "这次使用用户指定的 v4 原色纹理配对，只评价冻结方法；没有训练、调阈值、手工掩码或读取参考图辅助推理。",
        "validation 与 test 各 5 个照片来源、每个来源浅/中/深三档；同源三档只在来源内汇总，不当作 3 个独立来源。",
        "",
        "主指标采用灰度差至少 3 的可见变化区域（visible_luma3）。dataset_support 还包含极弱透明度像素，visible_rgb3 包含主要体现为色彩变化的区域。",
        "",
    ]
    for split in SPLITS:
        lines += [f"## {split}", "", "| 方法 | Precision | Recall | F1 | 来源宏平均 F1 |", "|---|---:|---:|---:|---:|"]
        table = summary[split]["all"]["visible_luma3"]
        for method in METHODS:
            m = table[method]
            lines.append(f"| {method} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['source_macro_f1']:.4f} |")
        lines.append("")
    test = summary["test"]["all"]["visible_luma3"]
    best = max(METHODS, key=lambda m: test[m]["source_macro_f1"])
    base = test["base_raw"]
    gain = test[best]["source_macro_f1"] - base["source_macro_f1"]
    lines += [
        "## 结论",
        "",
        f"test 来源宏平均 F1 最高的是 **{best}**（{test[best]['source_macro_f1']:.4f}），相对 base_raw 的绝对变化为 {gain:+.4f}。",
        "这批纹理覆盖通常很广，而现有骨干专门寻找细线候选；因此低召回首先说明任务分布不匹配，不能只靠候选区域二次判断补回骨干从未提出的大块磨损。",
        "如果 frozen 方法在 test 上仍明显低召回，下一轮应训练广义破损分割器或把细划痕与污渍/磨损分支拆开，而不是继续堆候选过滤阈值。",
        "",
        "全部数值见 `summary.json`，逐图记录见 `records.json`，中档可视化见 `review/`。",
    ]
    (OUT / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> None:
    if OUT.exists():
        raise RuntimeError(f"Preserve existing experiment: {OUT}")
    if psutil.virtual_memory().available < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB available RAM")
    if shutil.disk_usage(ROOT).free < 2 * 2**30:
        raise RuntimeError("Less than 2 GiB free disk")
    audit = read_json(DATA / "audit.json")
    assert audit["status"] == "passed"
    assert audit["color_mode"] == "original_texture_rgb"
    assert audit["forced_light_or_dark_tone"] is False
    manifest = list(csv.DictReader((DATA / "manifest.csv").open(encoding="utf-8-sig", newline="")))
    chosen = [r for r in manifest if r["split"] in SPLITS]
    assert len(chosen) == 30
    assert {s: len({r["source_id"] for r in chosen if r["split"] == s}) for s in SPLITS} == {"validation": 5, "test": 5}

    context_selection = read_json(context.OUT / "selection.json")
    paired_selection = read_json(ROOT / "artifacts/evaluations/paired_hard_negative_20260915/selection.json")
    assert context_selection["thresholds"]["context_safe"] == 0.05
    assert context_selection["thresholds"]["context_f1"] == 0.15
    assert paired_selection["arms"]["single_hard"]["safe"] == 0.075
    assert paired_selection["arms"]["single_hard"]["f1"] == 0.15

    dependencies = [
        Path(__file__), DATA / "manifest.csv", DATA / "audit.json", DATA / "protocol.json",
        Path(candidate.__file__), Path(context.__file__), Path(mixed_verifier.__file__), Path(detector.__file__),
        detector.CHECKPOINT,
        Path(context_selection["model"]["path"]),
        Path(paired_selection["arms"]["single_hard"]["model"]["path"]),
        ROOT / "artifacts/evaluations/mixed_scratch_pilot_20260915/mixed/decoder_step300.pt",
    ]
    protocol = {
        "experiment": OUT.name,
        "dataset": str(DATA),
        "data_state": {"color_mode": audit["color_mode"], "forced_light_or_dark_tone": audit["forced_light_or_dark_tone"]},
        "selection": {"splits": list(SPLITS), "levels": list(LEVELS), "sources_per_split": 5, "pairs_per_split": 15},
        "methods": {
            "base_raw": "original frozen BOPBTL, original/inverted union >= 0.4",
            "mixed_raw": "frozen mixed-A decoder, original/inverted union >= 0.4",
            "context_safe": "mixed_raw candidates + frozen 71-feature context verifier >= 0.05",
            "context_f1": "mixed_raw candidates + frozen 71-feature context verifier >= 0.15",
            "single_safe": "mixed_raw candidates + frozen single-image-hard-negative verifier >= 0.075",
            "single_f1": "mixed_raw candidates + frozen single-image-hard-negative verifier >= 0.15",
        },
        "truths": {
            "dataset_support": "saved nonzero effective-alpha mask",
            "visible_rgb3": "maximum absolute RGB difference from paired target >= 3",
            "visible_luma3": "absolute grayscale difference from paired target >= 3; primary",
        },
        "inference": "damaged image only; full image; no manual ROI, clean reference, truth, retraining, or threshold tuning",
        "aggregation": "pooled pixels plus source-level macro F1; shallow/medium/heavy remain grouped within source",
        "dependencies": {str(p): sha(p) for p in dependencies},
    }
    OUT.mkdir(parents=True)
    for name in ("masks", "truth", "review"):
        (OUT / name).mkdir()
    write_json(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    write_json(OUT / "status.json", {"status": "running", "completed": 0, "total": len(chosen)})

    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    base_model, base_provenance = detector._load_model()
    base_model.cpu().float().eval().requires_grad_(False)
    mixed_model = mixed_verifier.load_model("mixed")
    context_model = joblib.load(context_selection["model"]["path"])
    single_model = joblib.load(paired_selection["arms"]["single_hard"]["model"]["path"])

    records = []
    started = time.perf_counter()
    peak = psutil.Process().memory_info().rss
    for index, row in enumerate(chosen):
        sample_id = row["sample_id"]
        clean_path = DATA / row["clean_path"]
        degraded_path = DATA / row["degraded_path"]
        support_path = DATA / row["mask_path"]
        clean_rgb, damaged_rgb = load_rgb(clean_path), load_rgb(degraded_path)
        clean_gray, gray = load_gray(clean_path), load_gray(degraded_path)
        support = load_gray(support_path) > 0
        truths = {
            "dataset_support": support,
            "visible_rgb3": np.max(np.abs(damaged_rgb.astype(np.int16) - clean_rgb.astype(np.int16)), axis=2) >= 3,
            "visible_luma3": np.abs(gray.astype(np.int16) - clean_gray.astype(np.int16)) >= 3,
        }
        assert all(not np.any(t & ~support) for t in truths.values())
        truth_paths = {}
        for name, truth in truths.items():
            rel = f"truth/{sample_id}_{name}.png"
            Image.fromarray(truth.astype(np.uint8) * 255).save(OUT / rel)
            truth_paths[name] = rel

        bp, bq = candidate.predict(base_model, gray)
        base_raw = np.maximum(bp, bq) >= 0.4
        mp, mq = candidate.predict(mixed_model, gray)
        mixed_raw = np.maximum(mp, mq) >= 0.4
        x37, labels, _ = candidate.features(gray, mp, mq, mixed_raw)
        x71, _ = context.context_features(gray, labels, x37)
        masks = {
            "base_raw": base_raw,
            "mixed_raw": mixed_raw,
            "context_safe": classifier_mask(context_model, x71, labels, 0.05),
            "context_f1": classifier_mask(context_model, x71, labels, 0.15),
            "single_safe": classifier_mask(single_model, x71, labels, 0.075),
            "single_f1": classifier_mask(single_model, x71, labels, 0.15),
        }
        assert all(not np.any(masks[m] & ~mixed_raw) for m in METHODS if m not in ("base_raw", "mixed_raw"))
        outputs = {}
        for method, mask in masks.items():
            rel = f"masks/{sample_id}_{method}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(OUT / rel)
            outputs[method] = {"mask_path": rel, "mask_sha256": sha(OUT / rel), "scores": {k: score(mask, v) for k, v in truths.items()}}
        records.append({
            "sample_id": sample_id,
            "source_id": row["source_id"],
            "split": row["split"],
            "level": row["level"],
            "clean_path": str(clean_path),
            "degraded_path": str(degraded_path),
            "support_path": str(support_path),
            "truth_paths": truth_paths,
            "visible_coverages": {k: float(v.mean()) for k, v in truths.items()},
            "candidate_regions": int(labels.max()),
            "outputs": outputs,
        })
        peak = max(peak, psutil.Process().memory_info().rss)
        write_json(OUT / "records.json", records)
        write_json(OUT / "status.json", {"status": "running", "completed": index + 1, "total": len(chosen)})
        print(f"[{index + 1}/{len(chosen)}] {sample_id}  elapsed={time.perf_counter() - started:.1f}s", flush=True)

    summary = aggregate(records)
    write_json(OUT / "summary.json", summary)
    for source_id in sorted({r["source_id"] for r in records}):
        make_sheet(source_id, records)
    report(summary)

    # Recompute every saved mask score and verify frozen inputs before completion.
    for path, digest in protocol["dependencies"].items():
        assert sha(path) == digest, f"Changed dependency: {path}"
    for row in records:
        truths = {k: load_gray(OUT / v) > 0 for k, v in row["truth_paths"].items()}
        for method, output in row["outputs"].items():
            path = OUT / output["mask_path"]
            assert sha(path) == output["mask_sha256"]
            mask = load_gray(path) > 0
            for name, truth in truths.items():
                assert score(mask, truth) == output["scores"][name]
    assert aggregate(records) == summary
    runtime = {
        "seconds": time.perf_counter() - started,
        "images": len(records),
        "saved_masks": len(records) * len(METHODS),
        "gpu_used": False,
        "peak_rss_GiB": peak / 2**30,
        "base_model": base_provenance,
        "downloads": 0,
        "training": False,
    }
    write_json(OUT / "runtime.json", runtime)
    audit_out = {
        "status": "passed",
        "records": len(records),
        "sources": len({r["source_id"] for r in records}),
        "masks_verified": len(records) * len(METHODS),
        "scores_recomputed": len(records) * len(METHODS) * len(TRUTHS),
        "protocol_sha256": sha(OUT / "protocol.json"),
        "records_sha256": sha(OUT / "records.json"),
        "summary_sha256": sha(OUT / "summary.json"),
    }
    write_json(OUT / "audit.json", audit_out)
    write_json(OUT / "status.json", {"status": "complete"})
    print(json.dumps({"audit": audit_out, "runtime": runtime, "test_primary": summary["test"]["all"]["visible_luma3"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
