"""Frozen real-core confirmation, synthetic retention, and predicted-mask Telea."""
from __future__ import annotations
import argparse
import gc
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import compare_real_segformer_original_loss as exp
from scripts.evaluation.confirm_segformer_scratch_lines import repair, mse, overlay
from photo_revival.native_zoo_detection import NativeZooScratchDetector, _load

OUT = exp.OUT
NAMES = {"frozen": "A 当前权重", "synthetic": "B 继续合成训练", "mixed_real": "C 混合真实监督"}


def score_path(arm, sid):
    return (exp.base.OUT / "original512/native_confirmation/scores" if arm == "frozen" else OUT / arm / "synthetic/scores") / f"{sid}.npz"


def repair_synthetic(arm, rows, threshold):
    cases = []
    for index, row in enumerate(rows, 1):
        image, clean = exp.rgb(row["files"]["input"]["path"]), exp.rgb(row["clean_path"])
        with np.load(score_path(arm, row["id"])) as z:
            mask = (z["score"] >= threshold).astype(np.uint8) * 255
        restored = repair(image, mask)
        folder = OUT / arm / "synthetic/outputs" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(folder / "mask.png")
        Image.fromarray(restored).save(folder / "repair.png")
        case = {k: row[k] for k in ("id", "source_id", "group", "control")}
        case.update(whole_mse=mse(restored, clean), input_mse=mse(image, clean), mask_sha256=exp.sha(folder / "mask.png"), repair_sha256=exp.sha(folder / "repair.png"))
        if not row["control"]:
            truth, ignore = exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0
            case.update(normal_mse=mse(restored, clean, ~truth & ~ignore), scratch_mse=mse(restored, clean, truth))
        assert np.array_equal(restored[mask == 0], image[mask == 0])
        cases.append(case)
        if index % 200 == 0:
            print(arm, "synthetic fixedTelea", index, "/702", flush=True)
    damaged = [r for r in cases if not r["control"]]
    return {"cases": cases, "all": {k: float(np.mean([r[k] for r in damaged])) for k in ("whole_mse", "input_mse", "normal_mse", "scratch_mse")},
            "control_mse": float(np.mean([r["whole_mse"] for r in cases if r["control"]]))}


def gate(results):
    p = exp.check()
    a, b = results["synthetic"], results["mixed_real"]
    rule = p["gates"]
    clauses = {"calibration_eligible": exp.read(OUT / "frozen_selections.json")["mixed_real"]["eligible"],
               "real_core_source_recall_gain5points": b["real"]["metrics"]["core_source_macro_recall"] >= a["real"]["metrics"]["core_source_macro_recall"] + rule["core_source_recall_gain"],
               "every_real_normal_source_budget": b["real"]["metrics"]["worst_source_normal_fpr"] <= rule["normal_fpr_max_each_confirmation_source"],
               "real_crop_anti_flooding": b["real"]["metrics"]["max_crop_coverage"] <= rule["whole_crop_selection_max_each"],
               "synthetic_fragment_recall_drop_at_most2points": b["synthetic"]["metrics"]["fragments"]["source_macro_recall"] >= a["synthetic"]["metrics"]["fragments"]["source_macro_recall"] - rule["synthetic_fragment_recall_drop_max"],
               "synthetic_normal_repair_mse_no_increase": b["synthetic"]["repairs"]["all"]["normal_mse"] <= a["synthetic"]["repairs"]["all"]["normal_mse"]}
    paired = []
    lookup = {r["id"]: r for r in a["real"]["records"]}
    for r in b["real"]["records"]:
        old, new = lookup[r["id"]]["thresholds"][str(a["threshold"])], r["thresholds"][str(b["threshold"])]
        if new["positive_pixels"]:
            paired.append({"id": r["id"], "core_recall_difference": new["core_recall"] - old["core_recall"]})
    return {"candidate": "mixed_real", "reference": "synthetic", "clauses": clauses, "numeric_gates_passed": all(clauses.values()),
            "positive_source_differences": paired, "no_confident_population_CI": "Only3historicallyreviewedpositiveconfirmationsources; descriptive only", "product_default_changed": False}


def confirm():
    import torch
    exp.configure()
    p = exp.check()
    frozen = exp.read(OUT / "frozen_selections.json")
    assert not (OUT / "confirmation.json").exists(), "Preserve completed confirmation"
    opening = {"protocol_sha256": exp.sha(OUT / "protocol.json"), "frozen_selections_sha256": exp.sha(OUT / "frozen_selections.json"),
               "evaluator_sha256": exp.sha(__file__), "real_sources": 6, "synthetic_images": 702, "checkpoint_selection": False}
    if (OUT / "confirmation_opening.json").exists():
        assert opening == exp.read(OUT / "confirmation_opening.json")
    else:
        exp.write(OUT / "confirmation_opening.json", opening)
    results = {}
    for arm in exp.ARMS:
        path = OUT / arm / "confirmation.json"
        if path.exists():
            results[arm] = exp.read(path)
            continue
        choice = frozen[arm]
        assert exp.sha(choice["checkpoint"]) == choice["checkpoint_sha256"] and exp.sha(OUT / arm / "selection.json") == choice["selection_sha256"]
        model = exp.load(arm).requires_grad_(False)
        points = tuple(dict.fromkeys([choice["threshold"], .5]))
        records = exp.evaluate_real(model, p["evaluation"]["confirmation"], OUT / arm / "real_confirmation/scores", points)
        for row in p["evaluation"]["confirmation"]:
            folder = OUT / arm / "real_confirmation/outputs" / row["id"]
            folder.mkdir(parents=True, exist_ok=True)
            image = exp.rgb(row["image"])
            with np.load(OUT / arm / "real_confirmation/scores" / f'{row["id"]}.npz') as z:
                mask = (z["score"] >= choice["threshold"]).astype(np.uint8) * 255
            restored = repair(image, mask)
            assert np.array_equal(restored[mask == 0], image[mask == 0])
            Image.fromarray(mask).save(folder / "mask.png")
            Image.fromarray(restored).save(folder / "repair.png")
        real = {"records": records, "metrics": exp.aggregate(records, choice["threshold"]), "fixed05": exp.aggregate(records, .5)}
        if arm == "frozen":
            synthetic_records = []
            for row in p["synthetic_confirmation"]:
                path_score = score_path(arm, row["id"])
                with np.load(path_score) as z:
                    score = z["score"]
                record = {k: row[k] for k in ("id", "source_id", "group", "control")}
                record["score_sha256"] = exp.sha(path_score)
                if row["control"]:
                    record.update(pixels=score.size, selected=exp.base.parent.curve_counts(score, thresholds=points))
                else:
                    record["curve"] = exp.base.parent.curve_counts(score, exp.gray(row["files"]["truth"]["path"]) > 0, exp.gray(row["files"]["ignore"]["path"]) > 0, points)
                synthetic_records.append(record)
        else:
            synthetic_records = exp.base.parent.evaluate(model, p["synthetic_confirmation"], OUT / arm / "synthetic/scores", points)
        repairs = repair_synthetic(arm, p["synthetic_confirmation"], choice["threshold"])
        synthetic = {"records": synthetic_records, "metrics": exp.base.parent.aggregate(synthetic_records, choice["threshold"]), "fixed05": exp.base.parent.aggregate(synthetic_records, .5), "repairs": repairs}
        result = {"threshold": choice["threshold"], "checkpoint_sha256": choice["checkpoint_sha256"], "real": real, "synthetic": synthetic}
        exp.write(path, result)
        results[arm] = result
        print("CONFIRMED", arm, "real", real["metrics"], "syntheticshortR", synthetic["metrics"]["fragments"]["source_macro_recall"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    exp.write(OUT / "confirmation.json", {"arms": results, "comparison": gate(results), "product_default_changed": False})
    exp.write(OUT / "status.json", {"status": "confirmed", "confirmation_opened": True, "default_changed": False})


def config(arm):
    p, frozen = exp.check(), exp.read(OUT / "frozen_selections.json")[arm]
    protocol = exp.base.OUT / "protocol.json" if arm == "frozen" else OUT / "protocol.json"
    value = {"schema": "native512_detector_zoo_research_v1", "arm": "segformer_b0", "threshold": frozen["threshold"],
             "checkpoint": frozen["checkpoint"], "checkpoint_sha256": frozen["checkpoint_sha256"], "protocol": str(protocol), "protocol_sha256": exp.sha(protocol),
             "model_implementation_sha256": p["model_implementation_sha256"], "line_models_sha256": p["line_models_sha256"], "research_only": True, "resize": False}
    path = OUT / f"{arm}_research_detector.json"
    exp.write(path, value)
    return path


def board(folder, filename, image, arm_arrays, box, overview=False):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    w, h = box[2] - box[0], box[3] - box[1]
    ratio = min(1., 330 / w) if overview else 1.
    display = round(w * ratio), round(h * ratio)
    canvas = Image.new("RGB", (4 * display[0], 2 * (display[1] + 32)), (22, 29, 38))
    draw = ImageDraw.Draw(canvas)
    for j, kind in enumerate(("overlay", "repair")):
        panels = [("原始输入", image)] + [(NAMES[a] + (" 检测" if j == 0 else " Telea"), arm_arrays[a][kind]) for a in exp.ARMS]
        for i, (title, array) in enumerate(panels):
            x, y = i * display[0], j * (display[1] + 32)
            draw.text((x + 3, y + 5), title, font=font, fill="white")
            part = Image.fromarray(array).crop(box)
            if part.size != display:
                part = part.resize(display, Image.Resampling.LANCZOS)
            canvas.paste(part, (x, y + 32))
    canvas.save(folder / filename)


def real7():
    import torch
    exp.configure()
    p = exp.check()
    assert (OUT / "confirmation.json").exists() and not (OUT / "real7/records.json").exists()
    configs = {a: config(a) for a in exp.ARMS}
    records = []
    for row in p["real7"]:
        assert exp.sha(row["path"]) == row["sha256"] and row["source_id"] not in {r["source_id"] for r in p["real_train"]}
        image = exp.rgb(row["path"])
        folder = OUT / "real7" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["path"], folder / "input.png")
        methods, arrays = {}, {}
        for arm in exp.ARMS:
            detail = NativeZooScratchDetector(configs[arm], "cuda").detect_with_details(image)
            restored = repair(image, detail.mask)
            assert not detail.metadata["uses_annotations"] and not detail.metadata["resize"] and np.array_equal(restored[detail.mask == 0], image[detail.mask == 0])
            arrays[arm] = {"overlay": overlay(image, detail.mask), "repair": restored}
            np.savez_compressed(folder / f"{arm}_score.npz", score=detail.score)
            for suffix, array in (("mask", detail.mask), *arrays[arm].items()):
                Image.fromarray(array).save(folder / f"{arm}_{suffix}.png")
            methods[arm] = {"coverage": float((detail.mask > 0).mean()), "metadata": detail.metadata, "mask_sha256": exp.sha(folder / f"{arm}_mask.png"), "repair_sha256": exp.sha(folder / f"{arm}_repair.png")}
        h, w = image.shape[:2]
        board(folder, "contact.png", image, arrays, (0, 0, w, h), True)
        board(folder, "native_center.png", image, arrays, (w // 2 - 192, h // 2 - 192, w // 2 + 192, h // 2 + 192))
        if row["id"] in ("damaged_obvious_000759", "damaged_obvious_000803"):
            box = (260, 190, 600, 710) if row["id"].endswith("759") else (235, 140, 650, 750)
            board(folder, "native_detail.png", image, arrays, box)
        records.append({**row, "methods": methods})
        print("Real7", row["id"], {a: round(v["coverage"], 6) for a, v in methods.items()}, flush=True)
    exp.write(OUT / "real7/records.json", records)
    _load.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("confirm", "real7"))
    args = ap.parse_args()
    {"confirm": confirm, "real7": real7}[args.stage]()
