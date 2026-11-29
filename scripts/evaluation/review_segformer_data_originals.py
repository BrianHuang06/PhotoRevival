"""All seven original MarkedImages exports, with the already-frozen three detectors.

Added after input-provenance audit; no training/checkpoint/threshold changes.
The historical1024cache review is retained as a separate comparison.
"""
from __future__ import annotations
import argparse
import csv
import gc
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.evaluation import evaluate_segformer_data_ablation as ev

exp, OUT = ev.exp, ev.OUT
FOLDER = OUT / "original_resolution_review"


def run():
    import torch
    exp.configure()
    p = exp.check()
    assert (OUT / "real_review/records.json").exists(), "Finish historical input review first"
    assert not (FOLDER / "records.json").exists(), "Preserve completed original export review"
    index_path = ROOT / "MarkedImages/indexes/dataset_index.csv"
    with index_path.open(encoding="utf-8-sig", newline="") as handle:
        index = {r["dataset_id"]: r for r in csv.DictReader(handle)}
    rows = []
    for old in p["real_cohort"]:
        meta = index[old["id"]]
        path = ROOT / "MarkedImages" / meta["export_path"]
        assert exp.sha(path) == meta["export_sha256"]
        image = exp.rgb(path)
        cached = exp.rgb(old["path"])
        rows.append({"id": old["id"], "source_id": meta["source_id"], "path": str(path), "sha256": exp.sha(path),
                     "shape": list(image.shape), "historical_input": old["path"], "historical_input_sha256": old["sha256"],
                     "historical_shape": list(cached.shape), "same_decoded_input": bool(np.array_equal(image, cached))})
    manifest = {"schema": "frozen_segformer_data_original_export_review_v1", "rows": rows,
                "protocol_sha256": exp.sha(OUT / "protocol.json"), "frozen_selections_sha256": exp.sha(OUT / "frozen_selections.json"),
                "source_index_sha256": exp.sha(index_path), "script_sha256": exp.sha(__file__), "main_evaluator_sha256": exp.sha(ev.__file__),
                "input_preprocessing": "Decode source export as RGB only; no resizing, denoising or contrast change",
                "role": "Additional qualitative original-export comparison after resolution provenance finding; all same7sources; no training or selection",
                "checkpoint_or_threshold_changed": False, "used_for_training_or_selection": False}
    if (FOLDER / "cohort.json").exists():
        assert exp.read(FOLDER / "cohort.json") == manifest
    else:
        exp.write(FOLDER / "cohort.json", manifest)
    configs = {a: ev.export_config(a) for a in exp.ARMS}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    records = []
    for row in rows:
        image = exp.rgb(row["path"])
        folder = FOLDER / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["path"], folder / "input.png")
        record = {**row, "methods": {}}
        for arm in exp.ARMS:
            result = ev.NativeZooScratchDetector(configs[arm], "cuda").detect_with_details(image)
            restored = ev.repair(image, result.mask)
            for kind, array in (("mask", result.mask), ("overlay", ev.overlay(image, result.mask)), ("repair", restored)):
                Image.fromarray(array).save(folder / f"{arm}_{kind}.png")
            np.savez_compressed(folder / f"{arm}_score.npz", score=result.score)
            record["methods"][arm] = {"coverage": float((result.mask > 0).mean()), "metadata": result.metadata,
                                       "mask_sha256": exp.sha(folder / f"{arm}_mask.png"), "repair_sha256": exp.sha(folder / f"{arm}_repair.png")}
            assert not result.metadata["uses_annotations"] and not result.metadata["resize"]
            assert np.array_equal(restored[result.mask == 0], image[result.mask == 0])
        h, w = image.shape[:2]
        center = (max(0, w // 2 - 192), max(0, h // 2 - 192), min(w, w // 2 + 192), min(h, h // 2 + 192))
        boxes = [("contact.png", (0, 0, w, h)), ("native_center.png", center)]
        if row["id"] in ev.DETAIL_BOXES:
            boxes.append(("native_detail.png", ev.DETAIL_BOXES[row["id"]]))
        for filename, box in boxes:
            cw, ch = box[2] - box[0], box[3] - box[1]
            if filename == "contact.png":
                ratio = min(1., 330 / cw)
                display = (round(cw * ratio), round(ch * ratio))
            else:
                display = (cw, ch)
            parts = [[("原始导出输入", "input.png")] + [(ev.NAMES[a] + " 检测", f"{a}_overlay.png") for a in exp.ARMS],
                     [("原始导出输入", "input.png")] + [(ev.NAMES[a] + " Telea", f"{a}_repair.png") for a in exp.ARMS]]
            board = Image.new("RGB", (4 * display[0], 2 * (display[1] + 30)), (20, 30, 40))
            draw = ImageDraw.Draw(board)
            for j, row_parts in enumerate(parts):
                for i, (title, path) in enumerate(row_parts):
                    x, y = i * display[0], j * (display[1] + 30)
                    draw.text((x + 3, y + 3), title, font=font, fill="white")
                    panel = Image.open(folder / path).convert("RGB").crop(box)
                    if panel.size != display:
                        panel = panel.resize(display, Image.Resampling.LANCZOS)
                    board.paste(panel, (x, y + 30))
            board.save(folder / filename)
        records.append(record)
        print("Original export", row["id"], f"{w}x{h}", {a: round(v["coverage"], 6) for a, v in record["methods"].items()}, flush=True)
    exp.write(FOLDER / "records.json", records)
    ev._load.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


def verify():
    cohort = exp.read(FOLDER / "cohort.json")
    assert cohort["protocol_sha256"] == exp.sha(OUT / "protocol.json")
    assert cohort["frozen_selections_sha256"] == exp.sha(OUT / "frozen_selections.json")
    assert cohort["script_sha256"] == exp.sha(__file__) and cohort["main_evaluator_sha256"] == exp.sha(ev.__file__)
    frozen = exp.read(OUT / "frozen_selections.json")
    count, parity = 0, []
    for row in exp.read(FOLDER / "records.json"):
        folder = FOLDER / row["id"]
        image = exp.rgb(row["path"])
        assert exp.sha(row["path"]) == row["sha256"] == exp.sha(folder / "input.png")
        assert list(image.shape) == row["shape"]
        for arm, method in row["methods"].items():
            mask, restored = exp.gray(folder / f"{arm}_mask.png"), exp.rgb(folder / f"{arm}_repair.png")
            with np.load(folder / f"{arm}_score.npz") as z:
                score = z["score"]
            assert score.shape == image.shape[:2] and score.dtype == np.float32 and np.isfinite(score).all()
            assert np.array_equal(mask, (score >= frozen[arm]["threshold"]).astype(np.uint8) * 255)
            assert np.array_equal(restored, ev.repair(image, mask))
            assert np.array_equal(restored[mask == 0], image[mask == 0])
            assert exp.sha(folder / f"{arm}_mask.png") == method["mask_sha256"]
            assert exp.sha(folder / f"{arm}_repair.png") == method["repair_sha256"]
            assert method["metadata"]["uses_annotations"] is False and method["metadata"]["resize"] is False
            assert method["metadata"]["threshold"] == frozen[arm]["threshold"]
            if row["same_decoded_input"]:
                old_folder = OUT / "real_review" / row["id"]
                assert np.array_equal(mask, exp.gray(old_folder / f"{arm}_mask.png"))
                assert np.array_equal(restored, exp.rgb(old_folder / f"{arm}_repair.png"))
                parity.append({"id": row["id"], "arm": arm, "mask_and_repair_identical": True})
            count += 1
    result = {"status": "passed", "original_source_exports": 7, "automatic_mask_and_Telea_replays": count,
              "unchanged_same_pixel_input_parity": parity, "cohort_sha256": exp.sha(FOLDER / "cohort.json"),
              "used_annotations_for_inference": False, "used_for_training_or_selection": False, "real_accuracy_claimed": False}
    exp.write(FOLDER / "verification.json", result)
    print("Original export verification passed", count, "mask/repair replays; parity", len(parity), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "verify"))
    args = ap.parse_args()
    run() if args.stage == "run" else verify()
