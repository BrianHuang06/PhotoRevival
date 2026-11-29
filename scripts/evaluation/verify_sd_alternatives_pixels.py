"""Independent pixel verification and preselected comparison boards.

Reads frozen inputs and existing predictions only. Does not import either
inference driver or its metrics helper, instantiate models, or select examples
by output quality. Incomplete runs produce JSON status but no comparison PNGs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "artifacts/evaluations/osediff_screen_20261016"
OUT = ROOT / "artifacts/evaluations/sd_alternatives_screen_20261016"
PROTOCOL = OLD / "protocol.json"
PROTOCOL_SHA = "35974b0033413a3870ba2865927ed1fe19906eac7e84ba3a42147e37d8e0eccb"
METHODS = {
    "sd15_inpaint_native_s1": "sd15", "sd15_inpaint_native_s1_raw": "sd15",
    "sd15_inpaint_s1": "sd15", "sd15_inpaint_s1_raw": "sd15",
    "sd15_inpaint_s04": "sd15", "sd15_inpaint_s04_raw": "sd15",
    "diffbir_v21": "diffbir", "diffbir_stage1_diagnostic": "diffbir",
    "diffbir_v21_oracle_writeback": "diffbir",
}
REAL_METHODS = ("sd15_inpaint_native_s1", "sd15_inpaint_s1", "sd15_inpaint_s04", "diffbir_v21")
PRESERVED_METHODS = {"sd15_inpaint_native_s1", "sd15_inpaint_s1", "sd15_inpaint_s04", "diffbir_v21_oracle_writeback"}
# Fixed by group/level/source order before inspecting new model outputs.
BOARD_IDS = ("marked_texture_v3__clean_near_000400_medium", "lrp_img50_medium", "damaged_obvious_001115")
ABS_TOL = 1e-8
REL_TOL = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def load(path, mode="RGB"):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert(mode)


def independently_measure(reference, prediction, damaged, support):
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    damaged = np.asarray(damaged, dtype=np.float64)
    support_values = np.asarray(support)
    if not np.isin(support_values, [0, 255]).all():
        raise ValueError("Scoring mask is not strictly binary")
    mask = support_values > 0
    if not mask.any():
        raise ValueError("Empty support mask")
    if reference.shape != prediction.shape or reference.shape != damaged.shape or mask.shape != reference.shape[:2]:
        raise ValueError("Input/reference/output/mask dimensions disagree")
    residual = prediction - reference
    if not np.isfinite(residual).all():
        raise ValueError("Nonfinite prediction residual")
    full_mse = float(np.sum(np.square(residual), dtype=np.float64) / residual.size)
    region_residual = residual[mask]
    masked_mse = float(np.sum(np.square(region_residual), dtype=np.float64) / region_residual.size)
    def psnr(mse):
        return None if mse == 0 else float(20 * math.log10(255.0) - 10 * math.log10(mse))
    outside = ~mask
    return {
        "full_mse": full_mse, "full_psnr_db": psnr(full_mse),
        "masked_mse": masked_mse, "masked_psnr_db": psnr(masked_mse),
        "perfect_full": full_mse == 0, "perfect_masked": masked_mse == 0,
        "full_ssim": float(structural_similarity(reference, prediction, data_range=255.0, channel_axis=2)),
        "outside_change_mae": float(np.abs(prediction[outside] - damaged[outside]).mean()) if outside.any() else None,
        "outside_reference_mae": float(np.abs(prediction[outside] - reference[outside]).mean()) if outside.any() else None,
        "mask_fraction": float(np.count_nonzero(mask) / mask.size),
        "damaged_pixels": int(np.count_nonzero(mask)), "outside_pixels": int(np.count_nonzero(outside)),
    }


def record_path(row, method):
    base = OUT / METHODS[method]
    if "clean_path" not in row and method == "diffbir_v21":
        return base / "real" / f"{row['id']}__{method}.json"
    return base / "predictions" / row["id"] / f"{method}.json"


def valid_record_image(record, row, method):
    if record.get("id") != row["id"] or record.get("source_id") != row["source_id"] or record.get("method") != method:
        raise ValueError("Prediction record identity mismatch")
    if "clean_path" in row and record.get("group") != row["group"]:
        raise ValueError("Prediction group mismatch")
    image_path = (ROOT / record["image_path"]).resolve()
    # Refuse alternate locations or accidentally recorded unrelated outputs.
    image_path.relative_to(OUT.resolve())
    actual_sha = sha(image_path)
    if actual_sha != record["image_sha256"]:
        raise ValueError("Saved prediction SHA256 differs from record")
    prediction = load(image_path)
    if list(prediction.size) != row["original_size"]:
        raise ValueError("Saved prediction is not at original dimensions")
    return prediction, image_path, actual_sha


def verify():
    result = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Independent remeasurement of new predictions only; old metrics previously checked separately.",
        "status": "running", "protocol_sha256": sha(PROTOCOL), "script_sha256": sha(Path(__file__)),
        "formula": "RGB float64 at native size; binary support; PSNR=20log10(255)-10log10(MSE); SSIM data_range255 channel_axis2",
        "tolerance": {"absolute": ABS_TOL, "relative": REL_TOL},
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "Pillow", "scikit-image")},
        "board_sample_ids_preselected": list(BOARD_IDS), "paired": [], "real": [], "missing": [], "errors": [],
    }
    if result["protocol_sha256"] != PROTOCOL_SHA:
        result["errors"].append({"stage": "protocol", "error": "Frozen protocol SHA256 changed"})
        result["status"] = "failed"
        return result, None
    protocol = read(PROTOCOL)
    for row in protocol["samples"] + protocol["real_samples"]:
        try:
            for key in ("degraded_path", "clean_path", "mask_path"):
                if key not in row:
                    continue
                expected = row.get(key.replace("_path", "_sha256"))
                if expected and sha(ROOT / row[key]) != expected:
                    raise ValueError(f"Frozen source changed: {key}")
            damaged = load(ROOT / row["degraded_path"])
            if list(damaged.size) != row["original_size"]:
                raise ValueError("Frozen input dimension mismatch")
            paired = "clean_path" in row
            reference = load(ROOT / row["clean_path"]) if paired else None
            support = load(ROOT / row["mask_path"], "L") if paired else None
        except Exception as exc:
            result["errors"].append({"id": row["id"], "stage": "sources", "error": repr(exc)})
            continue
        for method in METHODS if paired else REAL_METHODS:
            path = record_path(row, method)
            if not path.is_file():
                result["missing"].append({"id": row["id"], "method": method, "record_path": relative(path)})
                continue
            entry = {"id": row["id"], "method": method, "record_path": relative(path), "status": "running"}
            try:
                record = read(path)
                prediction, image_path, actual_sha = valid_record_image(record, row, method)
                entry.update(image_path=relative(image_path), image_sha256=actual_sha, record_sha256=sha(path))
                if paired:
                    values = independently_measure(reference, prediction, damaged, support)
                    mismatches = []
                    for key, expected in values.items():
                        if key not in record:
                            mismatches.append({"metric": key, "reason": "missing_metric"})
                            continue
                        recorded = record[key]
                        if isinstance(expected, bool) or expected is None:
                            matches = recorded is expected
                        elif isinstance(expected, int):
                            matches = recorded == expected
                        else:
                            matches = isinstance(recorded, (int, float)) and math.isfinite(recorded) and math.isclose(recorded, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL)
                        if not matches:
                            mismatches.append({"metric": key, "recorded": recorded, "recomputed": expected})
                    entry.update(recomputed=values, mismatches=mismatches, group=row["group"])
                    if method in PRESERVED_METHODS and values["outside_change_mae"] not in (None, 0.0):
                        mismatches.append({"metric": "outside_change_mae", "reason": "writeback_changed_outside_support"})
                    if mismatches:
                        raise ValueError(f"{len(mismatches)} metric or writeback mismatches")
                else:
                    entry["reference_available"] = False
                    entry["quality_metrics_computed"] = False
                entry["status"] = "passed"
            except Exception as exc:
                entry["status"] = "failed"
                entry["error"] = repr(exc)
                result["errors"].append({"id": row["id"], "method": method, "error": repr(exc)})
            result["paired" if paired else "real"].append(entry)
    result["expected_paired_records"] = len(protocol["samples"]) * len(METHODS)
    result["expected_real_records"] = len(protocol["real_samples"]) * len(REAL_METHODS)
    result["passed_paired_records"] = sum(x["status"] == "passed" for x in result["paired"])
    result["passed_real_records"] = sum(x["status"] == "passed" for x in result["real"])
    result["status"] = "failed" if result["errors"] else "incomplete" if result["missing"] else "passed"
    return result, protocol


def font(size):
    for name in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def sources_for_board(row):
    sid = row["id"]
    paired = "clean_path" in row
    entries = [("Input", ROOT / row["degraded_path"], "Damaged input"),
               ("Reference", ROOT / row["clean_path"] if paired else None,
                "Before synthetic damage" if paired else "No reference image"),
               ("Telea", OLD / "predictions" / sid / "telea.png" if paired else None,
                "Known mask, radius 3" if paired else "Not run on this real image"),
               ("Existing SDXL + LoRA", OLD / "predictions" / sid / "sdxl_lora_full.png" if paired else None,
                "Original support writeback" if paired else "No comparable whole-image run"),
               ("OSEDiff", OLD / "predictions" / sid / "osediff.png" if paired else OLD / "real" / (sid + ".png"),
                "Whole-image output; no mask")]
    for label, method in (("SD1.5 native mask | PRIMARY", "sd15_inpaint_native_s1"),
                          ("SD1.5 cell8 s=1.0 | diagnostic", "sd15_inpaint_s1"),
                          ("SD1.5 cell8 s=0.4 | diagnostic", "sd15_inpaint_s04"), ("DiffBIR v2.1", "diffbir_v21")):
        record = read(record_path(row, method))
        description = "Whole-image output; no mask" if method == "diffbir_v21" else "Original support writeback"
        entries.append((label, ROOT / record["image_path"], description))
    return entries


def create_boards(protocol, verification):
    # The entire requested screen must be complete and independently valid.
    if verification["status"] != "passed":
        return {"status": "not_generated", "reason": "All new paired and real results must first pass verification."}
    lookup = {r["id"]: r for r in protocol["samples"] + protocol["real_samples"]}
    prepared = []
    for sid in BOARD_IDS:
        row = lookup[sid]
        entries = sources_for_board(row)
        for _, path, _ in entries:
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"Required existing comparison image missing: {path}")
        prepared.append((row, entries))
    folder = OUT / "comparisons"
    folder.mkdir(parents=True, exist_ok=True)
    generated = []
    cell_w, image_h, label_h, gap, header, footer = 500, 380, 68, 20, 112, 65
    columns, rows = 3, 3
    canvas_w = columns * cell_w + (columns + 1) * gap
    canvas_h = header + rows * (image_h + label_h) + (rows + 1) * gap + footer
    f_title, f_label, f_note = font(25), font(21), font(16)
    for row, entries in prepared:
        canvas = Image.new("RGB", (canvas_w, canvas_h), "#f4f6f8")
        draw = ImageDraw.Draw(canvas)
        paired = "clean_path" in row
        title = f"PhotoRevival | {'thin damage' if row.get('group') == 'thin' else 'broad aging' if paired else 'real photo'} | {row['id']}"
        draw.text((gap, 18), title, font=f_title, fill="#142b3a")
        draw.text((gap, 55), "Same original image dimensions; aspect-preserving display resize only. No sharpening or selected best-of outputs.", font=f_note, fill="#334e60")
        draw.text((gap, 80), "Preselected development example; inspect all per-image results before judging performance.", font=f_note, fill="#334e60")
        source_info = []
        for index, (label, path, description) in enumerate(entries):
            col, row_index = index % columns, index // columns
            x = gap + col * (cell_w + gap)
            y = header + gap + row_index * (image_h + label_h + gap)
            draw.rectangle((x, y, x + cell_w, y + label_h + image_h), fill="white", outline="#cbd5df")
            draw.text((x + 12, y + 10), label, font=f_label, fill="#142b3a")
            draw.text((x + 12, y + 40), description, font=f_note, fill="#425c6a")
            if path is None:
                text = "NO REFERENCE" if index == 1 else "NOT RUN"
                bbox = draw.textbbox((0, 0), text, font=f_title)
                draw.text((x + (cell_w - (bbox[2] - bbox[0])) / 2, y + label_h + image_h / 2), text, font=f_title, fill="#71818b")
                source_info.append({"label": label, "available": False, "reason": description})
                continue
            original = load(path)
            if list(original.size) != row["original_size"]:
                raise ValueError(f"Comparison dimensions changed: {path}")
            fitted = ImageOps.contain(original, (cell_w - 4, image_h - 4), Image.Resampling.LANCZOS)
            canvas.paste(fitted, (x + (cell_w - fitted.width) // 2, y + label_h + (image_h - fitted.height) // 2))
            source_info.append({"label": label, "available": True, "image_path": relative(path),
                                "image_sha256": sha(path), "native_size": list(original.size)})
        note = ("Known synthetic masks are supplied to Telea / SDXL / SD1.5; OSEDiff and DiffBIR are blind. Reference may retain original grain/blur."
                if paired else "Real image has no reference: no PSNR/SSIM. SD1.5 uses the existing assistant partial mask, which is not a gold annotation.")
        draw.text((gap, canvas_h - 47), note, font=f_note, fill="#334e60")
        path = folder / (row["id"] + "__all_methods.png")
        temporary = path.with_suffix(".tmp.png")
        canvas.save(temporary)
        os.replace(temporary, path)
        generated.append({"id": row["id"], "path": relative(path), "sha256": sha(path), "sources": source_info})
    manifest = {"status": "complete", "selection": "Fixed medium example IDs before observing new outputs; real case fixed by original protocol.",
                "display": "3 columns x 3 rows, equal panels, native image aspect ratio, Lanczos display resizing, no sharpening, no crops.",
                "verification_script_sha256": sha(Path(__file__)), "boards": generated}
    write(folder / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    verification, protocol = verify()
    if not args.verify_only:
        try:
            verification["comparison_boards"] = create_boards(protocol, verification)
        except Exception as exc:
            verification["comparison_boards"] = {"status": "failed", "error": repr(exc)}
            verification["errors"].append({"stage": "comparison_boards", "error": repr(exc)})
            verification["status"] = "failed"
    else:
        verification["comparison_boards"] = {"status": "not_requested"}
    destination = OUT / "validation/verification.json"
    write(destination, verification)
    print(json.dumps({"status": verification["status"], "paired_passed": verification.get("passed_paired_records", 0),
                      "real_passed": verification.get("passed_real_records", 0), "missing": len(verification["missing"]),
                      "errors": len(verification["errors"]), "report": relative(destination)}, ensure_ascii=False), flush=True)
    if verification["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
