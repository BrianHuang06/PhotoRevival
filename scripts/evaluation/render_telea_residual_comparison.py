"""Render the three preregistered native-image comparisons after evaluation.

CPU only. This script reads the frozen protocol and completed evaluation records;
it never changes an experiment input, prediction, metric, or frozen source file.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/telea_residual_pilot_20261018"
DESTINATION = OUT / "visual_review"
COLUMNS = (
    ("clean", "Clean reference"),
    ("input", "Damaged input"),
    ("telea", "Telea"),
    ("A", "A: Telea + residual"),
    ("B", "B: + base SD"),
    ("C", "C: + SD + LoRA"),
)
PANEL_SIDE = 288


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_picture(path, mode="RGB"):
    from PIL import Image
    with Image.open(path) as image:
        # Match the evaluator's orientation convention; do not apply enhancement.
        return image.convert(mode)


def load_plan():
    protocol_path = OUT / "protocol.json"
    protocol = read(protocol_path)
    protocol_digest = sha(protocol_path)
    if protocol_digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Frozen protocol hash mismatch")
    frozen = read(OUT / "evaluation_freeze.json")
    if signature(frozen["config"]) != frozen["signature"] or frozen["config"]["protocol_sha256"] != protocol_digest:
        raise ValueError("Evaluation freeze does not match the protocol")
    summary = read(OUT / "evaluation_summary.json")
    if summary["status"] != "complete" or summary["missing"]:
        raise RuntimeError("Render only after the full evaluation has completed")
    if summary["protocol_sha256"] != protocol_digest or summary["evaluator_signature"] != frozen["signature"]:
        raise ValueError("Evaluation summary refers to a different frozen experiment")
    for name, count in (("head_predictions", 216), ("diagnostic_predictions", 72), ("references", 36)):
        if summary["observed_" + name] != count or summary["expected_" + name] != count:
            raise ValueError("Evaluation counts differ from the complete preregistered scope")
    dev = [row for row in protocol["samples"] if row["group"] == "dev"]
    if len(dev) != 36 or len({row["source_id"] for row in dev}) != 12:
        raise ValueError("Unexpected development scope")
    records = read(OUT / "evaluation_records.json")
    lookup = {}
    for record in records:
        key = (record["id"], record["method"], record["seed"])
        if key in lookup:
            raise ValueError("Repeated evaluation record identity")
        lookup[key] = record
    expected = {(row["id"], method, seed) for row in dev
                for method in ("telea", "A", "B", "C", "C_zero_sd")
                for seed in ((None,) if method == "telea" else (42, 817))}
    if set(lookup) != expected:
        raise RuntimeError("The consolidated evaluation records do not contain all324 expected entries")
    selection = protocol["preselected_visual_review"]
    if not selection["selection_before_training"] or len(selection["samples"]) != 3:
        raise ValueError("Three training-before preregistered examples are required")
    sample_lookup = {row["id"]: row for row in dev}
    chosen = []
    for item in selection["samples"]:
        row = sample_lookup[item["id"]]
        if (item["seed"] != 42 or item["level"] != "medium" or row["level"] != "medium"
                or item["source_id"] != row["source_id"]):
            raise ValueError("Preselected visual identity mismatch")
        chosen.append(row)
    if len({row["source_id"] for row in chosen}) != 3:
        raise ValueError("Repeated preselected source")
    return protocol, chosen, lookup


def checked_row(row, records):
    import numpy as np
    inputs = {}
    for role in ("clean", "degraded", "mask"):
        path = local(row[role + "_path"])
        if sha(path) != row[role + "_sha256"]:
            raise ValueError(f"Changed frozen source image: {row['id']}:{role}")
        inputs[role] = dict(path=relative(path), sha256=sha(path))
    clean = load_picture(local(inputs["clean"]["path"]))
    damaged = load_picture(local(inputs["degraded"]["path"]))
    mask = np.asarray(load_picture(local(inputs["mask"]["path"]), "L"))
    if not np.isin(mask, [0, 255]).all() or not (mask > 0).any():
        raise ValueError("Expected a nonempty original binary support mask")
    support = mask > 0
    clean_array = np.asarray(clean, dtype=np.float64)
    prepared, metadata = [], []
    for method, label in COLUMNS:
        if method == "clean":
            image, score = clean.copy(), 0.0
            source = dict(**inputs["clean"], role=method, label=label, masked_mse=score,
                          metric_note="The paired clean reference compared with itself")
        elif method == "input":
            image = damaged.copy()
            score = float(((np.asarray(image, dtype=np.float64) - clean_array) ** 2)[support].mean())
            source = dict(**inputs["degraded"], role=method, label=label, masked_mse=score,
                          metric_note="Original frozen damaged image; display context only")
        else:
            seed = None if method in ("input", "telea") else 42
            record = records[(row["id"], method, seed)]
            if record["source_id"] != row["source_id"] or record["level"] != "medium":
                raise ValueError("Prediction record identity does not match the chosen source")
            path = OUT / "predictions" / row["id"] / (method if seed is None else f"{method}__seed{seed}") / "record.json"
            if read(path) != record:
                raise ValueError("Consolidated record differs from its original per-output record")
            output = record["outputs"]["writeback"]
            image_path = local(output["path"])
            if sha(image_path) != output["sha256"]:
                raise ValueError(f"Changed prediction image: {image_path}")
            image = load_picture(image_path)
            score = record["primary_metrics"]["masked_mse"]
            if not isinstance(score, (float, int)) or not math.isfinite(score):
                raise ValueError("Missing or nonfinite native masked MSE")
            source = dict(role=method, label=label, seed=seed, path=relative(image_path), sha256=sha(image_path),
                          record_path=relative(path), record_sha256=sha(path), masked_mse=score)
            if method == "input" and not np.array_equal(np.asarray(image), np.asarray(damaged)):
                raise ValueError("Input reference no longer equals the original damaged image")
        if image.size != clean.size or tuple(row["original_size"]) != image.size or support.shape != (image.height, image.width):
            raise ValueError("Selected native images are not aligned")
        measured = float(((np.asarray(image, dtype=np.float64) - clean_array) ** 2)[support].mean())
        if abs(measured - score) > 1e-9:
            raise ValueError("Displayed masked MSE differs from the saved full-resolution pixels")
        prepared.append((label, image, score))
        metadata.append(source)
    return prepared, dict(id=row["id"], source_id=row["source_id"], level=row["level"], seed=42,
                          native_size=list(clean.size), original_inputs=inputs, columns=metadata)


def fonts():
    from PIL import ImageFont
    choices = [Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/segoeui.ttf"),
               Path("C:/Windows/Fonts/msyh.ttc")]
    path = next((p for p in choices if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("No expected Windows font is available")
    return path, {size: ImageFont.truetype(str(path), size) for size in (17, 19, 21, 30)}


def render():
    from PIL import Image, ImageDraw
    protocol, rows, records = load_plan()
    # Resolve all required data before writing any output; never skip a weak result.
    prepared = [(row, *checked_row(row, records)) for row in rows]
    font_path, font = fonts()
    margin, gutter, top, row_height = 24, 12, 96, 390
    width = 2 * margin + len(COLUMNS) * PANEL_SIDE + (len(COLUMNS) - 1) * gutter
    height = top + len(prepared) * row_height + 64
    canvas = Image.new("RGB", (width, height), "#f3f5f8")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 18), "Telea + SDXL + LoRA residual correction pilot", font=font[30], fill="#17212d")
    draw.text((margin, 60), "Preregistered examples | observed v3 development data | medium damage | seed 42", font=font[19], fill="#435369")
    sources = []
    for index, (row, panels, metadata) in enumerate(prepared):
        row_top = top + index * row_height
        draw.text((margin, row_top), f"{row['source_id']}  /  {row['id']}", font=font[19], fill="#17212d")
        panel_top = row_top + 62
        display = []
        for column, (label, image, score) in enumerate(panels):
            left = margin + column * (PANEL_SIDE + gutter)
            draw.text((left, row_top + 31), label, font=font[21], fill="#17212d")
            draw.rectangle((left, panel_top, left + PANEL_SIDE - 1, panel_top + PANEL_SIDE - 1),
                           fill="white", outline="#ccd3dd")
            factor = min(PANEL_SIDE / image.width, PANEL_SIDE / image.height)
            target_size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
            preview = image.resize(target_size, Image.Resampling.LANCZOS)
            position = (left + (PANEL_SIDE - preview.width) // 2, panel_top + (PANEL_SIDE - preview.height) // 2)
            canvas.paste(preview, position)
            draw.text((left, panel_top + PANEL_SIDE + 7), f"mask MSE: {score:.3f}", font=font[19], fill="#435369")
            display.append(dict(column=column, native_size=list(image.size), displayed_size=list(preview.size),
                                position_xy=list(position)))
        metadata["display"] = display
        metadata["row_index"] = index
        sources.append(metadata)
    draw.text((margin, height - 54), "Full images, identical aspect-preserving LANCZOS thumbnails; no crop, enhancement, or metric-based selection.", font=font[17], fill="#435369")
    draw.text((margin, height - 29), "mask MSE uses saved native pixels and the original known damage mask (lower is better); these are development examples.", font=font[17], fill="#435369")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    output = DESTINATION / "preselected_comparison.png"
    temporary = output.with_suffix(".tmp")
    canvas.save(temporary, "PNG")
    temporary.replace(output)
    manifest = dict(status="complete", created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                    protocol_sha256=sha(OUT / "protocol.json"), evaluation_records_sha256=sha(OUT / "evaluation_records.json"),
                    evaluation_summary_sha256=sha(OUT / "evaluation_summary.json"), renderer_sha256=sha(Path(__file__)),
                    font=dict(path=str(font_path), sha256=sha(font_path)), preselection=protocol["preselected_visual_review"],
                    order="exact protocol sample order; exact clean,input,telea,A,B,C column order",
                    selected_by_metrics=False, metrics_recomputed_from_native_pixels=True, originals_rewritten=False,
                    display=dict(rows=3, columns=6, panel_side=PANEL_SIDE, resampling="LANCZOS",
                                 aspect_ratio_preserved=True, cropped=False, enhancement=False),
                    sources=sources, output=dict(path=relative(output), sha256=sha(output), size=list(canvas.size)))
    write(DESTINATION / "preselected_comparison_sources.json", manifest)
    print(json.dumps(dict(status="complete", output=relative(output), size=list(canvas.size),
                          source_manifest=relative(DESTINATION / "preselected_comparison_sources.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    render()
