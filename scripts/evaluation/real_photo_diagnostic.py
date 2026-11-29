"""Freeze and run the real-photo diagnostic without inventing reference scores.

The reviewed mask arm is assistant-annotated, NOT human ground truth. Source
photographs, masks and settings are frozen before any restoration is inspected.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "MarkedImages"
RELEASE = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"
OUTPUT = ROOT / "artifacts/evaluations/real_photo_mask_diagnostic_20260910"
LORA = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
SEED = 20260910


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def opened(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def phash(path):
    import cv2
    gray = opened(path).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coeff = cv2.dct(np.asarray(gray, dtype=np.float32))[:8, :8]
    bits = coeff > np.median(coeff.ravel()[1:])
    bits[0, 0] = False
    return bits.ravel()


def bucket(row):
    tags = set(row["damage_label_list"].split("|"))
    line = bool(tags & {"scratch", "crack", "fold"})
    area = bool(tags & {"stain", "mold"})
    structure = bool(tags & {"tear", "missing_region"})
    if (line and area) or structure:
        return "mixed"
    if line:
        return "linear"
    if area:
        return "area"
    return None


def sheet(items, dest, path_key="input_path"):
    cell_w, cell_h = 300, 284
    canvas = Image.new("RGB", (cell_w * 4, cell_h * ((len(items) + 3) // 4)), "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    for n, item in enumerate(items):
        im = ImageOps.contain(opened(item[path_key]), (290, 240), Image.Resampling.LANCZOS)
        x, y = (n % 4) * cell_w, (n // 4) * cell_h
        canvas.paste(im, (x + (cell_w - im.width) // 2, y + 4))
        draw.text((x + 5, y + 247), item["sample_id"].replace("damaged_obvious_", "") + " / " + item["bucket"], fill="black")
        draw.text((x + 5, y + 263), item.get("damage_labels", "")[:44], fill="black")
    canvas.save(dest, quality=91)


def prepare():
    if (OUTPUT / "candidates.json").exists():
        raise FileExistsError("Candidate list exists; do not silently resample")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    index = rows(DATASET / "indexes/dataset_index.csv")
    trained = {r["source_id"] for r in rows(RELEASE / "manifest.csv") if r["split"] == "train"}
    training = [r for r in index if r["source_id"] in trained]
    training_sha = {r["export_sha256"] for r in training}
    print(f"Fingerprinting {len(training)} training source photographs", flush=True)
    training_hashes = np.stack([phash(DATASET / r["export_path"]) for r in training])
    candidates, rejected = [], []
    used_sources, used_sha, used_hashes = set(), set(), []
    for category in ("linear", "area", "mixed"):
        pool = [r for r in index if r["dataset_class"] == "damaged_obvious"
                and r["split"] != "test" and bucket(r) == category]
        random.Random(f"{SEED}:{category}").shuffle(pool)
        accepted = 0
        for row in pool:
            sid, source = row["dataset_id"], row["source_id"]
            if sid == "damaged_obvious_000048" or source in trained or source in used_sources or row["export_sha256"] in training_sha | used_sha:
                rejected.append({"sample_id": sid, "reason": "source/hash overlap or previously demonstrated photo"})
                continue
            path = DATASET / row["export_path"]
            fingerprint = phash(path)
            distances = np.count_nonzero(training_hashes != fingerprint, axis=1)
            minimum = int(distances.min())
            within = min((int(np.count_nonzero(h != fingerprint)) for h in used_hashes), default=64)
            if minimum <= 8 or within <= 8:
                rejected.append({"sample_id": sid, "reason": "conservative perceptual-hash exclusion", "train_min_distance": minimum, "candidate_min_distance": within})
                continue
            candidates.append({"sample_id": sid, "source_id": source, "input_path": str(path.resolve()),
                "input_sha256": digest(path), "bucket": category, "damage_labels": row["damage_label_list"],
                "original_split": row["split"], "content_type_metadata": row["content_type"],
                "color_mode_metadata": row["color_mode"], "training_phash_min_distance": minimum,
                "training_phash_nearest_source": training[int(distances.argmin())]["source_id"]})
            used_sources.add(source)
            used_sha.add(row["export_sha256"])
            used_hashes.append(fingerprint)
            accepted += 1
            if accepted >= 24:
                break
    for start in range(0, len(candidates), 12):
        sheet(candidates[start:start + 12], OUTPUT / f"candidates_{start // 12 + 1:02d}.jpg")
    write_json(OUTPUT / "candidates.json", {"selection_seed": SEED, "items": candidates,
        "training_manifest_sha256": digest(RELEASE / "manifest.csv"), "training_source_count": len(trained),
        "held_out_dataset_test_split": True, "rejected": rejected,
        "limitations": ["pHash exclusion is conservative screening, not a proof against all near duplicates.",
                        "Damage/content labels are inherited automatic metadata and need visual review.",
                        "This is a development diagnostic, not an untouched final benchmark."]})
    print(f"Candidate list ready: {len(candidates)} photographs", flush=True)


def annotate():
    """Rasterize assistant-authored geometry recorded BEFORE inference."""
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
    if (OUTPUT / "protocol.json").exists():
        raise FileExistsError("Protocol already frozen")
    candidates = {r["sample_id"]: r for r in read_json(OUTPUT / "candidates.json")["items"]}
    annotation = read_json(OUTPUT / "assistant_annotations.json")
    samples = []
    for a in annotation["items"]:
        item = dict(candidates[a["sample_id"]])
        im = opened(item["input_path"])
        width, height = im.size
        auto = TwoStageRestorationPipeline.detect_preview(im, sensitivity=0.5, target_size=256)
        # Geometry is normalized [0,1] in original EXIF-oriented coordinates.
        reviewed = Image.new("L", im.size, 0)
        draw = ImageDraw.Draw(reviewed)
        for shape in a["shapes"]:
            if any(not (0 <= v <= 1) for point in shape["points"] for v in point):
                raise ValueError("Annotation points must be normalized in [0,1]")
            pts = [(round(x * (width - 1)), round(y * (height - 1))) for x, y in shape["points"]]
            if shape["type"] == "polygon":
                draw.polygon(pts, fill=255)
            elif shape["type"] == "line":
                stroke = max(1, round(shape["width"] * max(width, height)))
                draw.line(pts, fill=255, width=stroke, joint="curve")
            elif shape["type"] == "ellipse":
                draw.ellipse((*pts[0], *pts[1]), fill=255)
            else:
                raise ValueError("Unknown annotation primitive")
        item.update(mask_review_origin="assistant_visual", mask_review_notes=a["notes"],
                    visual_damage_group=a.get("visual_damage_group", item["bucket"]),
                    intervention_status="local_intervention_hypothesis" if a["shapes"] else "uncertain_no_intervention")
        for name, mask in (("auto", auto), ("assistant", reviewed)):
            directory = OUTPUT / "masks" / name
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{item['sample_id']}.png"
            mask.save(path)
            item[f"{name}_mask_path"] = str(path)
            item[f"{name}_mask_sha256"] = digest(path)
            item[f"{name}_mask_nonzero_fraction"] = float((np.asarray(mask) > 0).mean())
        preview_dir = OUTPUT / "annotation_previews"
        preview_dir.mkdir(exist_ok=True)
        panels = [im]
        for mask in (auto, reviewed):
            tint = Image.new("RGB", im.size, "#ff3040")
            tint = Image.blend(im, tint, 0.5)
            panels.append(Image.composite(tint, im, mask))
        canvas = Image.new("RGB", (3 * 420, 460), "#eeeeee")
        labels = ("Original", "Automatic mask", "Assistant annotation (NOT human GT)")
        for n, (panel, label) in enumerate(zip(panels, labels)):
            panel = ImageOps.contain(panel, (410, 420), Image.Resampling.LANCZOS)
            canvas.paste(panel, (n * 420 + (420 - panel.width) // 2, 28))
            ImageDraw.Draw(canvas).text((n * 420 + 5, 7), label, fill="black")
        canvas.save(preview_dir / f"{item['sample_id']}.jpg", quality=91)
        samples.append(item)
    if len(samples) != 30 or len({r["source_id"] for r in samples}) != 30:
        raise ValueError("Expected 30 independent sources")
    protocol = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": "exploratory_real_photo_diagnostic",
        "annotation_origin": "assistant_visual_not_human_ground_truth", "human_ratings": "pending",
        "sample_count": len(samples), "seed": 42, "target_size": 256, "strength": 0.4,
        "guidance_scale": 7.5, "num_inference_steps": 10, "blend_factor": 1.0,
        "stage2_strength": 0.0, "use_swinir": False, "base_model": str(BASE), "lora_path": str(LORA),
        "base_model_index_sha256": digest(BASE / "model_index.json"),
        "lora_sha256": digest(LORA / "adapter_model.safetensors"),
        "annotations_sha256": digest(OUTPUT / "assistant_annotations.json"),
        "candidate_list_sha256": digest(OUTPUT / "candidates.json"),
        "pipeline_sha256": digest(ROOT / "src/photo_revival/two_stage_restoration.py"),
        "arms": {"A": ["base", "auto"], "B": ["lora", "auto"], "C": ["base", "assistant"], "D": ["lora", "assistant"]},
        "full_reference_available": False,
        "limitations": ["No clean references: no PSNR/SSIM/LPIPS fidelity scores.",
            "Assistant annotations are hypotheses about visible local damage; no human ground truth is claimed.",
            "No human preference/identity judgments are inferred from automated diagnostics.",
            "Outside-mask pixel preservation is enforced by compositing and is not a learned innovation.",
            "All 30 photographs are development samples; their metadata train/validation names do not imply use in LoRA training.",
            "The original proposed 10/10/10 true-damage strata could not be confirmed. Metadata strata are retained but visual interpretation is separate: 21 local-intervention hypotheses, 9 uncertain preservation controls.",
            "Empty assistant masks skip diffusion and are excluded from active-mask LoRA efficacy comparisons.",
            "Photographs may contain unclear detail at a 256-pixel working size; do not extrapolate to high-resolution quality."],
        "samples": samples}
    write_json(OUTPUT / "protocol_draft.json", protocol)
    print("30-source masks and draft protocol ready for overlay inspection", flush=True)


def freeze():
    if (OUTPUT / "protocol.json").exists():
        raise FileExistsError("Protocol already frozen")
    protocol = read_json(OUTPUT / "protocol_draft.json")
    assert digest(OUTPUT / "assistant_annotations.json") == protocol["annotations_sha256"]
    for item in protocol["samples"]:
        assert digest(item["input_path"]) == item["input_sha256"]
        for kind in ("auto", "assistant"):
            assert digest(item[f"{kind}_mask_path"]) == item[f"{kind}_mask_sha256"]
    protocol["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(OUTPUT / "protocol.json", protocol)
    (OUTPUT / "protocol.sha256").write_text(digest(OUTPUT / "protocol.json"), encoding="ascii")
    print("Protocol frozen before inference", flush=True)


def inspect(sample_ids):
    candidates = {r["sample_id"]: r for r in read_json(OUTPUT / "candidates.json")["items"]}
    directory = OUTPUT / "input_inspection"
    directory.mkdir(exist_ok=True)
    for sid in sample_ids.split(","):
        sid = sid if sid.startswith("damaged_obvious_") else "damaged_obvious_" + sid
        item = candidates[sid]
        im = ImageOps.contain(opened(item["input_path"]), (900, 900), Image.Resampling.LANCZOS)
        im.save(directory / f"{sid}.jpg", quality=95)
        print(sid, im.size)


def selection_review():
    """Re-examine frozen inputs after feedback; never rewrite the experiment."""
    protocol = read_json(OUTPUT / "protocol.json")
    directory = OUTPUT / "selection_reassessment"
    directory.mkdir(exist_ok=True)
    for start in range(0, len(protocol["samples"]), 6):
        group = protocol["samples"][start:start + 6]
        canvas = Image.new("RGB", (3 * 420, 2 * 440), "#eeeeee")
        draw = ImageDraw.Draw(canvas)
        for n, item in enumerate(group):
            im = ImageOps.contain(opened(item["input_path"]), (408, 403), Image.Resampling.LANCZOS)
            x, y = (n % 3) * 420, (n // 3) * 440
            draw.text((x + 8, y + 8), item["sample_id"].replace("damaged_obvious_", ""), fill="black")
            canvas.paste(im, (x + (420 - im.width) // 2, y + 29))
        canvas.save(directory / f"inputs_{start // 6 + 1:02d}.jpg", quality=95)
    audit_path = directory / "audit.json"
    if audit_path.exists():
        import html
        audit = read_json(audit_path)
        decisions = {r["sample_id"]: r for r in audit["items"]}
        if set(decisions) != {s["sample_id"] for s in protocol["samples"]}:
            raise ValueError("Selection reassessment must cover the original 30 sources")
        visible = [s for s in protocol["samples"] if decisions[s["sample_id"]]["decision"]
                   in {"visible_local_damage_candidate", "extreme_damage_separate"}]
        canvas = Image.new("RGB", (3 * 420, 2 * 440), "#eeeeee")
        cards = []
        for n, item in enumerate(visible):
            decision = decisions[item["sample_id"]]
            im = ImageOps.contain(opened(item["input_path"]), (408, 403), Image.Resampling.LANCZOS)
            x, y = n % 3 * 420, n // 3 * 440
            ImageDraw.Draw(canvas).text((x + 8, y + 8), item["sample_id"].replace("damaged_obvious_", ""), fill="black")
            canvas.paste(im, (x + (420 - im.width) // 2, y + 29))
            token = hashlib.sha256(item["input_path"].encode()).hexdigest()[:20]
            src = f"images/{token}.webp"
            if not (OUTPUT / "blind_review" / src).exists():
                raise FileNotFoundError(src)
            cards.append(f'<article><h2>{html.escape(item["sample_id"])}</h2><a href="{src}" target="_blank"><img src="{src}"></a><p>{html.escape(decision["reason"])}</p></article>')
        canvas.save(directory / "visible_damage_shortlist.jpg", quality=95)
        excluded = ''.join(f'<li><b>{html.escape(r["sample_id"])}</b>：{html.escape(r["reason"])}</li>'
                           for r in audit["items"] if r["sample_id"] not in {s["sample_id"] for s in visible})
        page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原图选样复核</title><style>body{max-width:1280px;margin:auto;padding:24px;background:#f5f2ed;color:#292929;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}.notice{background:#fff0d6;border-left:5px solid #ab6529;padding:18px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:20px}article{background:white;padding:15px;border-radius:10px}h2{font-size:17px}img{width:100%;height:380px;object-fit:contain}li{margin:14px 0}</style><h1>本轮选样复核：先确认原图是否有明确破损</h1><div class="notice">原 30 张选样未达到明显破损修复主实验要求。以下 6 张可见划伤、裂损或腐蚀，其中 000784 属于极端损坏，需要单独分析；其余 24 张暂排除主实验。此处是助手在用户反馈后的复核，不是人工金标准，也不是事后重算胜率的新测试集。</div><p>以下均为破损原图，点击可放大。000197 的划痕较细，应放大查看。现有掩码仍须重新核对。</p><div class="grid">''' + ''.join(cards) + '</div><h2>其余 24 张暂排除的原因</h2><p>暂排除不等于认定完全无损；轻微、仅边缘或性质不明的痕迹不应混入当前主修复评价。</p><ul>' + excluded + '</ul></html>'
        (OUTPUT / "blind_review/selection_review.html").write_text(page, encoding="utf-8")
        review = OUTPUT / "blind_review/review.html"
        if review.exists():
            old = review.read_text(encoding="utf-8")
            if 'id="selection-warning"' not in old:
                review.write_text(old.replace('<main>', '<main>' + selection_warning(), 1), encoding="utf-8")
    print(f"Input-only review sheets: {directory}", flush=True)


def selection_warning():
    if not (OUTPUT / "selection_reassessment/audit.json").exists():
        return ""
    return '<div id="selection-warning" style="background:#fff0d6;border-left:5px solid #ab6529;padding:16px;margin-bottom:18px"><strong>本轮选样未达标：暂停用于明显破损修复评价。</strong><br>30 张中有 24 张不符合主样本要求，无需继续为本批评分；已填评价可导出保留。<a href="selection_review.html">查看原图复核与逐张原因</a>。原图、输出及现有回答均保留。</div>'


def run(arm, limit):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import shutil
    import psutil
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
    protocol = read_json(OUTPUT / "protocol.json")
    assert digest(OUTPUT / "protocol.json") == (OUTPUT / "protocol.sha256").read_text(encoding="ascii")
    assert digest(ROOT / "src/photo_revival/two_stage_restoration.py") == protocol["pipeline_sha256"]
    assert digest(LORA / "adapter_model.safetensors") == protocol["lora_sha256"]
    assert digest(BASE / "model_index.json") == protocol["base_model_index_sha256"]
    model, mask_kind = protocol["arms"][arm]
    dest = OUTPUT / "predictions" / arm
    dest.mkdir(parents=True, exist_ok=True)
    record_path = OUTPUT / f"records_{arm}.json"
    records = read_json(record_path) if record_path.exists() else []
    for record in records:
        if record["status"] == "ok":
            assert digest(record["prediction_path"]) == record["prediction_sha256"]
    done = {r["sample_id"] for r in records if r["status"] == "ok"}
    remaining = [r for r in protocol["samples"] if r["sample_id"] not in done]
    if limit:
        remaining = remaining[:limit]
    if not remaining:
        print(f"{arm}: already complete", flush=True)
        return
    if shutil.disk_usage(OUTPUT).free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB disk headroom")
    print(f"{arm}: {len(remaining)} remaining; available RAM {psutil.virtual_memory().available/2**30:.2f} GiB", flush=True)
    pipeline = TwoStageRestorationPipeline(str(BASE), str(LORA) if model == "lora" else None, device="cuda")
    start_load = time.monotonic()
    try:
        torch.cuda.reset_peak_memory_stats()
        pipeline.load_sdxl()
        pipeline.sdxl_pipe.set_progress_bar_config(disable=True)
        for item in remaining:
            assert digest(item["input_path"]) == item["input_sha256"]
            assert digest(item[f"{mask_kind}_mask_path"]) == item[f"{mask_kind}_mask_sha256"]
            start = time.monotonic()
            im = opened(item["input_path"])
            with Image.open(item[f"{mask_kind}_mask_path"]) as m:
                mask = m.convert("L")
            working, fitted_size = pipeline._prepare_working_image(im, protocol["target_size"])
            working_mask = pipeline._mask_to_working(mask, fitted_size, working.size)
            diffusion_executed = working_mask.getbbox() is not None
            result = pipeline.run(im, mode="restore", use_swinir=False, seed=protocol["seed"],
                stage1_strength=protocol["strength"], stage2_strength=0,
                guidance_scale=protocol["guidance_scale"], num_inference_steps=protocol["num_inference_steps"],
                target_size=protocol["target_size"], blend_factor=1.0, external_mask=mask)["final"]
            assert result.size == im.size
            prediction_path = dest / f"{item['sample_id']}.png"
            result.save(prediction_path)
            # Input-change diagnostics are NOT restoration quality metrics.
            original = np.asarray(im, dtype=np.int16)
            output = np.asarray(result, dtype=np.int16)
            change = np.abs(original - output)
            support = np.asarray(mask) > 0
            outside_max = int(change[~support].max()) if (~support).any() else None
            if outside_max not in (None, 0):
                raise RuntimeError("Unmasked original pixels changed despite local-only settings")
            record = {"sample_id": item["sample_id"], "source_id": item["source_id"], "arm": arm,
                "model": model, "mask_kind": mask_kind, "mask_sha256": item[f"{mask_kind}_mask_sha256"],
                "input_sha256": item["input_sha256"], "protocol_sha256": digest(OUTPUT / "protocol.json"),
                "seed": protocol["seed"], "status": "ok", "prediction_path": str(prediction_path),
                "diffusion_executed": diffusion_executed, "intervention_status": item["intervention_status"],
                "prediction_sha256": digest(prediction_path), "elapsed_seconds": time.monotonic() - start,
                "width": im.width, "height": im.height, "mask_nonzero_fraction": float(support.mean()),
                "mean_absolute_input_change_in_mask": float(change[support].mean()) if support.any() else 0.0,
                "outside_mask_max_input_change": outside_max, "full_reference_available": False,
                "psnr_db": None, "ssim": None, "human_preference": None,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                "available_ram_bytes_after": psutil.virtual_memory().available}
            records.append(record)
            write_json(record_path, records)
            print(f"{arm} {len(records)}/30 {item['sample_id']} {record['elapsed_seconds']:.2f}s allocated={record['peak_cuda_allocated_bytes']/2**30:.2f}GiB", flush=True)
            del original, output, change, im, result, support
        write_json(OUTPUT / f"resource_{arm}.json", {"wall_seconds_this_invocation": time.monotonic() - start_load,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "free_disk_bytes": shutil.disk_usage(OUTPUT).free, "protocol_sha256": digest(OUTPUT / "protocol.json")})
    finally:
        pipeline.cleanup()


def report():
    import statistics
    protocol = read_json(OUTPUT / "protocol.json")
    protocol_hash = digest(OUTPUT / "protocol.json")
    if protocol_hash != (OUTPUT / "protocol.sha256").read_text(encoding="ascii"):
        raise ValueError("Frozen protocol changed")
    records = {arm: {r["sample_id"]: r for r in read_json(OUTPUT / f"records_{arm}.json")}
               for arm in "ABCD"}
    expected = {s["sample_id"] for s in protocol["samples"]}
    for arm in "ABCD":
        if set(records[arm]) != expected or any(r["status"] != "ok" for r in records[arm].values()):
            raise ValueError(f"Incomplete arm {arm}")
        if any(r["protocol_sha256"] != protocol_hash for r in records[arm].values()):
            raise ValueError(f"Arm {arm} does not match the frozen protocol")
    checks = []
    for sample in protocol["samples"]:
        sid = sample["sample_id"]
        for left, right in (("A", "B"), ("C", "D")):
            a, b = records[left][sid], records[right][sid]
            for key in ("mask_sha256", "input_sha256", "seed", "protocol_sha256"):
                if a[key] != b[key]:
                    raise ValueError(f"Unmatched comparison: {sid} {key}")
            for r in (a, b):
                if digest(r["prediction_path"]) != r["prediction_sha256"]:
                    raise ValueError("Prediction changed after run")
            checks.append({"sample_id": sid, "pair": left + right,
                           "outputs_byte_identical": a["prediction_sha256"] == b["prediction_sha256"]})
    write_json(OUTPUT / "comparison_integrity.json", checks)
    # A portable, no-network reviewer page. Mapping remains in a separate key
    # and the displayed images have no method names. No ratings are prefilled.
    blind = OUTPUT / "blind_review"
    blind.mkdir(exist_ok=True)
    asset_dir = blind / "images"
    asset_dir.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    tasks, key = [], []
    for s in protocol["samples"]:
        for pair in ("AB", "CD", "AC", "BD"):
            ordered = list(pair)
            rng.shuffle(ordered)
            key.append({"sample_id": s["sample_id"], "left_arm": ordered[0], "right_arm": ordered[1], "pair": pair})
    rng.shuffle(key)
    def preview(path, token):
        im = ImageOps.contain(opened(path), (1100, 1100), Image.Resampling.LANCZOS)
        # Lossless WebP previews; full-resolution lossless outputs remain in
        # predictions/. Only the three current panels are decoded by the UI.
        filename = token + ".webp"
        im.save(asset_dir / filename, format="WEBP", lossless=True, method=3)
        return "images/" + filename
    source_by_id = {s["sample_id"]: s for s in protocol["samples"]}
    images = {}
    for number, task in enumerate(key, 1):
        task["task_id"] = f"R{number:03d}"
        sid = task["sample_id"]
        refs = []
        paths = [source_by_id[sid]["input_path"], records[task["left_arm"]][sid]["prediction_path"],
                 records[task["right_arm"]][sid]["prediction_path"]]
        for path in paths:
            token = hashlib.sha256(path.encode()).hexdigest()[:20]
            if token not in images:
                images[token] = preview(path, token)
            refs.append(token)
        tasks.append({"task_id": task["task_id"], "images": refs})
    write_json(OUTPUT / "blind_review_key_private.json", key)
    template = (Path(__file__).with_name("real_photo_review_template.html")).read_text(encoding="utf-8")
    page = template.replace("__SELECTION_WARNING__", selection_warning()).replace("__DIAGNOSTIC_DATA__", json.dumps({"tasks": tasks, "images": images,
        "protocol_sha256": digest(OUTPUT / "protocol.json")}, ensure_ascii=False).replace("</", "<\\/"))
    (blind / "review.html").write_text(page, encoding="utf-8")
    summary = {"sample_count": 30, "successful_outputs": sum(len(x) for x in records.values()),
        "actual_diffusion_calls": sum(r["diffusion_executed"] for group in records.values() for r in group.values()),
        "mask_origin_C_D": "assistant_visual_not_human_ground_truth", "human_ratings_received": 0,
        "blind_comparison_pairs": ["AB", "CD", "AC", "BD"], "blind_task_count": len(tasks),
        "reference_metrics": "unavailable", "protocol_sha256": digest(OUTPUT / "protocol.json"),
        "arms": {arm: {"mean_seconds_per_image": statistics.mean(r["elapsed_seconds"] for r in group.values()),
            "median_wall_seconds_per_image": statistics.median(r["elapsed_seconds"] for r in group.values()),
            "median_wall_seconds_active_diffusion": statistics.median(r["elapsed_seconds"] for r in group.values() if r["diffusion_executed"]),
            "wall_timing_over_120s": [{"sample_id": r["sample_id"], "seconds": r["elapsed_seconds"]}
                for r in group.values() if r["elapsed_seconds"] > 120],
            "peak_cuda_allocated_GiB": max(r["peak_cuda_allocated_bytes"] for r in group.values()) / 2**30,
            "peak_cuda_reserved_GiB": max(r["peak_cuda_reserved_bytes"] for r in group.values()) / 2**30,
            "empty_mask_count": sum(r["mask_nonzero_fraction"] == 0 for r in group.values()),
            "diffusion_calls": sum(r["diffusion_executed"] for r in group.values()),
            "mean_mask_nonzero_fraction": statistics.mean(r["mask_nonzero_fraction"] for r in group.values())}
            for arm, group in records.items()}, "pair_checks": checks}
    write_json(OUTPUT / "summary.json", summary)
    # Fixed source ordering, never select examples according to model results.
    example_dir = OUTPUT / "comparisons"
    example_dir.mkdir(exist_ok=True)
    for s in protocol["samples"]:
        panels = [("Original", s["input_path"])] + [(arm + " " + " / ".join(protocol["arms"][arm]),
                  records[arm][s["sample_id"]]["prediction_path"]) for arm in "ABCD"]
        canvas = Image.new("RGB", (5 * 350, 390), "#eeeeee")
        for n, (label, path) in enumerate(panels):
            im = ImageOps.contain(opened(path), (340, 350), Image.Resampling.LANCZOS)
            canvas.paste(im, (n * 350 + (350 - im.width) // 2, 30))
            ImageDraw.Draw(canvas).text((n * 350 + 4, 8), label, fill="black")
        canvas.save(example_dir / f"{s['sample_id']}.jpg", quality=93)
    # Regions chosen from previously inspected source damage, independent of
    # whether an output looks favorable. All 30 full comparisons remain above.
    crop_regions = {"damaged_obvious_000192": (0.22, 0.32, 0.76, 0.64),
                    "damaged_obvious_001115": (0.63, 0.47, 1.0, 0.65),
                    "damaged_obvious_000803": (0.23, 0.15, 0.77, 0.75)}
    for sid, region in crop_regions.items():
        sample = source_by_id[sid]
        panels = [("Original", sample["input_path"])] + [(arm + " " + " / ".join(protocol["arms"][arm]),
                  records[arm][sid]["prediction_path"]) for arm in "ABCD"]
        canvas = Image.new("RGB", (5 * 330, 350), "#eeeeee")
        for n, (label, path) in enumerate(panels):
            im = opened(path)
            box = tuple(round(v * (im.width if i % 2 == 0 else im.height)) for i, v in enumerate(region))
            im = ImageOps.contain(im.crop(box), (320, 310), Image.Resampling.LANCZOS)
            canvas.paste(im, (n * 330 + (330 - im.width) // 2, 30))
            ImageDraw.Draw(canvas).text((n * 330 + 4, 8), label, fill="black")
        canvas.save(example_dir / f"{sid}_detail.jpg", quality=95)
    write_json(OUTPUT / "detail_crop_regions.json", crop_regions)
    import importlib.metadata
    import platform
    write_json(OUTPUT / "runtime_versions.json", {"python": platform.python_version(),
        "platform": platform.platform(), "packages": {name: importlib.metadata.version(name)
            for name in ("torch", "diffusers", "transformers", "peft", "Pillow", "numpy")}})
    print(json.dumps({"successful_outputs": summary["successful_outputs"], "review_page": str(blind / "review.html")}), flush=True)


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "inspect", "selection-review", "annotate", "freeze", "run", "run-all", "report", "serve"])
    parser.add_argument("--arm", choices=list("ABCD"))
    parser.add_argument("--sample-ids")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "annotate":
        annotate()
    elif args.action == "freeze":
        freeze()
    elif args.action == "selection-review":
        selection_review()
    elif args.action == "inspect":
        if not args.sample_ids:
            parser.error("--sample-ids is required")
        inspect(args.sample_ids)
    elif args.action == "report":
        report()
    elif args.action == "serve":
        import functools
        from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
        directory = OUTPUT / "blind_review"
        if not (directory / "review.html").exists():
            raise FileNotFoundError("Generate the review page first")
        handler = functools.partial(SimpleHTTPRequestHandler, directory=str(directory))
        print("Read-only blind review at http://127.0.0.1:8874/review.html", flush=True)
        with ThreadingHTTPServer(("127.0.0.1", 8874), handler) as server:
            server.serve_forever()
    elif args.action == "run-all":
        import subprocess
        # Separate processes release Windows mmap/PEFT/offload state completely
        # between arms. Never put two SDXL instances on this 8-GiB GPU together.
        with (OUTPUT / "inference.log").open("a", encoding="utf-8") as log:
            for arm in "ABCD":
                child_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
                child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "run", "--arm", arm],
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", env=child_env)
                try:
                    for line in child.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                except BaseException:
                    child.terminate()
                    child.wait()
                    raise
                code = child.wait()
                if code:
                    raise RuntimeError(f"Arm {arm} failed with code {code}; retained completed outputs for explicit resume")
    else:
        if not args.arm:
            parser.error("--arm is required")
        run(args.arm, args.limit)


if __name__ == "__main__":
    main()
