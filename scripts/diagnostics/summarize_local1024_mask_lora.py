"""Validate completed local-1024 results and prepare transparent visual examples.

This postprocessor never changes the frozen protocol, predictions, or source data.
Examples use worst/median/best *source* differences, always medium damage, seed 42.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/local1024_mask_lora_balanced_20260927"
ARMS = ("A", "B", "C", "D")
METHODS = ("input", "resize_only", "telea", *ARMS)
LABELS = {"A": "A 基础＋原掩码", "B": "B LoRA＋原掩码",
          "C": "C 基础＋扩展掩码", "D": "D LoRA＋扩展掩码",
          "input": "破损输入", "telea": "Telea", "resize_only": "仅缩放写回"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert(mode)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = 0
        self.links = 0

    def handle_starttag(self, tag, attrs):
        self.images += tag == "img"
        for key, value in attrs:
            if key in {"href", "src"}:
                resolved = (OUT / value).resolve()
                assert resolved.is_relative_to(OUT.resolve()) and resolved.is_file(), value
                self.links += 1


def preflight():
    """Check already completed outputs while GPU inference continues unchanged."""
    protocol = read(OUT / "protocol.json")
    protocol_hash = sha(OUT / "protocol.json")
    assert protocol_hash == (OUT / "protocol.sha256").read_text().strip()
    rows = {row["record_id"]: row for row in protocol["validation"]}
    ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 21)
    completed = sorted((OUT / "predictions").glob("*/*.json"))
    assert completed
    minimum_ram, peak_gpu = float("inf"), 0.
    for path in completed:
        record = read(path)
        row = rows[record["record_id"]]
        assert record["protocol_sha256"] == protocol_hash
        output_path = ROOT / record["image_path"]
        assert sha(output_path) == record["image_sha256"]
        output = np.asarray(image(output_path), dtype=np.int64)
        clean = np.asarray(image(ROOT / row["clean_path"]), dtype=np.int64)
        damaged = np.asarray(image(ROOT / row["degraded_path"]), dtype=np.int64)
        support = np.asarray(image(ROOT / row["mask_path"], "L")) > 0
        left, top, right, bottom = row["crop_box"]
        selected = np.zeros(support.shape, dtype=bool)
        selected[top:bottom, left:right] = support[top:bottom, left:right]
        assert np.array_equal(output[~selected], damaged[~selected])
        difference = (output - clean)[selected]
        mse = float((difference ** 2).sum(dtype=np.int64) / difference.size)
        assert abs(mse - record["scores"]["masked_mse"]) < 1e-9
        assert record["stats"]["steps"] == 12 and record["stats"]["finite_decodes"] > 0
        minimum_ram = min(minimum_ram, record["stats"]["available_ram_GiB"])
        peak_gpu = max(peak_gpu, record["stats"]["peak_gpu_GiB"])
    result = dict(passed=True, completed_outputs_checked=len(completed),
                  protocol_sha256=protocol_hash, output_hashes_verified=True,
                  primary_metric_independently_recomputed=True, outside_support_unchanged=True,
                  min_available_ram_GiB=minimum_ram, peak_gpu_allocated_GiB=peak_gpu,
                  partial_only=True, inference_not_changed=True)
    (OUT / "in_progress_output_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main():
    assert read(OUT / "status.json")["status"] == "complete", "Run must finish first"
    protocol = read(OUT / "protocol.json")
    summary = read(OUT / "summary.json")
    records = read(OUT / "records.json")
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    assert len(records) == 2178 and len(protocol["validation"]) == 198
    assert read(OUT / "control_base.json")["passed"]
    assert read(OUT / "control_lora.json")["passed"]
    assert read(OUT / "control_lora.json")["standard_or_disabled_base_exact"]

    rows = {row["record_id"]: row for row in protocol["validation"]}
    sources = sorted({row["source_id"] for row in rows.values()})
    assert len(rows) == 198 and len(sources) == 66
    assert Counter(row["source_id"] for row in rows.values()) == dict.fromkeys(sources, 3)
    cells, grouped, by_source_level = {}, defaultdict(list), {}
    checked_images, outside_pixels = 0, 0
    for row in rows.values():
        by_source_level[row["source_id"], row["level"]] = row
    for record in records:
        rid, arm, seed = record["record_id"], record["arm"], record["seed"]
        key = (rid, arm, seed)
        assert key not in cells, key
        assert arm in METHODS and seed in ((42, 817) if arm in ARMS else (None,))
        row = rows[rid]
        assert (record["source_id"], record["level"], record["crop_box"]) == (
            row["source_id"], row["level"], row["crop_box"])
        path = ROOT / record["image_path"]
        assert sha(path) == record["image_sha256"], str(path)
        restored = np.asarray(image(path), dtype=np.int64)
        clean = np.asarray(image(ROOT / row["clean_path"]), dtype=np.int64)
        damaged = np.asarray(image(ROOT / row["degraded_path"]), dtype=np.int64)
        mask = np.asarray(image(ROOT / row["mask_path"], "L")) > 0
        left, top, right, bottom = row["crop_box"]
        selected = np.zeros(mask.shape, dtype=bool)
        selected[top:bottom, left:right] = mask[top:bottom, left:right]
        assert selected.any()
        assert np.array_equal(restored[~selected], damaged[~selected]), key
        errors = (restored - clean)[selected]
        mse = float(np.square(errors).sum(dtype=np.int64) / errors.size)
        assert abs(mse - record["scores"]["masked_mse"]) < 1e-9, key
        assert record["scores"]["outside_writeback_mae"] == 0
        if arm in ARMS:
            assert record["stats"]["steps"] == 12
            assert record["stats"]["finite_decodes"] > 0
            assert record["protocol_sha256"] == sha(OUT / "protocol.json")
        cells[key] = record
        grouped[row["source_id"], arm].append(mse)
        checked_images += 1
        outside_pixels += int((~selected).sum())

    assert Counter((rid, arm) for rid, arm, _ in cells) == {
        (rid, arm): (2 if arm in ARMS else 1) for rid in rows for arm in METHODS}
    source_means = {key: statistics.mean(values) for key, values in grouped.items()}
    for arm in METHODS:
        expected = statistics.mean(source_means[sid, arm] for sid in sources)
        assert abs(expected - summary["means"][arm]["masked_mse"]) < 1e-9
        assert all(len(grouped[sid, arm]) == (6 if arm in ARMS else 3) for sid in sources)
    for pair, comparison in summary["comparisons"].items():
        if pair == "interaction":
            differences = [(source_means[sid, "D"] - source_means[sid, "C"]) -
                           (source_means[sid, "B"] - source_means[sid, "A"]) for sid in sources]
        else:
            left, right = pair.split("_minus_")
            differences = [source_means[sid, left] - source_means[sid, right] for sid in sources]
        assert abs(statistics.mean(differences) - comparison["mean_difference"]) < 1e-9
        assert sum(value < 0 for value in differences) == comparison["source_wins"]

    gallery = Links()
    gallery.feed((OUT / "index.html").read_text(encoding="utf-8"))
    assert gallery.images == 2574
    for name, expected in protocol["file_hashes"].items():
        assert sha(ROOT / name) == expected, name

    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 21)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    examples = []
    for left, right in (("D", "C"), ("D", "telea")):
        differences = {sid: source_means[sid, left] - source_means[sid, right] for sid in sources}
        order = sorted(sources, key=lambda sid: (differences[sid], sid))
        for sid, rank, label in ((order[-1], "worst", "最差"),
                                 (order[len(order) // 2], "median", "中位"),
                                 (order[0], "best", "最好")):
            row = by_source_level[sid, "medium"]
            rid, box = row["record_id"], row["crop_box"]
            panels = [("干净参考", image(ROOT / row["clean_path"]).crop(box)),
                      ("破损输入", image(ROOT / row["degraded_path"]).crop(box)),
                      ("Telea", image(ROOT / cells[rid, "telea", None]["image_path"]).crop(box)),
                      ("最终写回掩码", image(ROOT / row["mask_path"], "L").crop(box))]
            panels.extend((LABELS[arm], image(ROOT / cells[rid, arm, 42]["image_path"]).crop(box)) for arm in ARMS)
            canvas = Image.new("RGB", (1600, 954), "#f5f3ee")
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 10), f"{LABELS[left]} − {LABELS[right]}：{label}来源差值 {differences[sid]:+.3f}（负数更好）", font=font, fill="#173d30")
            draw.text((12, 44), "来源排序平均三个等级、两个种子；图片固定显示该来源的中度样本、种子 42。", font=small, fill="#333333")
            draw.text((12, 72), f"{rid}  |  原图局部框 {box}；局部外保留原样", font=small, fill="#333333")
            for i, (title, im) in enumerate(panels):
                x, y = (i % 4) * 400 + 8, 110 + (i // 4) * 420
                draw.text((x, y), title, font=font, fill="#173d30")
                canvas.paste(im.convert("RGB"), (x, y + 30))
            filename = f"comparison_{left}_vs_{right}_{rank}.png"
            canvas.save(OUT / filename)
            examples.append(dict(contrast=f"{left}_minus_{right}", rank=rank, source_id=sid,
                                 source_mean_difference=differences[sid], record_id=rid, seed=42,
                                 damage_level="medium", image=filename))

    neural = [record for record in records if record["arm"] in ARMS]
    stages = {path.stem: read(path) for path in OUT.glob("done_*.json")}
    resources = dict(formal_diffusion_seconds=sum(record["stats"]["seconds"] for record in neural),
                     formal_diffusion_median_seconds=statistics.median(record["stats"]["seconds"] for record in neural),
                     peak_gpu_allocated_GiB=max(record["stats"]["peak_gpu_GiB"] for record in neural),
                     min_available_ram_GiB=min(record["stats"]["available_ram_GiB"] for record in neural),
                     stages=stages)
    audit = dict(passed=True, pairs=198, sources=66, checked_output_images=checked_images,
                 original_support_outside_pixels_checked=outside_pixels, outside_support_unchanged=True,
                 primary_metrics_independently_recomputed=True, frozen_files_unchanged=True,
                 gallery_images=gallery.images, checked_gallery_links=gallery.links,
                 controls_passed=True, examples=examples, resources=resources,
                 visual_review="Prepared for inspection; programmatic checks do not assess visual quality")
    (OUT / "display_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    preflight() if args.preflight else main()
