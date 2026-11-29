"""Audit completed DiffPIR LoRA blind-test outputs and render comparisons."""
from __future__ import annotations

import hashlib
import html
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/evaluation")]
OUT = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
METRICS = ("masked_mse", "masked_mae", "roi_ssim", "damaged_edge_mae")
SEEDS = (42, 817)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def old_module():
    path = ROOT / "scripts/evaluation/compare_local1024_mask_lora_balanced.py"
    spec = importlib.util.spec_from_file_location("local1024_for_holdout_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(stage: str, arm: str, rid: str, seed: int | None) -> dict:
    label = "cpu" if arm == "telea" else str(seed)
    path = OUT / "predictions" / stage / arm / rid / f"{label}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    old = old_module()
    p_path = OUT / "evaluation_protocol.json"
    p = json.loads(p_path.read_text(encoding="utf-8"))
    decision = json.loads((OUT / "dev_decision.json").read_text(encoding="utf-8"))
    selected = decision["selected_arm"]
    if selected not in ("plain", "masked"):
        raise ValueError("No dev-selected LoRA arm; blind test remains locked")
    rows = p["test"]
    assert len(rows) == 79 and len({r["source_id"] for r in rows}) == 66
    records = []
    per_source: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for arm in ("telea", "diffpir", selected):
            for seed in ((None,) if arm == "telea" else SEEDS):
                rec = record("test", arm, row["record_id"], seed)
                if rec["protocol_sha256"] != sha(p_path):
                    raise ValueError("Evaluation protocol hash differs")
                output = ROOT / rec["image_path"]
                if sha(output) != rec["image_sha256"]:
                    raise ValueError(f"Output hash differs: {output}")
                with Image.open(output) as image:
                    image = image.convert("RGB")
                    checked = old.scores(row, image)
                for metric in METRICS:
                    a, b = checked[metric], rec["scores"][metric]
                    if a is None or b is None:
                        if a is not None or b is not None:
                            raise ValueError(f"Score missingness differs: {output}")
                    elif not math.isclose(a, b, rel_tol=0, abs_tol=1e-9):
                        raise ValueError(f"Score differs: {output}, {metric}")
                records.append(rec)
                per_source[row["source_id"]][arm].append(rec)
    assert len(records) == 79 * 5
    source = []
    for sid, arms in sorted(per_source.items()):
        assert set(arms) == {"telea", "diffpir", selected}
        item = {"source_id": sid, "pair_count": len(arms["telea"])}
        for arm, recs in arms.items():
            item[arm] = {metric: float(np.mean([rec["scores"][metric] for rec in recs
                                             if rec["scores"][metric] is not None])) for metric in METRICS}
        source.append(item)
    assert len(source) == 66
    means = {arm: {metric: float(np.mean([entry[arm][metric] for entry in source]))
                   for metric in METRICS} for arm in ("telea", "diffpir", selected)}
    rng = np.random.default_rng(20261007)
    boot = rng.integers(0, len(source), size=(10000, len(source)))
    comparison = {}
    for ref in ("diffpir", "telea"):
        delta = np.asarray([entry[selected]["masked_mse"] - entry[ref]["masked_mse"]
                            for entry in source])
        comparison[f"{selected}_minus_{ref}"] = {
            "mean_mse_delta": float(delta.mean()),
            "reduction_percent": float(-100 * delta.mean() / means[ref]["masked_mse"]),
            "source_wins": int((delta < 0).sum()), "source_count": len(source),
            "source_bootstrap_ci95": np.quantile(delta[boot].mean(axis=1), [.025, .975]).tolist(),
        }
    per_seed = {str(seed): {arm: float(np.mean([
        np.mean([rec["scores"]["masked_mse"] for rec in per_source[sid][arm]
                 if rec["seed"] in (None, seed)]) for sid in sorted(per_source)]))
                            for arm in ("telea", "diffpir", selected)} for seed in SEEDS}
    resources = {arm: {"generation_seconds": sum(rec["stats"]["seconds"] for rec in records if rec["arm"] == arm),
                       "peak_gpu_GiB": max(rec["stats"]["peak_gpu_GiB"] for rec in records if rec["arm"] == arm)}
                 for arm in ("telea", "diffpir", selected)}
    disk_bytes = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
    summary = {"status": "complete", "test_pairs": 79, "test_sources": 66,
               "selected_arm": selected, "test_records": len(records),
               "hashed_and_rescored_outputs": len(records), "outside_mask_invariance": "verified per image by old.scores",
               "source_equal_means": means, "comparisons": comparison,
               "seed_source_equal_mse": per_seed, "resources": resources,
               "experiment_disk_bytes": disk_bytes,
               "limitations": p["limitations"]}
    (OUT / "test_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "test_source_metrics.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")

    # Visual review is stratified by *source* delta so easy examples do not
    # dominate; each source displays its median masked-MSE pair at seed 42.
    sheets = OUT / "review_sheets"
    sheets.mkdir(exist_ok=True)
    refs = (("diffpir", "D对冻结DiffPIR"), ("telea", "D对Telea"))
    draw_paths = []
    for ref, label in refs:
        ordered = sorted(source, key=lambda entry: entry[selected]["masked_mse"] - entry[ref]["masked_mse"])
        for tag, entry in (("best", ordered[0]), ("median", ordered[len(ordered)//2]),
                           ("worst", ordered[-1])):
            sid = entry["source_id"]
            members = [r for r in rows if r["source_id"] == sid]
            member = sorted(members, key=lambda row: abs(
                record("test", selected, row["record_id"], 42)["scores"]["masked_mse"] -
                record("test", ref, row["record_id"], None if ref == "telea" else 42)["scores"]["masked_mse"]
            ))[len(members)//2]
            box = member["crop_box"]
            image_paths = [Path(member["degraded_path"]), Path(member["clean_path"]),
                           ROOT / record("test", "telea", member["record_id"], None)["image_path"],
                           ROOT / record("test", "diffpir", member["record_id"], 42)["image_path"],
                           ROOT / record("test", selected, member["record_id"], 42)["image_path"]]
            captions = ["damaged", "clean", "Telea", "DiffPIR", selected]
            sheet = Image.new("RGB", (384 * 5, 430), "white")
            draw = ImageDraw.Draw(sheet)
            for col, (path, caption) in enumerate(zip(image_paths, captions)):
                with Image.open(path) as image:
                    tile = image.convert("RGB").crop(box)
                sheet.paste(tile, (col * 384, 0))
                draw.text((col * 384 + 6, 393), caption, fill="black")
            delta = entry[selected]["masked_mse"] - entry[ref]["masked_mse"]
            draw.text((6, 412), f"{sid} {member['level']} source MSE delta={delta:.3f}", fill="black")
            path = sheets / f"{selected}_vs_{ref}_{tag}.png"
            sheet.save(path)
            draw_paths.append(path)
    links = "".join(f'<li><a href="{html.escape(path.relative_to(OUT).as_posix())}">{html.escape(path.name)}</a></li>'
                    for path in draw_paths)
    (OUT / "index.html").write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>DiffPIR LoRA 独立测试</title>'
        '<style>body{font:16px sans-serif;max-width:1000px;margin:30px auto;line-height:1.6}img{max-width:100%;margin:12px 0}</style>'
        f'<h1>DiffPIR LoRA 独立测试</h1><p>79 对，66 来源；助手标注的合成划痕、已知掩码。选定组：{html.escape(selected)}</p>'
        '<p>完整数值见 <a href="test_summary.json">test_summary.json</a>，逐来源见 <a href="test_source_metrics.json">test_source_metrics.json</a>。</p>'
        f'<ul>{links}</ul>' + ''.join(f'<img src="{html.escape(path.relative_to(OUT).as_posix())}">'
                                      for path in draw_paths) + '</html>', encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
