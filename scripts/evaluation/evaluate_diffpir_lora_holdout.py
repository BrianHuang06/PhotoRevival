"""Source-level DiffPIR LoRA comparison on the frozen dev and blind test split.

Dev only uses seed 42 initially. Test must not run until the dev gate and arm
selection are recorded. All generation uses the original DiffPIR loop and
original binary-mask writeback, changing only the 331,776 LoRA parameters.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/evaluation")]
OUT = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
OLD = ROOT / "artifacts/evaluations/diffusion_route_screen_20261007"
MANIFEST = OUT / "manifest.csv"
SEED = 42


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def put(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def old_module():
    source = ROOT / "scripts/evaluation/compare_local1024_mask_lora_balanced.py"
    spec = importlib.util.spec_from_file_location("local1024_for_lora", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare() -> None:
    import numpy as np
    old = old_module()
    from PIL import Image
    existing = json.loads((OLD / "protocol.json").read_text(encoding="utf-8"))
    dev = existing["validation"]
    assert len(dev) == 198 and len({r["source_id"] for r in dev}) == 66
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        test_rows = [r for r in csv.DictReader(stream) if r["split"] == "test"]
    assert len(test_rows) == 79
    groups = defaultdict(list)
    for row in test_rows:
        groups[row["content_group"]].append(row)
    test = []
    for members in groups.values():
        masks = []
        for row in members:
            with Image.open(row["mask_path"]) as image:
                masks.append(np.asarray(image.convert("L")) > 0)
        box = old.choose_crop(masks, 384)
        for row, mask in zip(members, masks):
            if not mask[box[1]:box[3], box[0]:box[2]].any():
                raise ValueError(f"Test crop misses known damage: {row['sample_id']}")
            test.append({"record_id": "marked_texture_v3__" + row["sample_id"],
                         "source_id": row["source_id"], "content_group": row["content_group"],
                         "level": row["sample_id"].rsplit("_", 1)[-1],
                         "degraded_path": row["degraded_path"], "clean_path": row["clean_path"],
                         "mask_path": row["mask_path"], "crop_box": box})
    assert len(test) == 79 and len({r["source_id"] for r in test}) == 66
    p = {"name": "diffpir_lora_feasibility_20261007", "status": "frozen",
         "created_at": datetime.now().astimezone().isoformat(),
         "manifest_sha256": sha(MANIFEST), "old_protocol_sha256": sha(OLD / "protocol.json"),
         "backend_sha256": sha(ROOT / "scripts/evaluation/diffpir_screen_backend.py"),
         "adapter_code_sha256": sha(ROOT / "src/photo_revival/diffpir_lora.py"),
         "evaluation_script_sha256": sha(Path(__file__)),
         "dev": dev, "test": sorted(test, key=lambda r: r["record_id"]),
         "dev_seed": SEED,
         "gate": {"selection": "lowest source-equal masked MSE among LoRA arms that beat frozen DiffPIR on dev and do not worsen damaged-edge MAE; otherwise stop",
                  "no_hyperparameter_search": True,
                  "test_locked_until_dev_decision": True},
         "limitations": ["Known synthetic binary masks", "256 training to 384 inference",
                         "test sources have unequal 1-3 damage levels",
                         "assistant-reviewed clean targets, not human gold"]}
    path = OUT / "evaluation_protocol.json"
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        for key in ("manifest_sha256", "old_protocol_sha256", "backend_sha256",
                    "adapter_code_sha256", "evaluation_script_sha256", "dev", "test", "gate"):
            if current[key] != p[key]:
                raise ValueError(f"Existing evaluation protocol differs at {key}")
    else:
        put(path, p)
    print(json.dumps({"dev_pairs": len(dev), "dev_sources": 66,
                      "test_pairs": len(test), "test_sources": 66,
                      "protocol_sha256": sha(path)}))


def verify_protocol() -> dict:
    p = json.loads((OUT / "evaluation_protocol.json").read_text(encoding="utf-8"))
    for key, path in (("manifest_sha256", MANIFEST),
                      ("old_protocol_sha256", OLD / "protocol.json"),
                      ("backend_sha256", ROOT / "scripts/evaluation/diffpir_screen_backend.py"),
                      ("adapter_code_sha256", ROOT / "src/photo_revival/diffpir_lora.py"),
                      ("evaluation_script_sha256", Path(__file__))):
        if p[key] != sha(path):
            raise ValueError(f"Frozen evaluation dependency changed: {path}")
    return p


def run(stage: str, arm: str, seed: int) -> None:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from diffpir_screen_backend import DiffPIR
    from photo_revival.diffpir_lora import inject_attention_lora, load_adapter_state_dict
    old = old_module()
    p = verify_protocol()
    if stage == "dev" and (seed != SEED or arm not in ("plain", "masked")):
        raise ValueError("Only the frozen seed-42 LoRA dev comparison is allowed")
    if stage == "test":
        decision = json.loads((OUT / "dev_decision.json").read_text(encoding="utf-8"))
        if decision.get("selected_arm") is None or (arm in ("plain", "masked") and decision["selected_arm"] != arm) or seed not in (42, 817):
            raise ValueError("Test is locked to the selected dev arm and two seeds")
    rows = p[stage]
    if arm != "telea":
        torch.cuda.set_per_process_memory_fraction(.9, 0)
        model = DiffPIR()
        if arm != "diffpir":
            saved_path = OUT / arm / "adapter_final.pt"
            saved = torch.load(saved_path, map_location="cpu", weights_only=True)
            if saved["contract"]["manifest_sha256"] != p["manifest_sha256"]:
                raise ValueError("Adapter trained on a different manifest")
            assert saved["contract"]["rank"] == 4
            inject_attention_lora(model.model, 4, 4.0)
            load_adapter_state_dict(model.model, saved["adapter"])
        adapter_sha = sha(OUT / arm / "adapter_final.pt") if arm in ("plain", "masked") else None
    else:
        model = None; adapter_sha = None
    total = 0
    def guard():
        import psutil
        if psutil.virtual_memory().available < 6 * 2**30 or shutil.disk_usage(OUT).free < 5 * 2**30:
            raise RuntimeError("System RAM or disk fell below evaluation guard")
        return {"ram_available_GiB": psutil.virtual_memory().available / 2**30,
                "driver_gpu_MiB": 0}
    try:
        for row in rows:
            guard()
            label = "cpu" if arm == "telea" else str(seed)
            record = OUT / "predictions" / stage / arm / row["record_id"] / f"{label}.json"
            if record.exists():
                saved = json.loads(record.read_text(encoding="utf-8"))
                if saved["protocol_sha256"] != sha(OUT / "evaluation_protocol.json") or saved["adapter_sha256"] != adapter_sha:
                    raise ValueError(f"Existing prediction contract differs: {record}")
                if sha(ROOT / saved["image_path"]) != saved["image_sha256"]:
                    raise ValueError(f"Existing prediction hash differs: {record}")
                total += 1
                continue
            damaged = old.image(ROOT / row["degraded_path"])
            crop = damaged.crop(row["crop_box"])
            support = old.image(ROOT / row["mask_path"], "L").crop(row["crop_box"])
            if arm == "telea":
                raw = Image.fromarray(cv2.inpaint(np.asarray(crop), np.asarray(support), 3, cv2.INPAINT_TELEA))
                stats = {"seconds": 0, "steps": 0, "peak_gpu_GiB": 0}
            else:
                raw, stats = model.infer(crop, support, seed, guard)
            final = damaged.copy()
            patch = np.asarray(crop).copy()
            inside = np.asarray(support) > 0
            patch[inside] = np.asarray(raw)[inside]
            final.paste(Image.fromarray(patch), row["crop_box"][:2])
            result_path = record.with_suffix(".png")
            result_path.parent.mkdir(parents=True, exist_ok=True)
            final.save(result_path)
            result = {"record_id": row["record_id"], "source_id": row["source_id"],
                      "level": row["level"], "stage": stage, "arm": arm, "seed": seed,
                      "scores": old.scores(row, final), "stats": stats,
                      "image_path": str(result_path.relative_to(ROOT)),
                      "image_sha256": sha(result_path), "adapter_sha256": adapter_sha,
                      "protocol_sha256": sha(OUT / "evaluation_protocol.json"),
                      "completed_at": datetime.now().astimezone().isoformat()}
            put(record, result)
            total += 1
            if total % 10 == 0 or total == len(rows):
                progress = {"stage": stage, "arm": arm, "seed": seed, "completed": total,
                            "planned": len(rows), "updated_at": datetime.now().astimezone().isoformat()}
                put(OUT / "evaluation_progress.json", progress)
                print(json.dumps(progress), flush=True)
    finally:
        if model is not None:
            model.close()


def dev_report() -> None:
    import numpy as np
    p = verify_protocol()
    original = json.loads((OLD / "records.json").read_text(encoding="utf-8"))
    old_by_id = {(r["record_id"], r["arm"], r["seed"]): r for r in original}
    source = defaultdict(lambda: defaultdict(list))
    for row in p["dev"]:
        rid = row["record_id"]
        sid = row["source_id"]
        for arm in ("diffpir", "telea", "plain", "masked"):
            if arm in ("diffpir", "telea"):
                rec = old_by_id[rid, arm, 42 if arm == "diffpir" else None]
            else:
                path = OUT / "predictions/dev" / arm / rid / "42.json"
                rec = json.loads(path.read_text(encoding="utf-8"))
                if sha(ROOT / rec["image_path"]) != rec["image_sha256"]:
                    raise ValueError(f"Output hash differs: {path}")
            source[sid][arm].append(rec["scores"])
    assert len(source) == 66
    per_source = []
    for sid, arms in sorted(source.items()):
        assert set(arms) == {"diffpir", "telea", "plain", "masked"}
        per_source.append({"source_id": sid, "level_count": len(arms["plain"]),
                           **{arm: {m: float(np.mean([r[m] for r in records if r[m] is not None]))
                                    for m in ("masked_mse", "masked_mae", "roi_ssim", "damaged_edge_mae")}
                              for arm, records in arms.items()}})
    means = {arm: {metric: float(np.mean([r[arm][metric] for r in per_source]))
                   for metric in ("masked_mse", "masked_mae", "roi_ssim", "damaged_edge_mae")}
             for arm in ("diffpir", "telea", "plain", "masked")}
    eligible = [arm for arm in ("plain", "masked")
                if means[arm]["masked_mse"] < means["diffpir"]["masked_mse"]
                and means[arm]["damaged_edge_mae"] <= means["diffpir"]["damaged_edge_mae"]]
    selected = min(eligible, key=lambda arm: means[arm]["masked_mse"]) if eligible else None
    report = {"status": "complete", "pairs": 198, "sources": 66, "seed": 42,
              "source_equal_means": means,
              "source_wins_vs_frozen": {arm: sum(r[arm]["masked_mse"] < r["diffpir"]["masked_mse"]
                                            for r in per_source) for arm in ("plain", "masked")},
              "selected_arm": selected,
              "interpretation": "Development selection only; existing v3 textures and source outcomes were previously inspected."}
    put(OUT / "dev_source_metrics.json", per_source)
    put(OUT / "dev_decision.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    task = sub.add_parser("run")
    task.add_argument("--stage", choices=("dev", "test"), required=True)
    task.add_argument("--arm", choices=("plain", "masked", "diffpir", "telea"), required=True)
    task.add_argument("--seed", type=int, default=42)
    sub.add_parser("dev-report")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "run":
        run(args.stage, args.arm, args.seed)
    else:
        dev_report()
