"""Exploratory texture-overlap audit of the completed aligned-LoRA dev pilot.

No inference and no test image access. This is a post hoc diagnostic, not a
replacement for the frozen source-equal primary development gate.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
OLD = ROOT / "artifacts/evaluations/diffusion_route_screen_20261007"
PILOT = ROOT / "artifacts/evaluations/diffpir_lora_aligned_pilot_20261007"
HEXDIGEST = re.compile(r"[0-9a-f]{64}")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def summarize(rows: list[dict]) -> dict:
    source = defaultdict(list)
    for row in rows:
        source[row["source_id"]].append(row)
    return {
        "pairs": len(rows), "sources": len(source),
        "source_equal_delta_masked_mse": mean(mean(r["delta_mse"] for r in values)
                                               for values in source.values()),
        "source_equal_delta_edge_mae": mean(mean(r["delta_edge"] for r in values)
                                             for values in source.values()),
        "source_wins_masked_mse": sum(mean(r["delta_mse"] for r in values) < 0
                                      for values in source.values()),
        "pair_wins_masked_mse": sum(row["delta_mse"] < 0 for row in rows),
        "mean_mask_fraction": mean(row["mask_fraction"] for row in rows),
    }


def main() -> None:
    import numpy as np
    from PIL import Image

    protocol = json.loads((PILOT / "protocol.json").read_text(encoding="utf-8"))
    prior = json.loads((PREVIOUS / "evaluation_protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((PILOT / "dev_summary.json").read_text(encoding="utf-8"))
    if not summary["gate_passed"] or summary["hashed_and_rescored_outputs"] != 198:
        raise ValueError("Primary pilot audit is not complete")
    with (PREVIOUS / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        manifest = {row["sample_id"]: row for row in csv.DictReader(stream)}
    selected_metadata = [json.loads(Path(manifest[sid]["metadata_path"]).read_text(encoding="utf-8"))
                         for sid in protocol["sample_ids"]]
    train_content = {row["source_file_sha256"] for row in selected_metadata}
    train_texture = {row["degradation"]["texture"]["sha256"] for row in selected_metadata}
    old_records = json.loads((OLD / "records.json").read_text(encoding="utf-8"))
    frozen = {(row["record_id"], row["arm"], row["seed"]): row
              for row in old_records if row["arm"] == "diffpir" and row["seed"] == 42}
    data = []
    for row in prior["dev"]:
        rid = row["record_id"]
        if row["source_content_hash"] in train_content:
            raise ValueError("Selected training photo overlaps development")
        textures = set(HEXDIGEST.findall(row["texture_hashes"]))
        if not textures:
            raise ValueError("Missing development texture hash")
        new_path = PILOT / "predictions" / rid / "42.json"
        new = json.loads(new_path.read_text(encoding="utf-8"))
        if sha(ROOT / new["image_path"]) != new["image_sha256"]:
            raise ValueError(f"Prediction hash differs: {rid}")
        base = frozen[(rid, "diffpir", 42)]
        with Image.open(ROOT / row["mask_path"]) as image:
            mask_fraction = float((np.asarray(image.convert("L").crop(row["crop_box"])) > 0).mean())
        data.append({"record_id": rid, "source_id": row["source_id"],
                     "level": row["level"],
                     "texture_seen_in_selected_train": bool(textures & train_texture),
                     "mask_fraction": mask_fraction,
                     "delta_mse": new["scores"]["masked_mse"] - base["scores"]["masked_mse"],
                     "delta_edge": new["scores"]["damaged_edge_mae"] - base["scores"]["damaged_edge_mae"]})
    if len(data) != 198 or len({r["source_id"] for r in data}) != 66:
        raise ValueError("Development split differs")
    result = {
        "status": "exploratory_posthoc",
        "purpose": "Assess whether primary dev gains depend on reuse of the 48 pilot training textures",
        "selected_train_sources": len(train_content),
        "selected_train_textures": len(train_texture),
        "dev_photo_hash_overlap": 0,
        "strata": {label: summarize([r for r in data if r["texture_seen_in_selected_train"] == seen])
                   for label, seen in (("training_texture_seen", True), ("training_texture_unseen", False))},
        "by_level": {level: summarize([r for r in data if r["level"] == level])
                     for level in ("light", "medium", "heavy")},
        "all": summarize(data),
        "note": "Post hoc subset; source-equal within each subset, not a blind test or automatic-mask evaluation",
    }
    path = PILOT / "texture_posthoc_audit.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
