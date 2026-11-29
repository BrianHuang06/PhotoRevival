"""Trace historical512references to their actual crop-and-resize geometry."""
from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageOps
from scripts.training import ablate_segformer_data as exp


def audit():
    p = exp.check()
    refs = {r["source_id"]: r for r in p["train"]}
    for split in p["evaluation"].values():
        for row in split:
            refs.setdefault(row["source_id"], row)
    records = []
    for sid, row in refs.items():
        target = Path(row["clean_path"])
        meta = target.parent.parent / "metadata" / f"{target.stem}_light.json"
        m = exp.read(meta)
        assert m["source_id"] == sid and m["dataset_id"] == target.stem
        g = m["geometry"]
        box = g["crop_box"]
        crop = [box[2] - box[0], box[3] - box[1]]
        assert g["output_size"] == [512, 512]
        records.append({"source_id": sid, "reference_path": str(target), "metadata_path": str(meta), "metadata_sha256": exp.sha(meta),
                        "original_size": g["oriented_original_size"], "original_crop_box": box, "crop_size_before_resize": crop,
                        "reference_size": g["output_size"], "upstream_resized": crop != g["output_size"],
                        "pixel_scale_xy": [g["output_size"][0] / crop[0], g["output_size"][1] / crop[1]],
                        "original_source_path": str(ROOT / "MarkedImages" / m["source_export_path"])})
    samples = []
    for row in records[:8]:
        with Image.open(row["original_source_path"]) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB").crop(tuple(row["original_crop_box"]))
            im = im.resize(tuple(row["reference_size"]), Image.Resampling.LANCZOS)
        equal = bool(np.array_equal(np.asarray(im), exp.rgb(row["reference_path"])))
        samples.append({"source_id": row["source_id"], "pixel_reconstruction_matches": equal})
        assert equal
    scales = [r["pixel_scale_xy"][0] for r in records]
    result = {"status": "passed", "total_references": len(records), "training_references": len(p["train"]),
              "upstream_resized_references": sum(r["upstream_resized"] for r in records),
              "upstream_resized_training_references": sum(r["upstream_resized"] for r in records[:len(p["train"])]),
              "scale_x_min": min(scales), "scale_x_max": max(scales), "sample_pixel_reconstructions": samples,
              "correction": "Existing512reference files were created by an earlier crop-and-resize release. This ablation adds no further resize, but it is not training on original-source native pixels. Real inference still uses native512tiles without source resizing. Frozen comparison inputs and training are unchanged.",
              "records": records}
    path = exp.OUT / "resolution_provenance.json"
    if path.exists():
        assert result == exp.read(path), "Keep the first provenance result; investigate changed source metadata"
    else:
        exp.write(path, result)
    addendum = exp.read(exp.OUT / "protocol_addendum.json")
    assert addendum["resolution_provenance_sha256"] == exp.sha(path)
    assert addendum["original_frozen_protocol_sha256"] == exp.sha(exp.OUT / "protocol.json")
    print("Resolution provenance passed:", result["upstream_resized_references"], "/", len(records), "upstream resized;8pixel reconstructions exact.", flush=True)


if __name__ == "__main__":
    audit()
