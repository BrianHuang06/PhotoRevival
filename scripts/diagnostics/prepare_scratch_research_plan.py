"""Read-only experiment audit and tensor-only feasibility checks; never trains.

The proposed auxiliary loss is a project adaptation of distance supervision,
not a reproduction of the Boundary Loss paper or its implementation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/research/scratch_detector_methods_20261025"
EXP = ROOT / "artifacts/evaluations/segformer_synthetic_faint_sampling_20261025"
DIAG = ROOT / "artifacts/evaluations/segformer_synthetic_diagnosis_20261025"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def local_distance_fields(target, valid, radius=3.0):
    """Signed half-pixel convention, clipped and separately normalized classes.

    Validity gates every supervised logit. Distances come only from the known
    visible synthetic injection. This does not certify reference pixels clean.
    """
    y, v = np.asarray(target, bool), np.asarray(valid, bool)
    if not (y & v).any():
        return np.zeros(y.shape, np.float32), np.zeros_like(y), np.zeros_like(y)
    inside, outside = distance_transform_edt(y), distance_transform_edt(~y)
    phi = np.where(y, -(inside - 0.5), outside - 0.5)
    positive = y & v
    negative_band = ~y & v & (outside <= radius)
    return np.clip(phi / radius, -1, 1).astype(np.float32), positive, negative_band


def boundary_auxiliary(logits, target, valid, control=False):
    if control:
        return logits.sum() * 0
    phi, positive, negative = local_distance_fields(target, valid)
    if not positive.any():
        return logits.sum() * 0
    p = logits.float().sigmoid()
    field = torch.as_tensor(phi, device=p.device)
    parts = []
    for group in (positive, negative):
        if group.any():
            mask = torch.as_tensor(group, device=p.device)
            parts.append((p[mask] * field[mask]).mean())
    return sum(parts) / len(parts)


def numeric_checks():
    torch.set_num_threads(2)
    cases = []
    for kind in ("one_pixel", "three_pixel", "broken", "diagonal", "ignore", "empty", "all_ignored", "control"):
        y = np.zeros((48, 48), bool)
        v = np.ones_like(y)
        if kind != "empty":
            y[24, 8:40] = True
        if kind == "three_pixel":
            y[23:26, 8:40] = True
        if kind == "broken":
            y[24, 20:28] = False
        if kind == "diagonal":
            y[:] = False
            y[np.arange(8, 40), np.arange(8, 40)] = True
        if kind == "ignore":
            v[:, 20:28] = False
        if kind == "all_ignored":
            v[:] = False
        z = torch.zeros(y.shape, dtype=torch.float32, requires_grad=True)
        loss = boundary_auxiliary(z, y, v, control=kind == "control")
        loss.backward()
        grad = z.grad.numpy()
        _, positive, negative = local_distance_fields(y, v)
        if kind in ("empty", "all_ignored", "control"):
            assert np.count_nonzero(grad) == 0
        else:
            assert np.all(grad[positive] < 0)
            assert np.all(grad[negative] > 0)
            assert np.count_nonzero(grad[~(positive | negative)]) == 0
        assert np.isfinite(float(loss)) and np.isfinite(grad).all()
        assert np.count_nonzero(grad[~v]) == 0
        cases.append({"case": kind, "status": "passed", "loss_at_zero_logits": float(loss.detach()),
                      "positive_pixels": int((y & v).sum()), "nonzero_gradient_pixels": int(np.count_nonzero(grad))})
    y = np.zeros((48, 48), bool)
    y[24, 8:40] = True
    original_foreground_field = distance_transform_edt(~y) * (~y) - (distance_transform_edt(y) - 1) * y
    assert np.all(original_foreground_field[y] == 0)
    return {"status": "passed", "cases": cases, "original_foreground_only_single_pixel_distance": 0.0,
            "interpretation": "Foreground-only original distance convention has zero direct foreground contribution on a one-pixel line. A two-class loss or the accompanying regional loss can still supervise it. This is not a claim that the original method cannot learn thin structures.",
            "implementation": "Project-specific clipped distance auxiliary, half-pixel signed distance, all valid foreground plus <=3px valid exterior band; class means averaged; base BCE(pos3)+0.5Dice unchanged; auxiliary coefficient planned0.1.",
            "scope": "CPU tensor gradients and edge cases only; no model loaded, no optimizer or parameter updates, no effectiveness or speed measurement"}


def main():
    protocol = read(EXP / "protocol.json")
    native = read(ROOT / "artifacts/evaluations/segformer_original_pixel_crops_20261024/protocol.json")
    cohorts = [native["train"], native["evaluation"]["development"], native["evaluation"]["confirmation"]]
    counts = []
    for field in ("source_id", "content_group", "clean_sha256"):
        values = [{r[field] for r in rows} for rows in cohorts]
        assert all(not values[i] & values[j] for i in range(3) for j in range(i))
        if field == "source_id":
            counts = [len(v) for v in values]
    assert counts == [571, 12, 54]
    checkpoint = Path(protocol["initialization"]["path"])
    assert sha(checkpoint) == protocol["initialization"]["sha256"]
    observation = read(EXP / "observations.json")
    diagnosis = read(DIAG / "existing.json")["summary"]["0.39"]
    results = []
    names = {"frozen": "原始像素基线", "continued": "同预算常规续训", "faint_sampling": "增加细弱采样"}
    for key, value in observation["main_results"].items():
        results.append({"id": key, "name": names[key], **value})
    evidence = {"date": "2026-10-25", "training_started": False, "new_real_annotations": False,
                "parameters": 3449569, "source_counts": dict(zip(("train", "development", "historical_confirmation"), counts)),
                "model_checkpoint": str(checkpoint.relative_to(ROOT)), "model_sha256": sha(checkpoint),
                "recent_results": results,
                "diagnosis": {"faint_miss_share": sum(diagnosis["groups"][g]["miss_share"] for g in ("faint_bright", "faint_dark")),
                              "near_support_false_positive_share": diagnosis["false_positive_location"]["within3px_share"],
                              "near_support_definition": "7x7 square dilation of truth|ignore, Chebyshev radius3, not a Euclidean radius3 circle",
                              "added_rgb_difference_recall": {k: v["recall"] for k, v in diagnosis["contrast"].items()},
                              "scope": "12 development sources, threshold0.39; exact visible injected difference, not perceptual contrast or fully annotated real defects"},
                "numeric_preflight": numeric_checks(),
                "historical_jobs": protocol["planned_jobs"]["continued"],
                "evidence_files": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in (EXP / "protocol.json", EXP / "observations.json", DIAG / "existing.json", Path(__file__))]}
    write(OUT / "local_evidence.json", evidence)
    print(json.dumps({"source_counts": evidence["source_counts"], "numeric_checks": len(evidence["numeric_preflight"]["cases"]),
                      "status": "passed", "training_started": False, "output": str(OUT / "local_evidence.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
