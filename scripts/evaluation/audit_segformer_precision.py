"""Measure TF32 sensitivity without changing frozen experiment results."""
from __future__ import annotations
import gc
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
import torch
from scripts.training import compare_segformer_scratch_lines as exp
from scripts.evaluation import confirm_segformer_scratch_lines as check


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = exp.check("confirmation")
    original = exp.read(exp.OUT / "confirmation.json")
    results, diagnostic = {}, {}
    for arm in exp.models.ARMS:
        model = check.load(arm, "cuda")
        threshold = original["arms"][arm]["threshold"]
        records, repairs = [], []
        max_difference, flips = 0., 0
        for index, row in enumerate(p["evaluation"]["confirmation"]):
            image = exp.rgb(row["files"]["input"]["path"])
            with torch.inference_mode():
                score = model(exp.models.tensor(image, "cuda")).sigmoid()[0, 0].cpu().numpy()
            with np.load(exp.OUT / arm / "confirmation/scores" / f'{row["id"]}.npz') as saved:
                prior = saved["score"]
            max_difference = max(max_difference, float(np.abs(score - prior).max()))
            selected = score >= threshold
            flips += int((selected != (prior >= threshold)).sum())
            if index < 4:
                path = exp.OUT / "precision_audit" / arm / f'{row["id"]}.npz'
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, score=score)
            record = {"id": row["id"], "source_id": row["source_id"], "group": row["group"], "control": row["control"]}
            clean = exp.rgb(row["clean_path"])
            restored = check.repair(image, selected.astype(np.uint8) * 255)
            repaired = {"control": row["control"], "whole": check.mse(restored, clean)}
            if row["control"]:
                record.update(pixels=int(score.size), selected={str(threshold): int(selected.sum())})
            else:
                truth = exp.gray(row["files"]["truth"]["path"]) > 0
                ignore = exp.gray(row["files"]["ignore"]["path"]) > 0
                record["curve"] = {str(threshold): exp.counts(selected, truth, ignore)}
                repaired["normal"] = check.mse(restored, clean, ~truth & ~ignore)
            records.append(record)
            repairs.append(repaired)
            if (index + 1) % 100 == 0:
                print(arm, "strict FP32 sensitivity", index + 1, "/", len(p["evaluation"]["confirmation"]), flush=True)
        metrics = exp.aggregate(records, threshold)
        repair_metrics = {"mean_repair_mse": float(np.mean([r["whole"] for r in repairs if not r["control"]])),
                          "mean_normal_mse": float(np.mean([r["normal"] for r in repairs if not r["control"]]))}
        results[arm] = {"metrics": metrics, "repair": repair_metrics}
        old = original["arms"][arm]["metrics"]
        delta = {key: metrics["rates"][key] - old["rates"][key] for key in ("precision", "recall", "f1", "normal_fpr")}
        assert max(abs(delta[k]) for k in ("precision", "recall", "f1")) <= .005, "Material numerical sensitivity"
        diagnostic[arm] = {"images": len(records), "maximum_saved_tf32_vs_strict_score_difference": max_difference,
                            "threshold_flip_pixels": flips, "rate_differences": delta,
                            "strict_metrics": metrics, "strict_repair": repair_metrics}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    strict_gate = check.gate(results)
    assert strict_gate == original["gate_clauses"], "Gate conclusions depend on TF32"
    exp.write(exp.OUT / "precision_audit/summary.json", {
        "status": "passed", "original_results_changed": False,
        "original_mode": "FP32 tensors/weights; CUDA matmul TF32 disabled, cuDNN convolution TF32 permitted",
        "diagnostic_mode": "CUDA FP32; both matmul and cuDNN TF32 disabled",
        "arms": diagnostic, "original_and_strict_gate_clauses_identical": True,
        "strict_gpu_samples_saved_for_cpu_check": 8})
    print("Verified all confirmation images in strict FP32; conclusions unchanged.", flush=True)


if __name__ == "__main__":
    main()
