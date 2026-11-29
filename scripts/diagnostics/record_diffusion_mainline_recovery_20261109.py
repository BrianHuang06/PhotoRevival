"""Record the completed code recovery separately from missing full SDXL weights."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/diffusion_mainline_recovery_20261109"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    old_trainer = ROOT / "src/photo_revival/training/lora_trainer.py"
    assert sha(old_trainer) == "610647ab4e53b73d4fedd344f879aa445a6ae3014cae92d1c8410a8556790997"
    manifest = ROOT / "data/work/markedimages_v1/releases/texture_v3_512/manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    sources = {split: len({r['source_id'] for r in rows if r['split'] == split})
               for split in {r['split'] for r in rows}}
    missing = [str(manifest.parent / row[key]) for row in rows
               for key in ("clean_path", "degraded_path", "mask_path")
               if not (manifest.parent / row[key]).is_file()]
    old_adapter = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
    inventory = {"manifest": str(manifest), "manifest_sha256": sha(manifest),
                 "pairs_by_split": dict(Counter(r['split'] for r in rows)),
                 "sources_by_split": sources,
                 "review_status_counts": dict(Counter(r['review_status'] for r in rows)),
                 "missing_pair_files": missing,
                 "old_reference_adapter_config_present": (old_adapter / "adapter_config.json").is_file(),
                 "old_reference_adapter_weights_present": (old_adapter / "adapter_model.safetensors").is_file(),
                 "pixel_and_hash_validation_performed": False}
    write(OUT / "inventory.json", inventory)
    preflight = read(OUT / "preflight.json")
    assert not preflight["ready_for_data_validation_and_loading"]
    status = {
        "date": "2026-11-09", "user_instruction": "重新回归主线：diffusion＋LoRA",
        "research_method": "fixed detector -> SDXL Inpainting + LoRA",
        "training_entry": "scripts/training/train_diffusion_lora.py",
        "default_precision": "bf16", "A_role": "historical comparator only",
        "web_deployment": "hard010 -> Telea -> A; optional mild enhancement (unchanged)",
        "status": "code_recovered_full_model_blocked_by_missing_weights",
        "full_model_training_started": False, "full_model_inference_verified": False,
        "full_model_vram_measured": False,
        "blockers": preflight["blockers"],
        "old_lora_resumption": "Reference adapter weights missing; config alone cannot resume training",
        "download_destination": "D:/PhotoRevivalData/models",
        "report": "docs/diffusion_mainline_recovery_20261109.md",
        "preflight": str((OUT / "preflight.json").relative_to(ROOT)),
        "next_step": "Restore the same SDXL inpainting weights on D, verify complete-model BF16 execution and training VRAM, then decide rank; no A widening",
        "verification": {"tests_passed": 3, "test_file": "tests/test_diffusion_mainline.py",
                         "scope": "Random miniature UNet/VAE actual two-step BF16 LoRA update; not pretrained SDXL or quality/VRAM evidence",
                         "legacy_trainer_unchanged_sha256": sha(old_trainer)},
    }
    write(ROOT / "docs/research_mainline.json", status)
    focus_path = ROOT / "docs/restoration_current_focus.json"
    focus = read(focus_path)
    old_keys = ("user_direction", "next_comparison", "latest_research_decision", "latest_experiment_document")
    focus.setdefault("historical_A_focus_before_mainline_correction_20261109", {k: focus.get(k) for k in old_keys})
    focus["user_direction"] = "固定检测器，回归SDXL Inpainting diffusion＋LoRA；正常结构保护稍优先，守住划痕去除。A仅作历史对照。"
    focus["research_mainline"] = "docs/research_mainline.json"
    focus["next_comparison"] = status["next_step"]
    focus["latest_research_decision"] = {"date": "2026-11-09", "status": status["status"],
                                         "report": status["report"], "default_changed": False}
    focus["latest_experiment_document"] = status["report"]
    focus["current_gallery_role"] = "Historical A-only comparison, not diffusion/LoRA results"
    focus["active_retention_decision_role"] = "Historical deployment/cleanup; does not set current research method"
    focus["acceptance_preference"]["current_research_choice"] = "Return to diffusion+LoRA; prior1:1 choice applies only to historical A comparator"
    focus["training_precision_policy"].update(
        current_mainline_entry=status["training_entry"],
        mainline_status=status["status"],
        prior_full_training_scope="A only; not diffusion+LoRA",
        mainline_full_training_completed=False)
    write(focus_path, focus)
    tracked = ["AGENTS.md", "README.md", "docs/training.md", "docs/research_mainline.json",
               "docs/diffusion_mainline_recovery_20261109.md", "docs/restoration_current_focus.json",
               "src/photo_revival/training/diffusion_mainline.py",
               "src/photo_revival/training/diffusion_lora_trainer.py",
               "scripts/training/train_diffusion_lora.py", "tests/test_diffusion_mainline.py",
               "configs/diffusion_mainline_recovery_20261109.json"]
    write(OUT / "verification.json", {**status["verification"],
          "complete_model_training": False, "production_changed": False,
          "files_sha256": {p: sha(ROOT / p) for p in tracked}})
    print(json.dumps({"status": status["status"], "sources": sources, "pairs": len(rows),
                      "missing_pair_files": len(missing), "old_adapter_weights": inventory["old_reference_adapter_weights_present"]}))


if __name__ == "__main__":
    main()
