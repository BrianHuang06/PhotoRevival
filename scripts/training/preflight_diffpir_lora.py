"""Check DiffPIR LoRA identity, gradients and 256px memory; no training saved."""
from __future__ import annotations

import csv
import gc
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/evaluation"),
                str(ROOT / "third_party/diffpir_official")]
OUT = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
MANIFEST = OUT / "manifest.csv"


def main() -> None:
    import numpy as np
    import torch
    from PIL import Image
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults, args_to_dict
    from diffpir_screen_backend import official_functions, WEIGHT
    from photo_revival.diffpir_lora import inject_attention_lora, enable_resblock_checkpointing

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"purpose": "one-batch trainability and memory check, not quality evaluation",
              "weight": str(WEIGHT), "manifest": str(MANIFEST),
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "status": "started"}
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(0.90, 0)
        args = official_functions(torch).create_argparser(dict(
            model_path=str(WEIGHT), num_channels=256, num_res_blocks=2,
            attention_resolutions="8,16,32")).parse_args([])
        model, diffusion = create_model_and_diffusion(
            **args_to_dict(args, model_and_diffusion_defaults().keys()))
        state = torch.load(WEIGHT, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.requires_grad_(False).eval().cuda()
        assert next(model.parameters()).dtype == torch.float32
        report["diffusion"] = {"timesteps": diffusion.num_timesteps,
                               "mean_type": diffusion.model_mean_type.name,
                               "variance_type": diffusion.model_var_type.name}

        # Equality is checked on the same loaded model before/after injection.
        torch.manual_seed(917)
        small = torch.randn(1, 3, 64, 64, device="cuda")
        step = torch.tensor([200], device="cuda")
        with torch.inference_mode():
            before = model(small, step).clone()
        report["adapter"] = inject_attention_lora(model, rank=4, alpha=4.0)
        with torch.inference_mode():
            after = model(small, step)
        report["zero_lora_max_abs_difference"] = float((before - after).abs().max().item())
        if report["zero_lora_max_abs_difference"] != 0:
            raise AssertionError("Zero-init LoRA changed the frozen model output")
        del before, after, small
        gc.collect(); torch.cuda.empty_cache()

        # The vendor's 2020 checkpoint helper sends *all* module parameters to
        # autograd.grad, which rejects the frozen base weights under LoRA.
        # Replace that helper only in this training process. The non-reentrant
        # PyTorch version tracks the captured trainable adapters correctly.
        import guided_diffusion.unet as guided_unet
        from torch.utils.checkpoint import checkpoint as torch_checkpoint
        def train_checkpoint(func, inputs, params, flag):
            return torch_checkpoint(func, *inputs, use_reentrant=False) if flag else func(*inputs)
        guided_unet.checkpoint = train_checkpoint
        report["training_checkpoint"] = "torch non-reentrant; vendor inference source unchanged"
        report["checkpointed_resblocks"] = enable_resblock_checkpointing(model)
        with MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
            sample = next(row for row in csv.DictReader(stream) if row["split"] == "train")
        with Image.open(sample["clean_path"]) as image:
            clean = image.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        with Image.open(sample["mask_path"]) as image:
            mask = image.convert("L").resize((256, 256), Image.Resampling.NEAREST)
        x0 = torch.from_numpy(np.asarray(clean).copy()).permute(2, 0, 1).unsqueeze(0).cuda().float() / 127.5 - 1
        m = torch.from_numpy((np.asarray(mask) > 0).copy()).unsqueeze(0).unsqueeze(0).cuda().float()
        noise = torch.randn_like(x0)
        t = torch.tensor([200], device="cuda", dtype=torch.long)
        xt = diffusion.q_sample(x0, t, noise=noise)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        # The pinned guided-diffusion checkpoint function recomputes the
        # backward pass without preserving autocast state. Keep FP32 here;
        # mixed precision needs an explicit, separately verified repair.
        predicted = model(xt, t)[:, :3]
        error = (predicted - noise).square()
        loss = 0.5 * error.mean() + 0.5 * (error * m).sum() / (m.sum() * 3).clamp_min(1)
        if not torch.isfinite(loss):
            raise AssertionError("Nonfinite denoising loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        if not gradients or not all(g is not None and torch.isfinite(g).all() for g in gradients):
            raise AssertionError("Missing or nonfinite LoRA gradient")
        grad_abs_sum = sum(float(g.abs().sum().item()) for g in gradients)
        if grad_abs_sum <= 0:
            raise AssertionError("All LoRA gradients are zero")
        opt.step(); opt.zero_grad(set_to_none=True)
        report.update(status="passed", sample_id=sample["sample_id"], loss=float(loss.item()),
                      gradient_abs_sum=grad_abs_sum,
                      step_seconds=time.monotonic() - started,
                      peak_gpu_GiB=torch.cuda.max_memory_allocated() / 2**30,
                      train_side=256, batch_size=1, dtype="float32",
                      note="Uses clean-image denoising with mask-weighted loss only; does not yet test paired conditional repair.")
    except Exception as exc:
        report.update(status="failed", error=repr(exc), traceback=traceback.format_exc(),
                      peak_gpu_GiB=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None)
        raise
    finally:
        (OUT / "preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({key: report.get(key) for key in ("status", "error", "adapter", "zero_lora_max_abs_difference", "peak_gpu_GiB", "step_seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
