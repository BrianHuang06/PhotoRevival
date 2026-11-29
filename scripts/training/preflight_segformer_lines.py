"""Check native512 shapes, actual encoder gradients, AMP, memory and speed."""
from __future__ import annotations
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from photo_revival import line_method_models as models

OUT = ROOT / "artifacts/evaluations/segformer_line_comparison_20261023"


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    reference = ROOT / "data/work/markedimages_v1/releases/texture_v3_512/target/clean_near_000001.png"
    rgb = np.asarray(Image.open(reference).convert("RGB")).copy()
    target = np.zeros((512, 512), np.float32)
    target[:, 150:152] = 1
    rgb[:, 150:152] = 240
    results = {}
    for arm in models.ARMS:
        torch.manual_seed(20261023)
        torch.cuda.manual_seed_all(20261023)
        model = models.training_mode(models.build(arm)).cuda()
        opt = models.optimizer(model, arm)
        scaler = torch.amp.GradScaler("cuda")
        x = models.tensor(rgb, "cuda")
        y = torch.from_numpy(target)[None, None].cuda()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        encoder_grad = 0.
        for step in range(8):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            assert logits.shape == (1, 1, 512, 512) and torch.isfinite(logits).all()
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
            encoder_grad = sum(float(p.grad.square().sum()) for n, p in model.named_parameters()
                               if p.grad is not None and (n.startswith("encoder.") or n.startswith("network.down_path."))) ** .5
            assert encoder_grad > 0
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        results[arm] = {"parameters": sum(p.numel() for p in model.parameters()),
                        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "native_input_output": [512, 512], "finite_nonzero_encoder_gradient": encoder_grad,
                        "seconds_per_step_including_startup": (time.perf_counter() - started) / 8,
                        "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
                        "amp_loss": float(loss.detach())}
        print(arm, results[arm], flush=True)
        del model, opt, scaler, x, y, logits, loss
        gc.collect()
        torch.cuda.empty_cache()
    output = {"status": "passed", "implementation_sha256": models.sha(models.__file__),
              "weights_provenance_sha256": models.sha(models.WEIGHTS / "provenance.json"),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "arms": results,
              "preflight_updates_discarded": True}
    path = OUT / "preparation/preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
