"""Full-image SDXL + existing LoRA reference for the fixed OSEDiff screen.

This reruns all ten protocol images. It does not reuse historical 384px ROI
predictions or train an adapter. SDXL receives the known synthetic mask, uses a
1024px working long side, and writes back only the original support. Therefore
this is an end-to-end application comparison, not an equal-input/compute model
comparison with blind, same-output-size OSEDiff.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import traceback

import numpy as np
import psutil

import compare_local1024_mask_lora_balanced as legacy
import test_osediff_pretrained as screen
from photo_revival import restoration_inputs as inputs


ROOT = screen.ROOT
OUT = screen.OUT
METHOD = "sdxl_lora_full"
LONG_SIDE = 1024
SEED = 42
STRENGTH = 0.4
STEPS = 30
GUIDANCE = 7.5
ACTUAL_STEPS = 12


def signature(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def checked_protocol():
    p = screen.protocol()
    for row in p["samples"]:
        for key in ("degraded_path", "clean_path", "mask_path"):
            expected = row[key.replace("_path", "_sha256")]
            if screen.sha(ROOT / row[key]) != expected:
                raise RuntimeError(f"Frozen input changed: {row['id']} {key}")
    return p


def geometry(row):
    """Full photograph, aspect-preserving fit, edge pad to multiples of 64."""
    original = screen.picture(ROOT / row["degraded_path"])
    support = screen.picture(ROOT / row["mask_path"], "L")
    assert original.size == support.size == tuple(row["original_size"])
    values = np.asarray(support)
    assert np.isin(values, (0, 255)).all() and values.any()
    work, fitted = inputs.prepare_working_image(original, LONG_SIDE)
    working_support = inputs.mask_to_working(support, fitted, work.size)
    generation = legacy.expand_mask(working_support)
    inputs.validate_generation_writeback(generation, working_support, work.size)
    assert max(fitted) == LONG_SIDE and work.width % 64 == work.height % 64 == 0
    assert np.asarray(working_support).any()
    info = {
        "original_size": list(original.size), "fitted_size": list(fitted),
        "working_size": list(work.size), "working_long_side": LONG_SIDE,
        "crop": None, "geometry": "full_image_long_side_fit_edge_pad_64",
        "image_resample": "Lanczos", "mask_resample": "nearest",
        "generation_mask": "union_of_complete_8x8_working_cells_touching_support",
        "writeback": "original_support_in_working_space_then_original_support_at_native_size",
        "original_support_fraction": float((values > 0).mean()),
        "working_support_fraction": float((np.asarray(working_support) > 0).mean()),
        "generation_fraction": float((np.asarray(generation) > 0).mean()),
        "working_image_pixel_sha256": hashlib.sha256(work.tobytes()).hexdigest(),
        "working_support_pixel_sha256": hashlib.sha256(working_support.tobytes()).hexdigest(),
        "generation_mask_pixel_sha256": hashlib.sha256(generation.tobytes()).hexdigest(),
    }
    return original, support, work, working_support, generation, fitted, info


def compose(raw, original, support, work, working_support, fitted):
    assert raw.size == work.size
    working_result = inputs.composite_writeback(raw, work, working_support)
    projected = inputs.to_original(working_result, fitted, original.size)
    output = inputs.composite_writeback(projected, original, support)
    outside = np.asarray(support) == 0
    assert np.array_equal(np.asarray(output)[outside], np.asarray(original)[outside])
    return output


def build_config(p):
    """Hash actual loaded assets; also check inherited weights against provenance."""
    old_protocol_path = legacy.OUT / "protocol.json"
    expected_protocol = (legacy.OUT / "protocol.sha256").read_text(encoding="ascii").strip()
    if screen.sha(old_protocol_path) != expected_protocol:
        raise RuntimeError("Historical provenance protocol hash mismatch")
    old = screen.read(old_protocol_path)
    frozen = {Path(k).as_posix(): v for k, v in old["file_hashes"].items()}
    files = [
        legacy.BASE / "model_index.json",
        legacy.BASE / "scheduler/scheduler_config.json",
        legacy.BASE / "unet/config.json",
        legacy.BASE / "unet/diffusion_pytorch_model.fp16.safetensors",
        legacy.BASE / "vae/config.json",
        legacy.BASE / "vae/diffusion_pytorch_model.fp16.safetensors",
        legacy.LORA / "adapter_config.json",
        legacy.LORA / "adapter_model.safetensors",
        legacy.PRIOR / "prompt.pt",
    ]
    assets = {}
    for path in files:
        digest = screen.sha(path)
        rel = path.relative_to(ROOT).as_posix()
        if rel not in frozen or frozen[rel] != digest:
            raise RuntimeError(f"Asset differs from the inherited experiment: {rel}")
        assets[rel] = {"sha256": digest, "bytes": path.stat().st_size}
    training = screen.read(legacy.PRIOR / "training_legacy.json")
    if assets[(legacy.LORA / "adapter_model.safetensors").relative_to(ROOT).as_posix()]["sha256"] != training["adapter_sha256"]:
        raise RuntimeError("Adapter differs from its recorded training output")
    code_paths = [Path(__file__), Path(legacy.__file__), Path(screen.__file__),
                  ROOT / "src/photo_revival/restoration_inputs.py",
                  ROOT / "src/photo_revival/spatial_lora.py"]
    return {
        "method": METHOD, "implementation": "existing_local1024_loader_full_image_geometry",
        "protocol_sha256": screen.sha(OUT / "protocol.json"),
        "base_path": legacy.BASE.relative_to(ROOT).as_posix(),
        "lora_path": legacy.LORA.relative_to(ROOT).as_posix(),
        "lora_provenance": "existing unified_training_control_20260921/legacy/final; not retrained for OSEDiff screen",
        "lora_training_resolution": 256,
        "training_summary": {k: training["summary"].get(k) for k in
                             ("optimizer_steps", "train_samples", "validation_samples", "preprocessing")},
        "prompt": old["prompt"], "prompt_source": "cached embeddings verified by previous standard-control test",
        "seed": SEED, "strength": STRENGTH, "planned_steps": STEPS,
        "expected_actual_steps": ACTUAL_STEPS, "guidance_scale": GUIDANCE,
        "working_long_side": LONG_SIDE, "padding_multiple": 64,
        "mask_generation_cell_size": 8, "full_photo": True,
        "writeback": "binary original support at both working and original size",
        "dtype": "float16 with existing pipeline VAE handling",
        "loader": "compare_local1024_mask_lora_balanced.loader('lora')",
        "memory": "model_cpu_offload, VAE tiling, VAE slicing; inherited resource guards",
        "assets": assets,
        "code_sha256": {x.relative_to(ROOT).as_posix(): screen.sha(x) for x in code_paths},
        "versions": {k: importlib.metadata.version(k) for k in
                     ("torch", "torchvision", "diffusers", "transformers", "peft", "Pillow")},
        "comparison_limits": [
            "Known-mask SDXL pipeline versus blind OSEDiff raw output; not equal conditioning.",
            "SDXL fits working long side to1024; OSEDiff uses its own native-output/minimum-side preprocessing.",
            "Both are scored on exactly the same full images at original dimensions.",
            "Normal-region preservation is enforced by writeback, not learned by this adapter.",
            "The old 256-trained adapter is transferred to1024; this is the existing project baseline.",
            "Previously inspected development samples; not a sealed independent test.",
        ],
    }


def audit():
    """CPU-only geometry and mask checks; does not instantiate a model."""
    p = checked_protocol()
    records = []
    for row in p["samples"]:
        original, support, work, working_support, _, fitted, info = geometry(row)
        compose(work, original, support, work, working_support, fitted)
        records.append(dict(id=row["id"], **info))
    screen.write(OUT / "sdxl_full_geometry_audit.json", {
        "protocol_sha256": screen.sha(OUT / "protocol.json"),
        "cpu_only": True, "all_original_outside_support_pixels_preserved": True,
        "records": records,
    })
    print(json.dumps({"cpu_audit": "passed", "samples": len(records)}, ensure_ascii=False), flush=True)


def infer(limit=None):
    import torch

    if METHOD not in screen.LABELS:
        raise RuntimeError("Add sdxl_lora_full to the shared report LABELS before running")
    p = checked_protocol()
    if limit is not None and not 1 <= limit <= len(p["samples"]):
        raise ValueError("limit must be between1 and10")
    config = build_config(p)
    config_signature = signature(config)
    config_path = OUT / "sdxl_full_config.json"
    if config_path.exists():
        stored = screen.read(config_path)
        if stored["signature"] != config_signature or signature(stored["config"]) != config_signature:
            raise RuntimeError("Full-image SDXL configuration changed; refusing mixed-result resume")
    else:
        screen.write(config_path, {"signature": config_signature, "config": config})
    run = {"started_at": screen.stamp(), "config_signature": config_signature,
           "completed": [], "reused": [], "status": "running"}
    run_path = OUT / "sdxl_full_execution.json"
    screen.write(run_path, run)
    pipe = None
    try:
        selected = p["samples"][:limit]
        pending = []
        for row in selected:
            image_path = screen.predpath(row, METHOD)
            record_path = image_path.with_suffix(".json")
            row_signature = signature({"config_signature": config_signature, "row": row})
            if record_path.exists():
                record = screen.read(record_path)
                if record["stats"].get("inference_signature") != row_signature:
                    raise RuntimeError(f"Stale result signature: {row['id']}")
                if not image_path.is_file() or screen.sha(image_path) != record["image_sha256"]:
                    raise RuntimeError(f"Missing or changed saved result: {row['id']}")
                if record["id"] != row["id"] or record["method"] != METHOD:
                    raise RuntimeError(f"Result identity mismatch: {row['id']}")
                run["reused"].append(row["id"])
            elif image_path.exists():
                raise RuntimeError(f"Uncommitted image without result record: {image_path}")
            else:
                pending.append((row, row_signature))
        if pending:
            legacy.setup()
            pipe = legacy.loader("lora")
            embeddings = legacy.load_embeddings()
            for row, row_signature in pending:
                legacy.guard()
                original, support, work, working_support, generation, fitted, geom = geometry(row)
                steps, decodes = [], []

                def callback(_pipe, index, timestep, values):
                    if not torch.isfinite(values["latents"]).all():
                        raise RuntimeError("Nonfinite SDXL denoising latent")
                    steps.append(index)
                    legacy.guard()
                    return {}

                def decode_hook(_module, _args, output):
                    if not torch.isfinite(output).all():
                        raise RuntimeError("Nonfinite SDXL decoder output before image clipping")
                    decodes.append(True)

                handle = pipe.vae.decoder.register_forward_hook(decode_hook)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                try:
                    with torch.inference_mode():
                        raw = pipe(
                            image=work, mask_image=generation,
                            height=work.height, width=work.width,
                            strength=STRENGTH, num_inference_steps=STEPS,
                            guidance_scale=GUIDANCE,
                            generator=torch.Generator("cuda").manual_seed(SEED),
                            callback_on_step_end=callback, **embeddings,
                        ).images[0].convert("RGB")
                    if len(steps) != ACTUAL_STEPS or not decodes:
                        raise RuntimeError(f"Unexpected diffusion/decode steps: {len(steps)}, {len(decodes)}")
                    output = compose(raw, original, support, work, working_support, fitted)
                    torch.cuda.synchronize()
                    stats = {
                        "seconds": time.perf_counter() - started,
                        "steps": len(steps), "finite_decodes": len(decodes),
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "available_ram_bytes": psutil.virtual_memory().available,
                        "inference_signature": row_signature,
                        "config_signature": config_signature, "config": config,
                        "geometry": geom, "outside_support_exactly_unchanged": True,
                    }
                finally:
                    handle.remove()
                    pipe.maybe_free_model_hooks()
                screen.save_output(row, METHOD, output, stats)
                run["completed"].append(row["id"])
                screen.write(run_path, run)
                print(json.dumps({"id": row["id"], "method": METHOD,
                                  "seconds": stats["seconds"], "working_size": list(work.size)},
                                 ensure_ascii=False), flush=True)
        run["finished_at"] = screen.stamp()
        run["status"] = "complete" if limit is None else "preflight_complete"
        screen.write(run_path, run)
    except Exception:
        run["status"] = "failed"
        run["traceback"] = traceback.format_exc()
        screen.write(run_path, run)
        raise
    finally:
        if pipe is not None:
            pipe.maybe_free_model_hooks()
            pipe.remove_all_hooks()
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        screen.report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit", "infer"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "audit":
        audit()
    else:
        infer(args.limit)
