"""Frozen 10-pair + 1-real SD1.5 inpainting screen, no LoRA training.

The primary arm uses the original working binary mask in the standard pipeline.
Two fixed engineering diagnostics expand it to complete 8x8 working cells.
Composed outputs write back only original native support; raw output is retained.
This is a pretrained starting-point check, not a newly trained SD+LoRA method.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from PIL import Image
import test_osediff_pretrained as screen

ROOT = screen.ROOT
PROTOCOL = ROOT / "artifacts/evaluations/osediff_screen_20261016/protocol.json"
EXPECTED_PROTOCOL = "35974b0033413a3870ba2865927ed1fe19906eac7e84ba3a42147e37d8e0eccb"
OUT = ROOT / "artifacts/evaluations/sd_alternatives_screen_20261016/sd15"
BASE = ROOT / "models/base/sd15_inpainting_fp16"
PROMPT = "an old photograph, natural photographic details, consistent texture"
METHODS = ("sd15_inpaint_native_s1", "sd15_inpaint_s1", "sd15_inpaint_s04")

def method_id(strength, mask_mode):
    if mask_mode == "native":
        if strength != 1.0:
            raise ValueError("The predeclared native-mask arm uses strength=1 only")
        return "sd15_inpaint_native_s1"
    return "sd15_inpaint_s1" if strength == 1.0 else "sd15_inpaint_s04"

def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def checked_protocol():
    if screen.sha(PROTOCOL) != EXPECTED_PROTOCOL:
        raise RuntimeError("Frozen source protocol changed")
    p = screen.read(PROTOCOL)
    for row in p["samples"] + p["real_samples"]:
        for key in ("degraded_path", "mask_path", "clean_path"):
            if key not in row:
                continue
            actual = screen.sha(ROOT / row[key])
            expected = row.get(key.replace("_path", "_sha256"))
            if expected and actual != expected:
                raise RuntimeError(f"Frozen input changed: {row['id']} {key}")
    return p

def geometry(row, mask_mode="cell8"):
    original = screen.picture(ROOT / row["degraded_path"])
    support = screen.picture(ROOT / row["mask_path"], "L")
    assert original.size == support.size == tuple(row["original_size"])
    m = np.asarray(support)
    assert np.isin(m, (0, 255)).all() and m.any()
    scale = 512 / max(original.size)
    fitted = tuple(max(1, round(x * scale)) for x in original.size)
    resized = original.resize(fitted, Image.Resampling.LANCZOS)
    values = np.pad(np.asarray(resized), ((0, -fitted[1] % 64), (0, -fitted[0] % 64), (0, 0)), mode="edge")
    work = Image.fromarray(values)
    # Area-resampled support preserves every damaged source region when shrinking.
    sampling = Image.Resampling.BOX if scale < 1 else Image.Resampling.NEAREST
    small = np.asarray(support.resize(fitted, sampling)) > 0
    wm = np.zeros((work.height, work.width), dtype=bool)
    wm[:fitted[1], :fitted[0]] = small
    cells = wm.reshape(work.height // 8, 8, work.width // 8, 8).max(axis=(1, 3))
    expanded = np.repeat(np.repeat(cells, 8, axis=0), 8, axis=1)
    assert np.all(expanded[wm])
    selected = wm if mask_mode == "native" else expanded
    gen = Image.fromarray(selected.astype(np.uint8) * 255)
    # Diffusers prepares latent masks using nearest interpolation. For exact
    # multiples of eight, its source indices are 0,8,16,... in each direction.
    # These numbers measure the standard pipeline behavior without correcting it.
    latent = selected[::8, ::8]
    effective = np.repeat(np.repeat(latent, 8, axis=0), 8, axis=1)
    info = dict(original_size=list(original.size), fitted_size=list(fitted), working_size=list(work.size),
                working_long_side=512, padding="edge_bottom_right_multiple64", image_resample="Lanczos",
                mask_projection="BOX_any_positive_when_downsampling_else_nearest", mask_mode=mask_mode,
                mask_cells=None if mask_mode == "native" else 8,
                original_mask_fraction=float((m > 0).mean()), working_support_fraction=float(wm.mean()),
                generation_mask_fraction=float(selected.mean()),
                internal_latent_mask_projection="standard_diffusers_nearest_downsample_8x_no_override",
                internal_latent_mask_fraction=float(latent.mean()),
                working_support_lost_fraction=float(np.count_nonzero(wm & ~effective) / np.count_nonzero(wm)),
                generation_mask_pixel_sha256=hashlib.sha256(gen.tobytes()).hexdigest())
    return original, support, work, gen, fitted, info

def config(p, strength, mask_mode):
    manifest = screen.read(OUT / "assets_manifest.json")
    if not manifest.get("complete"):
        raise RuntimeError("Asset manifest not complete")
    assets = {}
    for asset in manifest["assets"]:
        path = ROOT / asset["local_path"]
        digest = screen.sha(path)
        if asset["status"] != "verified" or digest != asset["sha256"]:
            raise RuntimeError(f"Unverified/changed asset: {path}")
        assets[asset["local_path"]] = dict(sha256=digest, bytes=path.stat().st_size)
    real_masks = {r["id"]: screen.sha(ROOT / r["mask_path"]) for r in p["real_samples"]}
    return dict(method=method_id(strength, mask_mode), source_protocol_sha256=screen.sha(PROTOCOL),
                model_repository=manifest["repository"], revision=manifest["revision"], assets=assets,
                prompt=PROMPT, negative_prompt="", seed=42, steps=30, strength=strength, guidance_scale=7.5,
                expected_actual_steps=30 if strength == 1.0 else 12,
                scheduler="DDIMScheduler.from_config(pinned PNDM scheduler config); deterministic eta=0",
                role="primary_standard_inpainting" if mask_mode == "native" else "predeclared_engineering_mask_expansion_diagnostic",
                long_side=512, mask_mode=mask_mode,
                mask_conditioning="original_working_support_no_expansion" if mask_mode == "native" else "8x8 coverage expansion of provided support",
                design_decision={
                    "made_before_first_model_output": True,
                    "evidence": "artifacts/evaluations/sd_alternatives_screen_20261016/sd15/geometry_audit.json",
                    "evidence_sha256": screen.sha(OUT / "geometry_audit.json"),
                    "reason": "CPU geometry audit showed cell8 masks expanding 2.29% to14.77% and13.54% to68.53%; added native mask primary before any model inference or scoring.",
                    "arms": ["native_s1 primary", "cell8_s1 engineering diagnostic", "cell8_s04 engineering diagnostic"],
                    "selection": "All samples run in all three fixed arms; no per-image best-of selection; no native_s04 arm."},
                main_output="raw generation projected to native dimensions then original binary support writeback",
                raw_output="saved separately with no writeback", lora=None, training=False,
                safety_checker="disabled for controlled local evaluation", precision="fp16",
                memory="model CPU offload; VAE slicing and tiling; torch SDPA",
                real_mask_sha256=real_masks, real_mask_origin="assistant partial annotation, not gold",
                code_sha256={Path(__file__).relative_to(ROOT).as_posix(): screen.sha(Path(__file__)),
                             Path(screen.__file__).relative_to(ROOT).as_posix(): screen.sha(Path(screen.__file__))},
                versions={k: importlib.metadata.version(k) for k in ("torch", "diffusers", "transformers", "accelerate", "Pillow")},
                limitations=["Previously inspected development images; five sources per group.",
                             "Uses known synthetic mask; blind restoration models have different information.",
                             "Normal-region preservation in main output is enforced by writeback.",
                             "At strength=1, erased masked contents are generated from context; broad aging support can remove most evidence.",
                             "No LoRA has been trained or tested for this candidate."])

def collect(p):
    records = []
    for row in p["samples"] + p["real_samples"]:
        for method in tuple(x for main in METHODS for x in (main, main + "_raw")):
            path = OUT / "predictions" / row["id"] / (method + ".json")
            if path.exists():
                records.append(screen.read(path))
    screen.write(OUT / "records.json", records)
    summary = {}
    for group in ("thin", "aging"):
        summary[group] = {}
        for method in tuple(x for main in METHODS for x in (main, main + "_raw")):
            subset = [r for r in records if r["group"] == group and r["method"] == method]
            if subset:
                keys = ("full_psnr_db", "masked_mse", "masked_psnr_db", "full_ssim", "outside_change_mae", "mask_fraction")
                summary[group][method] = dict(n=len(subset), **{k: float(np.mean([r[k] for r in subset])) for k in keys})
    screen.write(OUT / "summary.json", summary)

def infer(limit=None, strength=1.0, mask_mode="native"):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this bounded screen")
    p = checked_protocol()
    method = method_id(strength, mask_mode)
    settings = config(p, strength, mask_mode)
    sig = signature(settings)
    configpath = OUT / (method + "_run_config.json")
    if configpath.exists() and screen.read(configpath)["signature"] != sig:
        raise RuntimeError("Configuration changed; refusing mixed-result resume")
    screen.write(configpath, dict(signature=sig, config=settings))
    selected = p["samples"][:limit] + (p["real_samples"] if limit is None else [])
    run = dict(status="running", started_at=screen.stamp(), signature=sig, completed=[], reused=[], failures=[])
    execution_path = OUT / (method + "_execution.json")
    screen.write(execution_path, run)
    pipe = None
    try:
        for row in selected:
            target = OUT / "predictions" / row["id"]
            rowsig = signature(dict(config=sig, row=row))
            existing = [target / (name + ".json") for name in (method, method + "_raw")]
            if all(path.exists() for path in existing):
                for path in existing:
                    record = screen.read(path)
                    if record["stats"]["inference_signature"] != rowsig or screen.sha(ROOT / record["image_path"]) != record["image_sha256"]:
                        raise RuntimeError(f"Changed saved output: {row['id']}")
                run["reused"].append(row["id"])
                continue
            if any(path.exists() for path in existing):
                raise RuntimeError(f"Incomplete output pair, preserve and inspect: {row['id']}")
            if pipe is None:
                pipe = StableDiffusionInpaintPipeline.from_pretrained(str(BASE), torch_dtype=torch.float16,
                    variant="fp16", use_safetensors=True, local_files_only=True, safety_checker=None,
                    feature_extractor=None, requires_safety_checker=False)
                if pipe.unet.config.in_channels != 9:
                    raise RuntimeError("Expected pretrained 9-channel inpainting UNet")
                pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
                pipe.enable_model_cpu_offload()
                pipe.enable_vae_slicing()
                pipe.enable_vae_tiling()
            original, support, work, generation, fitted, geom = geometry(row, mask_mode)
            target.mkdir(parents=True, exist_ok=True)
            generation.save(target / (method + "_generation_mask_working.png"))
            work.save(target / "input_working.png")
            steps, decodes = [], []
            def callback(_pipe, index, timestep, values):
                if not torch.isfinite(values["latents"]).all():
                    raise RuntimeError("Nonfinite denoising latent")
                steps.append(index)
                return {}
            def decode_hook(_module, _args, output):
                if not torch.isfinite(output).all():
                    raise RuntimeError("Nonfinite VAE output before clipping")
                decodes.append(True)
            hook = pipe.vae.decoder.register_forward_hook(decode_hook)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            try:
                with torch.inference_mode():
                    prediction = pipe(prompt=PROMPT, negative_prompt="", image=work, mask_image=generation,
                        width=work.width, height=work.height, strength=strength, num_inference_steps=30,
                        guidance_scale=7.5, generator=torch.Generator(device="cpu").manual_seed(42),
                        callback_on_step_end=callback).images[0]
                torch.cuda.synchronize()
            finally:
                hook.remove()
            if not decodes or len(steps) != settings["expected_actual_steps"]:
                raise RuntimeError(f"Unexpected denoising/decode execution: {len(steps)} steps, {len(decodes)} decodes")
            raw = prediction.crop((0, 0, *fitted)).resize(original.size, Image.Resampling.LANCZOS)
            output = Image.composite(raw, original, support)
            outside = np.asarray(support) == 0
            assert np.array_equal(np.asarray(output)[outside], np.asarray(original)[outside])
            stats = dict(inference_signature=rowsig, elapsed_seconds=time.perf_counter()-started,
                         peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                         peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
                         gpu_name=torch.cuda.get_device_name(), actual_steps=len(steps), geometry=geom,
                         finite_latents_and_decoder=True, mask_origin=row.get("mask_origin", "known_synthetic_support"))
            # Ground truth is opened only after inference, and never conditions the model.
            clean = screen.picture(ROOT / row["clean_path"]) if "clean_path" in row else None
            for output_method, image in ((method, output), (method + "_raw", raw)):
                imagepath = target / (output_method + ".png")
                image.save(imagepath)
                record = dict(id=row["id"], source_id=row["source_id"], group=row.get("group", "real"), method=output_method,
                              image_path=imagepath.relative_to(ROOT).as_posix(), image_sha256=screen.sha(imagepath), stats=stats,
                              reference_available=clean is not None)
                if clean is not None:
                    record.update(screen.metrics(clean, image, original, support))
                screen.write(imagepath.with_suffix(".json"), record)
            run["completed"].append(row["id"])
            screen.write(execution_path, run)
            collect(p)
            print(json.dumps(dict(completed=row["id"], **stats), ensure_ascii=False), flush=True)
        run["status"] = "complete" if limit is None else "partial_requested_limit"
    except Exception as exc:
        run["status"] = "failed"
        run["failures"].append(dict(error=str(exc), traceback=traceback.format_exc()))
        raise
    finally:
        run["finished_at"] = screen.stamp()
        screen.write(execution_path, run)
        collect(p)
        if pipe is not None:
            pipe.maybe_free_model_hooks()
            del pipe
        gc.collect()
        torch.cuda.empty_cache()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "infer", "report"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--strength", type=float, choices=(1.0, 0.4),
                        help="When specified without mask mode, select the corresponding cell8 diagnostic")
    parser.add_argument("--mask-mode", choices=("native", "cell8"),
                        help="No options runs all three predeclared arms; native requires strength1")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 10:
        raise ValueError("limit must be 1..10")
    if args.action == "infer":
        if args.mask_mode == "native":
            if args.strength not in (None, 1.0):
                raise ValueError("Only native strength1 is predeclared")
            arms = ((1.0, "native"),)
        elif args.mask_mode == "cell8" or args.strength is not None:
            arms = tuple((strength, "cell8") for strength in ((args.strength,) if args.strength is not None else (1.0, 0.4)))
        else:
            arms = ((1.0, "native"), (1.0, "cell8"), (0.4, "cell8"))
        for strength, mask_mode in arms:
            infer(args.limit, strength, mask_mode)
    elif args.action == "report":
        collect(checked_protocol())
    else:
        p = checked_protocol()
        audit = [{"id": row["id"], **geometry(row, mask_mode)[-1]}
                 for row in p["samples"] + p["real_samples"] for mask_mode in ("native", "cell8")]
        screen.write(OUT / "three_arm_geometry_audit.json", dict(protocol_sha256=screen.sha(PROTOCOL), records=audit))
        print(json.dumps(dict(audit="passed", count=len(audit)), ensure_ascii=False))

if __name__ == "__main__":
    main()
