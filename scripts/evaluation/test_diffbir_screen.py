"""Frozen DiffBIR v2.1 whole-image screen using the official model/pipeline.

No downloads or training. Only degraded pixels enter inference. Existing clean
references/masks are opened after inference, for scoring and the separately
labelled oracle-writeback diagnostic. The older OSEDiff screen is read-only.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ["ATTN_MODE"] = "sdp"

import numpy as np
from PIL import Image

from test_osediff_pretrained import metrics, picture, read, sha, stamp, write

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "third_party/DiffBIR"
OUT = ROOT / "artifacts/evaluations/sd_alternatives_screen_20261016/diffbir"
PROTOCOL = ROOT / "artifacts/evaluations/osediff_screen_20261016/protocol.json"
PROTOCOL_SHA256 = "35974b0033413a3870ba2865927ed1fe19906eac7e84ba3a42147e37d8e0eccb"
METHOD = "diffbir_v21"
UNUSED_CLIP_MISSING_KEYS = {
    "cond_stage_model.model.logit_scale",
    "cond_stage_model.model.text_projection",
    *{f"cond_stage_model.model.transformer.resblocks.23.{suffix}" for suffix in (
        "attn.in_proj_bias", "attn.in_proj_weight", "attn.out_proj.bias", "attn.out_proj.weight",
        "ln_1.bias", "ln_1.weight", "ln_2.bias", "ln_2.weight",
        "mlp.c_fc.bias", "mlp.c_fc.weight", "mlp.c_proj.bias", "mlp.c_proj.weight",
    )},
}
PARAMETERS = {
    "steps": 10, "strength": 1.0,
    "cleaner_tiled": True, "cleaner_tile_size": 256, "cleaner_tile_stride": 128,
    "vae_encoder_tiled": True, "vae_encoder_tile_size": 256,
    "vae_decoder_tiled": True, "vae_decoder_tile_size": 256,
    "cldm_tiled": True, "cldm_tile_size": 512, "cldm_tile_stride": 256,
    "pos_prompt": "", "neg_prompt": "low quality, blurry, low-resolution, noisy, unsharp, weird textures",
    "cfg_scale": 8.0, "start_point_type": "noise",
    "sampler_type": "edm_dpm++_3m_sde", "noise_aug": 0,
    "rescale_cfg": False, "s_churn": 0.0, "s_tmin": 0.0,
    "s_tmax": 300.0, "s_noise": 1.0, "eta": 1.0, "order": 1,
}


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def versions() -> dict:
    names = ("torch", "torchvision", "numpy", "omegaconf", "einops", "scipy",
             "ftfy", "regex", "torchsde", "timm", "Pillow", "scikit-image")
    return {name: importlib.metadata.version(name) for name in names}


def import_official():
    sys.path.insert(0, str(REPO))
    import torch
    from omegaconf import OmegaConf
    from diffbir.model import ControlLDM, Diffusion, SwinIR
    from diffbir.pipeline import SwinIRPipeline
    from diffbir.utils.common import instantiate_from_config
    import diffbir.pipeline as pipeline_module
    from diffbir.model.config import Config, AttnMode
    if Config.attn_mode != AttnMode.SDP:
        raise RuntimeError("This frozen run requires PyTorch SDP attention")
    return torch, OmegaConf, SwinIRPipeline, instantiate_from_config, pipeline_module


def source_record() -> dict:
    files = list((REPO / "diffbir").rglob("*.py"))
    files += list((REPO / "configs/inference").glob("*.yaml"))
    files += [REPO / "diffbir/model/open_clip/bpe_simple_vocab_16e6.txt.gz", REPO / "LICENSE"]
    hashes = {relative(path): sha(path) for path in sorted(files)}
    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "-C", str(REPO), "diff", "--", "diffbir", "configs/inference"], text=True)
    return {"repository": "https://github.com/XPixelGroup/DiffBIR", "revision": revision,
            "file_sha256": hashes, "local_diff": diff,
            "entrypoint_note": "Call official SwinIRPipeline directly; local inference/loop.py is incomplete and is not imported.",
            "driver_sha256": sha(Path(__file__)),
            "metrics_helper_sha256": sha(Path(__file__).with_name("test_osediff_pretrained.py"))}


def asset_record(paths: dict[str, Path]) -> dict:
    manifest_path = OUT / "assets_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Official verified asset manifest is required: {manifest_path}")
    manifest = read(manifest_path)
    entries = manifest.get("assets", [])
    if len(entries) != 3 or len({entry["path"] for entry in entries}) != 3:
        raise RuntimeError("DiffBIR manifest must contain exactly three unique model assets")
    expected_names = {"sd_zsnr": "sd2.1-base-zsnr-laionaes5.ckpt",
                      "controlnet": "DiffBIR_v2.1.pt", "cleaner": "realesrgan_s4_swinir_100k.pth"}
    records = {}
    for name, path in paths.items():
        matches = [entry for entry in entries if (ROOT / entry["path"]).resolve() == path.resolve()]
        if len(matches) != 1:
            raise RuntimeError(f"Requested {name} path is not uniquely covered by official manifest: {path}")
        entry = matches[0]
        if entry.get("name") != expected_names[name] or entry.get("repository") != "lxq007/DiffBIR-v2":
            raise RuntimeError(f"Unexpected source for {name} in DiffBIR manifest")
        if entry.get("status") != "verified":
            raise RuntimeError(f"Official download has not verified {name}: {entry.get('status')}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} weight; main agent must download it: {path}")
        size = path.stat().st_size
        if size != entry.get("expected_bytes") or size != entry.get("actual_bytes"):
            raise RuntimeError(f"Official manifest size mismatch for {name}")
        print(f"Hashing {name}: {path.name}", flush=True)
        digest = sha(path)
        if digest != entry.get("expected_sha256") or digest != entry.get("sha256"):
            raise RuntimeError(f"Official expected SHA256 mismatch for {name}")
        records[name] = {"path": relative(path), "bytes": size, "sha256": digest,
                         "expected_sha256": entry["expected_sha256"], "expected_bytes": entry["expected_bytes"],
                         "repository": entry["repository"], "revision": entry["revision"],
                         "url": entry["url"], "status": "verified_again_before_model_loading"}
    return {"files": records, "download_manifest_path": relative(manifest_path),
            "download_manifest_sha256": sha(manifest_path)}


def safe_state(torch, path: Path) -> dict:
    # Never fall back to arbitrary pickle execution if metadata is unsupported.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"Expected a nonempty checkpoint state dict: {path}")
    if all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise RuntimeError(f"Checkpoint model state includes non-tensor values: {path}")
    return state


class DiffBIRBackend:
    def __init__(self, assets: dict[str, Path], device="cuda"):
        torch, OmegaConf, SwinIRPipeline, instantiate, pipeline_module = import_official()
        if device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("This frozen low-VRAM profile requires CUDA; no automatic CPU fallback")
        self.torch, self.pipeline_module, self.device = torch, pipeline_module, device
        self.dtype = torch.float16
        self.audit = {}
        self._guard_handles = []
        self.unused_clip_guard_calls = {"resblock_23": 0, "full_openclip_forward": 0}
        print("Loading official DiffBIR stage-1 SwinIR on CPU", flush=True)
        self.cleaner = instantiate(OmegaConf.load(REPO / "configs/inference/swinir.yaml"))
        state = safe_state(torch, assets["cleaner"])
        message = self.cleaner.load_state_dict(state, strict=True)
        self.audit["cleaner"] = {"strict": True, "key_count": len(state),
                                 "missing": list(message.missing_keys), "unexpected": list(message.unexpected_keys)}
        del state
        self.cleaner.eval().requires_grad_(False)

        print("Loading official DiffBIR SD2.1-zsnr and IRControlNet on CPU", flush=True)
        self.cldm = instantiate(OmegaConf.load(REPO / "configs/inference/cldm.yaml"))
        state = safe_state(torch, assets["sd_zsnr"])
        unused, missing = self.cldm.load_pretrained_sd(state)
        clip = self.cldm.clip
        if clip.layer != "penultimate" or clip.layer_idx != 1 or len(clip.model.transformer.resblocks) != 24:
            raise RuntimeError("The exact unused-CLIP allowlist requires the official 24-layer penultimate encoder")
        if missing - UNUSED_CLIP_MISSING_KEYS:
            raise RuntimeError(f"SD2.1-zsnr lacks parameters outside the exact unused-CLIP allowlist: {sorted(missing - UNUSED_CLIP_MISSING_KEYS)}")

        def unused_guard(name):
            def fail_if_called(_module, _args):
                self.unused_clip_guard_calls[name] += 1
                raise RuntimeError(f"Unused/incompletely loaded CLIP path was executed: {name}")
            return fail_if_called

        # FrozenOpenCLIPEmbedder.encode_with_transformer calls token embedding,
        # positional embedding, blocks 0..22 and ln_final. It neither invokes
        # block 23 nor reads logit_scale/text_projection. Guard the excluded
        # block and the alternative full-CLIP forward at runtime as well.
        self._guard_handles.append(clip.model.transformer.resblocks[23].register_forward_pre_hook(unused_guard("resblock_23")))
        self._guard_handles.append(clip.model.register_forward_pre_hook(unused_guard("full_openclip_forward")))
        self.audit["sd_zsnr"] = {
            "strict_complete_used_parameter_coverage": True, "key_count": len(state),
            "missing": sorted(missing), "unused": sorted(unused),
            "exact_allowed_missing_keys": sorted(UNUSED_CLIP_MISSING_KEYS),
            "allowlist_reason": "Official 24-layer penultimate text encoder uses blocks 0..22; no pooled/text projection or logit scaling",
            "runtime_guards": ["resblock_23_forward_forbidden", "full_openclip_forward_forbidden"],
        }
        del state
        state = safe_state(torch, assets["controlnet"])
        self.cldm.load_controlnet_from_ckpt(state)  # Official method uses strict=True.
        self.audit["controlnet"] = {"strict": True, "key_count": len(state), "missing": [], "unexpected": []}
        del state
        # Same official cast operation, moved before .to(cuda) to avoid a
        # temporary full-fp32 GPU allocation. VAE, CLIP and GroupNorm stay fp32.
        self.cldm.eval().requires_grad_(False)
        self.cldm.cast_dtype(self.dtype)
        self.cldm.to(device)
        self.cleaner.to(device)
        self.diffusion = instantiate(OmegaConf.load(REPO / "configs/inference/diffusion_v2.1.yaml"))
        self.diffusion.to(device)
        backend = self

        class AuditedPipeline(SwinIRPipeline):
            def apply_cleaner(pipeline_self, *args, **kwargs):
                output = super().apply_cleaner(*args, **kwargs)
                backend.check_finite(output, "stage1_condition")
                backend.stage_sizes["stage1_condition_wh"] = [output.shape[3], output.shape[2]]
                # Capture this already-computed stage only as a diagnostic.
                captured = torch.nn.functional.interpolate(
                    output.detach().float(), size=pipeline_self.output_size,
                    mode="bicubic", antialias=True,
                )
                backend.stage1_output = (captured[0] * 255).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                return output

            def apply_cldm(pipeline_self, *args, **kwargs):
                output = super().apply_cldm(*args, **kwargs)
                backend.check_finite(output, "decoded_stage2_before_color_fix")
                return output

        self.pipeline = AuditedPipeline(self.cleaner, self.cldm, self.diffusion, None, device)
        gc.collect()
        torch.cuda.empty_cache()

    def check_finite(self, value, stage):
        if not self.torch.isfinite(value).all().item():
            raise RuntimeError(f"Nonfinite DiffBIR floating-point values at {stage}; result must not be scored")
        self.finite_checks.append(stage)

    def infer(self, image: Image.Image, seed=42):
        torch = self.torch
        image = image.convert("RGB")
        array = np.asarray(image).copy()
        self.stage_sizes = {"original_wh": list(image.size)}
        self.finite_checks = []
        self.stage1_output = None
        # The official run quantizes after wavelet correction; validate before
        # that cast can conceal NaN/Inf, without changing the correction itself.
        original_wavelet = self.pipeline_module.wavelet_reconstruction

        def checked_wavelet(*args, **kwargs):
            output = original_wavelet(*args, **kwargs)
            self.check_finite(output, "wavelet_color_fix_before_quantization")
            return output

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            self.pipeline_module.wavelet_reconstruction = checked_wavelet
            with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype):
                result = self.pipeline.run(array[None], **PARAMETERS)
        finally:
            self.pipeline_module.wavelet_reconstruction = original_wavelet
        torch.cuda.synchronize()
        if result.shape != array[None].shape or result.dtype != np.uint8:
            raise RuntimeError(f"Official pipeline failed to preserve original dimensions: {result.shape}")
        stats = {"seconds": time.perf_counter() - start, "seed": seed,
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                 "sizes": self.stage_sizes, "output_size": list(image.size),
                 "finite_checks": self.finite_checks, "parameters": PARAMETERS,
                 "unused_clip_guard_calls": dict(self.unused_clip_guard_calls),
                 "captioner": "none", "precision": "fp16_autocast_official_mixed_weights",
                 "timing_note": "Includes finite checks and stage-1 diagnostic capture; excludes model loading and scoring",
                 "output_policy": "Official wavelet alignment then original-size bicubic return; no mask given to model"}
        return Image.fromarray(result[0]), Image.fromarray(self.stage1_output), stats

    def close(self):
        for handle in self._guard_handles:
            handle.remove()
        self._guard_handles.clear()
        for name in ("pipeline", "cleaner", "cldm", "diffusion"):
            if hasattr(self, name):
                delattr(self, name)
        gc.collect()
        self.torch.cuda.empty_cache()


def save_pair(row, method, output, stats, signature):
    # GT and mask are read here, after the model has produced its output.
    degraded, clean, mask = [picture(ROOT / row[key], "L" if key == "mask_path" else "RGB")
                             for key in ("degraded_path", "clean_path", "mask_path")]
    if output.size != degraded.size or clean.size != degraded.size or mask.size != degraded.size:
        raise RuntimeError(f"Scoring dimension mismatch for {row['id']}")
    path = OUT / "predictions" / row["id"] / f"{method}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(path)
    record = dict(id=row["id"], source_id=row["source_id"], group=row["group"], level=row["level"],
                  method=method, image_path=relative(path), image_sha256=sha(path),
                  **metrics(clean, output, degraded, mask), stats=stats, run_signature=signature)
    write(path.with_suffix(".json"), record)
    return record


def validate_input(row):
    path = ROOT / row["degraded_path"]
    if sha(path) != row["degraded_sha256"]:
        raise RuntimeError(f"Frozen degraded input changed: {row['id']}")
    image = picture(path)
    if list(image.size) != row["original_size"]:
        raise RuntimeError(f"Frozen input dimensions changed: {row['id']}")
    return image


def already_done(path: Path, signature: str) -> bool:
    if not path.is_file():
        return False
    record = read(path)
    if record.get("run_signature") != signature:
        raise RuntimeError(f"Refusing to mix changed configuration into existing output: {path}")
    image_path = ROOT / record["image_path"]
    if not image_path.is_file() or sha(image_path) != record["image_sha256"]:
        raise RuntimeError(f"Stored prediction integrity failure: {path}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Run the first frozen paired sample using the same formal parameters")
    parser.add_argument("--include-real", action="store_true")
    parser.add_argument("--only-real", action="store_true")
    parser.add_argument("--sd-weight", type=Path, default=ROOT / "models/weights/sd2.1-base-zsnr-laionaes5.ckpt")
    parser.add_argument("--control-weight", type=Path, default=ROOT / "models/weights/DiffBIR_v2.1.pt")
    parser.add_argument("--cleaner-weight", type=Path, default=ROOT / "models/weights/realesrgan_s4_swinir_100k.pth")
    args = parser.parse_args()
    if args.check_imports:
        torch, *_ = import_official()
        print(json.dumps({"status": "imports_ok", "versions": versions(),
                          "cuda_initialized": torch.cuda.is_initialized()}, indent=2), flush=True)
        return
    if sha(PROTOCOL) != PROTOCOL_SHA256:
        raise RuntimeError("The frozen OSEDiff 10+1 protocol SHA256 does not match this experiment")
    torch, *_ = import_official()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9)
    protocol = read(PROTOCOL)
    if len(protocol["samples"]) != 10 or len(protocol.get("real_samples", [])) != 1:
        raise RuntimeError("Expected the unchanged OSEDiff 10+1 screening protocol")
    assets = {"sd_zsnr": args.sd_weight, "controlnet": args.control_weight, "cleaner": args.cleaner_weight}
    source = source_record()
    config = {"method": METHOD, "version": "v2.1", "task": "sr", "upscale": 1, "seed": 42,
              "captioner": "none", "parameters": PARAMETERS,
              "protocol_path": relative(PROTOCOL), "protocol_sha256": sha(PROTOCOL),
              "source": source, "assets": asset_record(assets), "versions": versions(),
              "python": platform.python_version(), "platform": platform.platform(),
              "gpu": torch.cuda.get_device_name(), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
              "mask_usage": "None during inference; exact saved mask used only for scoring and separate oracle writeback",
              "input_policy": "No new degradation; native degraded pixels passed unmodified to official pipeline",
              "precision_note": "Official cast_dtype(fp16) performed on CPU before GPU transfer to avoid transient fp32 VRAM allocation",
              "strength_note": "DiffBIR strength=1.0 scales its 13 ControlNet residuals; it is not SD1.5 img2img/inpainting denoising strength",
              "unused_clip_parameter_policy": {"allowed_missing_keys": sorted(UNUSED_CLIP_MISSING_KEYS),
                  "condition": "24-layer official penultimate encoder, layer_idx=1",
                  "runtime_guards": "Block 23 and full OpenCLIP forward must never execute",
                  "scope": "Loading-audit compatibility correction only; no sampling/model parameter changes"},
              "scope": "Previously observed development photos; screening, not an independent benchmark",
              "caption_note": "Officially supported low-memory none mode; not the LLaVA-captioned demo configuration"}
    signature = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    config_path = OUT / "run_config.json"
    if config_path.exists() and read(config_path)["run_signature"] != signature:
        raise RuntimeError("Frozen DiffBIR run configuration changed; use a new experiment directory")
    if not config_path.exists():
        write(config_path, dict(config, run_signature=signature, frozen_at=stamp()))
    rows = [] if args.only_real else protocol["samples"][:1] if args.preflight else protocol["samples"]
    real_rows = protocol["real_samples"] if args.include_real or args.only_real else []
    backend = None
    try:
        backend = DiffBIRBackend(assets)
        write(OUT / "model_load_audit.json", {"run_signature": signature, "audit": backend.audit, "loaded_at": stamp()})
        for row in rows + real_rows:
            is_real = "clean_path" not in row
            record_path = (OUT / "real" / f"{row['id']}__{METHOD}.json" if is_real
                           else OUT / "predictions" / row["id"] / f"{METHOD}.json")
            image = validate_input(row)
            if already_done(record_path, signature):
                print(f"Verified cached result: {row['id']}", flush=True)
                continue
            print(f"Running {METHOD}: {row['id']} {image.size}", flush=True)
            try:
                output, stage1, stats = backend.infer(image, seed=42)
                stats.update(config_path=relative(config_path), run_signature=signature,
                             model_load_audit_path=relative(OUT / "model_load_audit.json"))
                if is_real:
                    path = record_path.with_suffix(".png")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    output.save(path)
                    write(record_path, dict(id=row["id"], source_id=row["source_id"], method=METHOD,
                          input_path=row["degraded_path"], input_sha256=row["degraded_sha256"],
                          image_path=relative(path), output_path=relative(path), image_sha256=sha(path),
                          stats=stats, full_reference_metrics=None, run_signature=signature))
                else:
                    for key in ("clean_path", "mask_path"):
                        if sha(ROOT / row[key]) != row[key.replace("_path", "_sha256")]:
                            raise RuntimeError(f"Frozen scoring asset changed: {key}")
                    save_pair(row, "diffbir_stage1_diagnostic", stage1,
                              {"diagnostic": "Official stage-1 SwinIR only; captured from the same pass"}, signature)
                    mask = np.asarray(picture(ROOT / row["mask_path"], "L")) >= 128
                    composed = Image.fromarray(np.where(mask[:, :, None], np.asarray(output), np.asarray(image)).astype(np.uint8))
                    save_pair(row, METHOD + "_oracle_writeback", composed,
                              {"diagnostic": "Exact synthetic mask writeback, not native blind DiffBIR", "parent_stats": stats}, signature)
                    result = save_pair(row, METHOD, output, stats, signature)
                    print(json.dumps({"id": row["id"], "full_psnr_db": result["full_psnr_db"],
                                      "masked_mse": result["masked_mse"], "seconds": stats["seconds"]}), flush=True)
            except Exception as exc:
                write(OUT / "failures" / f"{row['id']}.json", {"id": row["id"], "method": METHOD,
                      "run_signature": signature, "error": repr(exc), "traceback": traceback.format_exc(), "time": stamp()})
                raise
    finally:
        if backend is not None:
            backend.close()
    print("DiffBIR requested screening samples complete.", flush=True)


if __name__ == "__main__":
    main()
