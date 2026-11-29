"""Paired 2x2 SDXL condition-retention pilot, with independent evaluation.

Only the explicitly selected --method action loads a GPU model. --report is CPU
only. Frozen inputs, model/code signatures and saved output hashes guard resume.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import gc
import hashlib
import html
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
OUT = ROOT / "artifacts/evaluations/condition_retention_pilot_20261017"
MODELS = ROOT / "models/checkpoints/condition_retention_pilot_20261017"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
METHODS = ("base_masked", "base_retained", "lora_masked", "lora_retained")
SEEDS = (42, 817)
GROUPS = ("pilot_holdout", "historical_dev")
BASELINES = ("input", "telea", "resize_only")
PLAN_SHA = "6188431d2b831367c333544ca5e38048b1152f7411b541072eefbb178d2b8018"
PROMPT = "restored old photo, clear, sharp, natural colors, high quality"
METRICS = ("full_mse", "full_psnr_db", "masked_mse", "masked_psnr_db", "full_ssim", "outside_change_mae")
LABELS = {"input": "原始输入", "telea": "Telea · 原尺寸 / 已知mask",
          "resize_only": "仅256缩放 · 原support写回",
          "base_masked": "基础 SDXL · 遮除条件", "base_retained": "基础 SDXL · 保留条件",
          "lora_masked": "A · LoRA / 遮除条件", "lora_retained": "B · LoRA / 保留条件"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda s: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {path}: {s}")))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def rel(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def declared_plan():
    path = OUT / "preregistered_inference_plan.json"
    if sha(path) != PLAN_SHA:
        raise ValueError("Preregistered inference plan changed")
    plan = read(path)
    expected = dict(methods=list(METHODS), groups=list(GROUPS), rows=51, seeds=list(SEEDS),
                    expected_pipeline_predictions=408, long_edge=256, strength=0.4,
                    num_inference_steps=30, guidance_scale=7.5, positive_prompt=PROMPT)
    if any(plan[k] != value for k, value in expected.items()):
        raise ValueError("Implementation constants differ from preregistration")
    if plan["protocol_sha256"] != sha(OUT / "protocol.json"):
        raise ValueError("Plan/protocol mismatch")
    return plan


def freeze_evaluation():
    plan = declared_plan()
    spec = importlib.util.find_spec("diffusers")
    pipeline_file = Path(next(iter(spec.submodule_search_locations))) / "pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py"
    files = [Path(__file__), ROOT / "src/photo_revival/restoration_inputs.py",
             ROOT / "src/photo_revival/spatial_lora.py", pipeline_file]
    config = dict(preregistered_plan_sha256=PLAN_SHA, preregistered_plan=plan,
                  code_sha256={str(p.resolve()): sha(p) for p in files},
                  versions={n: importlib.metadata.version(n) for n in ("torch", "diffusers", "peft", "transformers", "Pillow", "numpy", "scikit-image")},
                  initial_image_sampling="pipeline posterior.sample from full degraded image using per-image seeded generator; identical for all methods",
                  condition_sampling="posterior.mode only for the separate four-channel image-condition branch",
                  baseline_method_ids=list(BASELINES), baseline_seed=None,
                  primary_projection="crop working padding; Lanczos to native dimensions; exact native support writeback")
    wrapped = dict(signature=signature(config), config=config)
    target = OUT / "inference_config.json"
    if target.exists() and read(target) != wrapped:
        raise ValueError("Existing evaluator freeze differs; review before overwriting anything")
    if not target.exists():
        write(target, wrapped)
    print(json.dumps(dict(frozen=wrapped["signature"], preregistered_plan_sha256=PLAN_SHA)), flush=True)
    return wrapped


def verify_evaluation_freeze():
    declared_plan()
    wrapped = read(OUT / "inference_config.json")
    if signature(wrapped["config"]) != wrapped["signature"] or wrapped["config"]["preregistered_plan_sha256"] != PLAN_SHA:
        raise ValueError("Invalid evaluator freeze")
    for path, digest in wrapped["config"]["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Frozen evaluator code changed: {path}")
    for name, version in wrapped["config"]["versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Runtime version changed: {name}")
    return wrapped


def picture(path, mode="RGB"):
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert(mode)


def protocol():
    path = OUT / "protocol.json"
    if sha(path) != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Frozen protocol hash mismatch")
    value = read(path)
    samples = value["samples"]
    if len({s["id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate sample IDs")
    for group, pair_count, source_count in (("train", 126, 42), ("pilot_holdout", 36, 12), ("historical_dev", 15, 5)):
        subset = [s for s in samples if s["group"] == group]
        if len(subset) != pair_count or len({s["content_group"] for s in subset}) != source_count:
            raise ValueError(f"Unexpected {group} counts")
    split_sets = [{s["content_group"] for s in samples if s["group"] == g} for g in ("train", *GROUPS)]
    if any(split_sets[i] & split_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Source overlap across pilot splits")
    evaluation = [s for s in samples if s["group"] in GROUPS]
    for sample in evaluation:
        for role in ("degraded", "clean", "mask"):
            if sha(local(sample[role + "_path"])) != sample[role + "_sha256"]:
                raise ValueError(f"Changed input: {sample['id']} {role}")
    return value, evaluation


def geometry(row):
    """Never open the reference here; generation uses degraded and mask only."""
    import numpy as np
    from photo_revival import restoration_inputs as inputs
    image = picture(local(row["degraded_path"]))
    mask = picture(local(row["mask_path"]), "L")
    if image.size != mask.size or list(image.size) != row["original_size"]:
        raise ValueError("Input geometry changed")
    if not np.isin(np.asarray(mask), [0, 255]).all():
        raise ValueError("Support mask must be binary")
    work, fitted = inputs.prepare_working_image(image, 256)
    support = inputs.mask_to_working(mask, fitted, work.size)
    info = dict(version="aspect_pad_v1", original_size=list(image.size), fitted_size=list(fitted),
                working_size=list(work.size), work_image_pixel_sha256=hashlib.sha256(work.tobytes()).hexdigest(),
                work_mask_pixel_sha256=hashlib.sha256(support.tobytes()).hexdigest(),
                working_mask_fraction=float((np.asarray(support) > 0).mean()),
                native_mask_fraction=float((np.asarray(mask) > 0).mean()),
                unet_mask="nearest, no expansion", time_ids=[work.height, work.width, 0, 0, work.height, work.width])
    return image, mask, work, support, fitted, info


def metrics(clean, result, degraded, mask):
    import numpy as np
    from skimage.metrics import structural_similarity
    c, r, d = [np.asarray(im, dtype=np.float64) for im in (clean, result, degraded)]
    m = np.asarray(mask) > 0
    if c.shape != r.shape or c.shape != d.shape or c.shape[:2] != m.shape or not m.any():
        raise ValueError("Unaligned score inputs or empty mask")
    if not np.isfinite(r).all():
        raise ValueError("Nonfinite output")
    mse, masked = float(((r - c)**2).mean()), float(((r - c)**2)[m].mean())
    psnr = lambda x: None if x == 0 else 10 * math.log10(255**2 / x)
    return dict(full_mse=mse, full_psnr_db=psnr(mse), masked_mse=masked, masked_psnr_db=psnr(masked),
                full_ssim=float(structural_similarity(c, r, data_range=255, channel_axis=2)),
                outside_change_mae=float(abs(r - d)[~m].mean()) if (~m).any() else None,
                mask_fraction=float(m.mean()), damaged_pixels=int(m.sum()), outside_pixels=int((~m).sum()))


def folder(row, method, seed):
    suffix = method if seed is None else f"{method}__seed{seed}"
    return OUT / "predictions" / row["group"] / row["id"] / suffix


def saved_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return dict(path=rel(path), sha256=sha(path), size=list(image.size))


def check_record(path, expected_signature=None):
    record = read(path)
    if expected_signature is not None and record["inference_signature"] != expected_signature:
        raise ValueError(f"Refusing stale output: {path}")
    for image in record["outputs"].values():
        if sha(local(image["path"])) != image["sha256"]:
            raise ValueError(f"Saved image hash mismatch: {image['path']}")
    return record


def baselines(rows):
    import cv2
    import numpy as np
    from PIL import Image
    from photo_revival import restoration_inputs as inputs
    for row in rows:
        degraded, support = picture(local(row["degraded_path"])), picture(local(row["mask_path"]), "L")
        clean = picture(local(row["clean_path"]))
        for method in BASELINES:
            config = dict(protocol_sha256=sha(OUT / "protocol.json"), method=method, row=row,
                          radius=3, code_sha256=sha(Path(__file__)), opencv=cv2.__version__)
            rsig = signature(config)
            directory = folder(row, method, None)
            if (directory / "record.json").exists():
                check_record(directory / "record.json", rsig)
                continue
            started = time.perf_counter()
            if method == "input":
                image = degraded
            elif method == "telea":
                image = Image.fromarray(cv2.inpaint(np.asarray(degraded), np.asarray(support), 3, cv2.INPAINT_TELEA))
            else:
                working, fitted = inputs.prepare_working_image(degraded, 256)
                projected = inputs.to_original(working, fitted, degraded.size)
                image = inputs.composite_writeback(projected, degraded, support)
            output = saved_image(directory / "writeback.png", image)
            score = metrics(clean, image, degraded, support)
            write(directory / "record.json", dict(id=row["id"], source_id=row["source_id"],
                  content_group=row["content_group"], group=row["group"], level=row["level"], method=method, seed=None,
                  inference_signature=rsig, outputs={"writeback": output}, primary_metrics=score,
                  stats={"seconds": time.perf_counter() - started}, config=config))


def build_config(method):
    from diffusers import StableDiffusionXLInpaintPipeline
    eval_freeze = verify_evaluation_freeze()
    frozen = read(OUT / "training_freeze.json")
    if signature(frozen["config"]) != frozen["signature"] or frozen["config"]["protocol_sha256"] != sha(OUT / "protocol.json"):
        raise ValueError("Training freeze mismatch")
    audit = read(OUT / "training_pair_audit.json")
    if audit["status"] != "passed" or audit.get("smoke") or audit["training_freeze_signature"] != frozen["signature"]:
        raise ValueError("Successful final paired training audit is required")
    if audit["matched_microsteps"] != 600:
        raise ValueError("Evaluation requires final150-update training, not smoke")
    for arm in ("masked", "retained"):
        summary = read(OUT / arm / "training_summary.json")
        prompt_record = read(OUT / arm / "prompt_record.json")
        if summary["status"] != "complete" or summary["training_freeze_signature"] != frozen["signature"]:
            raise ValueError(f"Incomplete or mismatched training: {arm}")
        if summary["initial_adapter"] == summary["final_adapter"]:
            raise ValueError(f"Unchanged training adapter: {arm}")
        if sha(MODELS / arm / "final/adapter_model.safetensors") != summary["adapter_sha256"]:
            raise ValueError(f"Adapter differs from final training record: {arm}")
        if sha(OUT / "prompt.pt") != prompt_record["file_sha256"] or prompt_record["prompt"] != PROMPT:
            raise ValueError(f"Training prompt asset mismatch: {arm}")
    assets = {}
    for name, metadata in frozen["config"]["base_assets"].items():
        if "/text_encoder" in name or "/tokenizer" in name:
            continue
        if sha(local(name)) != metadata["sha256"]:
            raise ValueError(f"Changed base asset: {name}")
        assets[name] = metadata
    arm = method.split("_", 1)[1]
    if method.startswith("lora_"):
        for filename in ("adapter_model.safetensors", "adapter_config.json", "restoration_preprocessing.json", "condition_retention.json"):
            path = MODELS / arm / "final" / filename
            assets[rel(path)] = {"sha256": sha(path), "bytes": path.stat().st_size}
    prompt = OUT / "prompt.pt"
    code = [Path(__file__), ROOT / "src/photo_revival/restoration_inputs.py",
            ROOT / "src/photo_revival/spatial_lora.py", Path(inspect.getsourcefile(StableDiffusionXLInpaintPipeline))]
    return dict(method=method, condition=arm, protocol_sha256=sha(OUT / "protocol.json"),
                evaluator_freeze_signature=eval_freeze["signature"], preregistered_plan_sha256=PLAN_SHA,
                training_freeze_signature=frozen["signature"], training_pair_audit_sha256=sha(OUT / "training_pair_audit.json"),
                assets=assets, prompt_sha256=sha(prompt), prompt=PROMPT, negative_condition="zeros; SDXL force_zeros_for_empty_prompt=True",
                strength=0.4, planned_steps=30, expected_actual_steps=12, cfg=7.5, seeds=list(SEEDS),
                scheduler="base checkpoint scheduler unchanged", working_long_side=256, geometry="aspect_pad_v1",
                mask="original support; nearest latent mask; no expansion", time_ids="[workH,workW,0,0,workH,workW] for both CFG branches",
                condition_sampling="fp32 VAE posterior.mode() * scaling_factor; then fp16, duplicated by pipeline for CFG",
                initial_image_sampling="pipeline VAE posterior.sample(generator), followed by diffusion noise from same per-image seed",
                training_sampling="posterior mean+std*explicit shared epsilon; differs from common inference condition mode",
                primary_output="raw working image projected to native size, then exact original-support binary writeback",
                raw_output="working and native images saved separately; raw metrics are diagnostic",
                code_sha256={str(p): sha(p) for p in code},
                versions={n: importlib.metadata.version(n) for n in ("torch", "diffusers", "peft", "transformers", "Pillow", "numpy", "scikit-image")})


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def load_pipeline(method):
    import torch
    from diffusers import UNet2DConditionModel, StableDiffusionXLInpaintPipeline
    unet = UNet2DConditionModel.from_pretrained(str(BASE / "unet"), torch_dtype=torch.float16,
            variant="fp16", local_files_only=True, use_safetensors=True)
    if method.startswith("lora_"):
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        unet = PeftModel.from_pretrained(unet, str(MODELS / method.split("_", 1)[1] / "final"),
                                         local_files_only=True, is_trainable=False)
        if "default" not in unet.active_adapters:
            raise ValueError("Loaded LoRA adapter is not active")
        active_layers = 0
        for layer in unet.modules():
            if hasattr(layer, "lora_A") and "default" in layer.lora_A:
                if layer.disable_adapters or float(layer.scaling["default"]) != 1.0:
                    raise ValueError("LoRA is disabled or has unexpected alpha/r scale")
                active_layers += 1
        if not active_layers:
            raise ValueError("No active LoRA layers found")
        saved = load_file(str(MODELS / method.split("_", 1)[1] / "final/adapter_model.safetensors"), device="cpu")
        loaded = get_peft_model_state_dict(unet)
        if set(saved) != set(loaded):
            raise ValueError("Loaded adapter keys do not match saved weights")
        for name in saved:
            value = loaded[name].detach().cpu()
            if not torch.equal(value, saved[name].to(value.dtype)):
                raise ValueError(f"Loaded adapter value differs: {name}")
    if unet.config.in_channels != 9:
        raise ValueError("Pilot requires the 9-channel inpainting UNet")
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(str(BASE), unet=unet, text_encoder=None,
            text_encoder_2=None, tokenizer=None, tokenizer_2=None, torch_dtype=torch.float16,
            variant="fp16", local_files_only=True, use_safetensors=True, add_watermarker=False)
    if not pipe.config.force_zeros_for_empty_prompt:
        raise ValueError("Empty-prompt design differs from base model config")
    pipe.unet.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    prompt = torch.load(OUT / "prompt.pt", map_location="cpu", weights_only=True)
    embeddings = {k: prompt[k].to(dtype=torch.float16) for k in ("prompt_embeds", "pooled_prompt_embeds")}
    embeddings.update(negative_prompt_embeds=torch.zeros_like(embeddings["prompt_embeds"]),
                      negative_pooled_prompt_embeds=torch.zeros_like(embeddings["pooled_prompt_embeds"]))
    return pipe, embeddings


def infer(method, selected_seeds, limit):
    import numpy as np
    import torch
    from photo_revival import restoration_inputs as inputs
    _, rows = protocol()
    config = build_config(method)
    csig = signature(config)
    freeze_path = OUT / "evaluation_configs" / (method + ".json")
    if freeze_path.exists():
        frozen = read(freeze_path)
        if frozen != {"signature": csig, "config": config}:
            raise ValueError("Evaluation settings/code/assets changed; refusing mixed resume")
    else:
        write(freeze_path, {"signature": csig, "config": config})
    selected = rows if limit is None else rows[:limit]
    baselines(rows)
    pending, reused = [], []
    for row in selected:
        for seed in selected_seeds:
            rsig = signature(dict(config_signature=csig, row=row, seed=seed))
            directory = folder(row, method, seed)
            if (directory / "record.json").exists():
                check_record(directory / "record.json", rsig)
                reused.append(f"{row['id']}:{seed}")
            else:
                if directory.exists() and any(directory.iterdir()):
                    raise ValueError(f"Incomplete output directory requires review: {directory}")
                pending.append((row, seed, rsig))
    run = dict(method=method, seeds=list(selected_seeds), status="running", started_at=stamp(),
               config_signature=csig, completed=[], reused=reused, planned=len(pending), limited=limit is not None)
    run_path = OUT / "executions" / f"{method}__{'_'.join(map(str, selected_seeds))}.json"
    write(run_path, run)
    pipe = None
    try:
        if pending:
            if not torch.cuda.is_available():
                raise RuntimeError("Root must run this explicit GPU inference action")
            torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            pipe, embeddings = load_pipeline(method)
        for row, seed, rsig in pending:
            original, support, work, work_support, fitted, geom = geometry(row)
            steps, decodes, checks, latent_start = [], [], [], {}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                condition_image = inputs.image_tensor(work, "cuda")
                mask = inputs.mask_tensor(work_support, "cuda")
                if method.endswith("_masked"):
                    condition_image = condition_image * (mask < 0.5)
                pipe.vae.to(dtype=torch.float32)
                condition = pipe.vae.encode(condition_image.float()).latent_dist.mode()
                condition = (condition * pipe.vae.config.scaling_factor).to(dtype=torch.float16)
                if not torch.isfinite(condition).all():
                    raise RuntimeError("Nonfinite condition latent")
                condition_hash = tensor_sha(condition)
                pipe.vae.to(dtype=torch.float16)
                expected_mask = torch.nn.functional.interpolate(mask, size=condition.shape[-2:], mode="nearest").half()
                expected_time = torch.tensor([geom["time_ids"]] * 2, device="cuda", dtype=torch.float16)

                def before_unet(_module, args, kwargs):
                    sample = args[0] if args else kwargs["sample"]
                    if sample.shape[0] != 2 or sample.shape[1] != 9:
                        raise RuntimeError("Wrong CFG batch or UNet channels")
                    if not torch.equal(sample[:, 4:5], expected_mask.repeat(2, 1, 1, 1)):
                        raise RuntimeError("UNet mask differs from nearest original support")
                    if not torch.equal(sample[:, 5:9], condition.repeat(2, 1, 1, 1)):
                        raise RuntimeError("Condition was remasked, resampled, or wrongly duplicated")
                    if not torch.equal(kwargs["added_cond_kwargs"]["time_ids"], expected_time):
                        raise RuntimeError("SDXL time IDs differ from training geometry")
                    checks.append(True)

                def decoded(_module, _args, output):
                    if not torch.isfinite(output).all():
                        raise RuntimeError("Nonfinite decoded image before clamp")
                    decodes.append(True)

                def callback(_pipe, index, timestep, values):
                    if not torch.isfinite(values["latents"]).all():
                        raise RuntimeError("Nonfinite diffusion latent")
                    steps.append(int(index))
                    return {}

                original_prepare = pipe.prepare_latents

                def prepare_with_audit(*args, **kwargs):
                    result = original_prepare(*args, **kwargs)
                    latent_start.update(initial_noisy_latent_sha256=tensor_sha(result[0]),
                                        diffusion_noise_sha256=tensor_sha(result[1]))
                    return result

                pipe.prepare_latents = prepare_with_audit
                handle = pipe.unet.register_forward_pre_hook(before_unet, with_kwargs=True)
                decode_handle = pipe.vae.decoder.register_forward_hook(decoded)
                try:
                    raw = pipe(image=work, mask_image=work_support, masked_image_latents=condition,
                               height=work.height, width=work.width, strength=0.4, num_inference_steps=30,
                               guidance_scale=7.5, original_size=(work.height, work.width),
                               target_size=(work.height, work.width), crops_coords_top_left=(0, 0),
                               negative_original_size=(work.height, work.width), negative_target_size=(work.height, work.width),
                               negative_crops_coords_top_left=(0, 0),
                               generator=torch.Generator("cuda").manual_seed(seed), callback_on_step_end=callback,
                               **embeddings).images[0].convert("RGB")
                finally:
                    handle.remove()
                    decode_handle.remove()
                    pipe.prepare_latents = original_prepare
            if len(steps) != 12 or len(checks) != 12 or not decodes:
                raise RuntimeError(f"Unexpected forward counts: {len(steps)}, {len(checks)}, {len(decodes)}")
            raw_native = inputs.to_original(raw, fitted, original.size)
            writeback = inputs.composite_writeback(raw_native, original, support)
            outside = np.asarray(support) == 0
            if not np.array_equal(np.asarray(writeback)[outside], np.asarray(original)[outside]):
                raise RuntimeError("Writeback changed an outside-support pixel")
            torch.cuda.synchronize()
            stats = dict(seconds=time.perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(), actual_steps=len(steps),
                         unet_condition_checks=len(checks), finite_decodes=len(decodes), geometry=geom,
                         condition_latent_sha256=condition_hash, **latent_start)
            # References are opened only after inference; never used as model input.
            clean = picture(local(row["clean_path"]))
            directory = folder(row, method, seed)
            outputs = {name: saved_image(directory / (name + ".png"), image)
                       for name, image in (("raw_working", raw), ("raw_native", raw_native), ("writeback", writeback))}
            write(directory / "record.json", dict(id=row["id"], source_id=row["source_id"], content_group=row["content_group"],
                  group=row["group"], level=row["level"], method=method, seed=seed, inference_signature=rsig,
                  config_signature=csig, outputs=outputs, primary_metrics=metrics(clean, writeback, original, support),
                  raw_metrics=metrics(clean, raw_native, original, support), stats=stats))
            run["completed"].append(f"{row['id']}:{seed}")
            write(run_path, run)
            print(json.dumps(dict(method=method, id=row["id"], seed=seed, **stats), ensure_ascii=False), flush=True)
        run["status"] = "complete_selected_scope"
    except Exception as error:
        run.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        run["finished_at"] = stamp()
        write(run_path, run)
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def source_aggregate(records, score_key):
    grouped = defaultdict(list)
    for record in records:
        if score_key in record:
            grouped[(record["group"], record["content_group"], record["method"])].append(record)
    result = []
    for (group, source, method), members in sorted(grouped.items()):
        expected = 3 if method in BASELINES else 6
        if len(members) != expected:
            continue
        keys = {(r["id"], r["seed"]) for r in members}
        if len(keys) != expected or len({r["level"] for r in members}) != 3:
            raise ValueError("Repeated or missing source-level observations")
        values = dict(group=group, content_group=source, method=method, observations=expected)
        for key in METRICS:
            valid = [r[score_key][key] for r in members if r[score_key][key] is not None]
            values[key] = sum(valid) / len(valid) if valid else None
        result.append(values)
    return result


def contrasts(source_rows):
    import numpy as np
    by = {(r["group"], r["content_group"], r["method"]): r for r in source_rows}
    result = []
    for group in GROUPS:
        for a, b in (("lora_masked", "lora_retained"), ("base_masked", "base_retained"),
                     ("input", "lora_retained"), ("telea", "lora_retained"),
                     ("resize_only", "lora_retained"),
                     ("base_masked", "lora_masked"), ("base_retained", "lora_retained")):
            sources = sorted({s for g, s, m in by if g == group and (group, s, a) in by and (group, s, b) in by})
            if not sources:
                continue
            deltas = np.asarray([by[(group, s, b)]["masked_mse"] - by[(group, s, a)]["masked_mse"] for s in sources])
            rng = np.random.default_rng(20261017)
            distribution = deltas[rng.integers(0, len(deltas), size=(5000, len(deltas)))].mean(axis=1)
            result.append(dict(group=group, baseline=a, candidate=b, n_sources=len(sources),
                               candidate_wins=int((deltas < 0).sum()), candidate_minus_baseline_masked_mse=float(deltas.mean()),
                               bootstrap95=[float(x) for x in np.quantile(distribution, [0.025, 0.975])],
                               unit="source mean of 3 severity levels and 2 seeds; deterministic baselines averaged over 3 levels",
                               bootstrap_replicates=5000, bootstrap_seed=20261017))
        sources = sorted({s for g, s, m in by if g == group and all((group, s, arm) in by for arm in METHODS)})
        if sources:
            effects = np.asarray([(by[(group, s, "lora_retained")]["masked_mse"] - by[(group, s, "base_retained")]["masked_mse"])
                                  - (by[(group, s, "lora_masked")]["masked_mse"] - by[(group, s, "base_masked")]["masked_mse"]) for s in sources])
            rng = np.random.default_rng(20261017)
            draws = effects[rng.integers(0, len(effects), (5000, len(effects)))].mean(axis=1)
            result.append(dict(group=group, contrast="LoRA-by-condition interaction: (lora_retained-base_retained)-(lora_masked-base_masked)",
                               n_sources=len(sources), mean=float(effects.mean()), bootstrap95=np.quantile(draws, [.025, .975]).tolist()))
    return result


def report(require_complete=False):
    verify_evaluation_freeze()
    _, samples = protocol()
    records, missing = [], []
    for sample in samples:
        for method, seeds in [*[(m, [None]) for m in BASELINES], *[(m, SEEDS) for m in METHODS]]:
            for seed in seeds:
                path = folder(sample, method, seed) / "record.json"
                if path.exists():
                    r = check_record(path)
                    if (r["id"], r["group"], r["method"], r["seed"], r["content_group"]) != (sample["id"], sample["group"], method, seed, sample["content_group"]):
                        raise ValueError("Result identity mismatch")
                    if method in METHODS:
                        freeze = read(OUT / "evaluation_configs" / (method + ".json"))
                        if signature(freeze["config"]) != freeze["signature"] or r["config_signature"] != freeze["signature"]:
                            raise ValueError("Result/config signature mismatch")
                        expected = signature(dict(config_signature=freeze["signature"], row=sample, seed=seed))
                        if r["inference_signature"] != expected:
                            raise ValueError("Stale row signature")
                    records.append(r)
                else:
                    missing.append(dict(id=sample["id"], method=method, seed=seed))
    # All model arms must receive identical initialization for each image/seed.
    lookup = {(r["id"], r["method"], r["seed"]): r for r in records}
    paired_checks = 0
    for row in samples:
        for seed in SEEDS:
            items = [lookup.get((row["id"], m, seed)) for m in METHODS]
            if not all(items):
                continue
            for key in ("initial_noisy_latent_sha256", "diffusion_noise_sha256"):
                if len({r["stats"][key] for r in items}) != 1:
                    raise ValueError(f"Unpaired initialization: {row['id']} {seed} {key}")
            for condition in ("masked", "retained"):
                if lookup[(row["id"], "base_" + condition, seed)]["stats"]["condition_latent_sha256"] != lookup[(row["id"], "lora_" + condition, seed)]["stats"]["condition_latent_sha256"]:
                    raise ValueError("Base/LoRA conditions differ beyond adapter")
            paired_checks += 1
    primary_sources = source_aggregate(records, "primary_metrics")
    raw_sources = source_aggregate(records, "raw_metrics")
    grouped = defaultdict(list)
    for kind, source_rows in (("writeback_primary", primary_sources), ("raw_diagnostic", raw_sources)):
        for row in source_rows:
            grouped[(kind, row["group"], row["method"])].append(row)
    means = []
    for (kind, group, method), rows in grouped.items():
        values = {key: [r[key] for r in rows if r[key] is not None] for key in METRICS}
        means.append(dict(output=kind, group=group, method=method, n_sources=len(rows),
                          **{k: sum(v) / len(v) if v else None for k, v in values.items()}))
    contrast = contrasts(primary_sources)
    get_mean = lambda method, metric: next((r[metric] for r in means if r["group"] == "pilot_holdout" and r["method"] == method and r["output"] == "writeback_primary"), None)
    main = next((r for r in contrast if r.get("baseline") == "lora_masked" and r.get("candidate") == "lora_retained" and r["group"] == "pilot_holdout"), None)
    gate = None
    if not missing and main:
        gate = dict(status="pass" if main["candidate_minus_baseline_masked_mse"] < 0 and main["candidate_wins"] >= 7
                    and get_mean("lora_retained", "masked_mse") <= get_mean("input", "masked_mse")
                    and get_mean("lora_retained", "full_mse") <= get_mean("input", "full_mse") else "not_passed",
                    rule="B<A source mean masked MSE, B wins at least7/12 sources, B masked/full MSE no worse than input; exploration gate, not statistical proof")
    input_comparisons = []
    for group in GROUPS:
        gm = {r["method"]: r for r in means if r["group"] == group and r["output"] == "writeback_primary"}
        if all(m in gm for m in (*METHODS, "input")):
            input_comparisons.append(dict(group=group,
                input_masked_mse_lower_than_all_four=all(gm["input"]["masked_mse"] < gm[m]["masked_mse"] for m in METHODS),
                input_full_mse_lower_than_all_four=all(gm["input"]["full_mse"] < gm[m]["full_mse"] for m in METHODS)))
    runtime = []
    for method in METHODS:
        stats = [r["stats"] for r in records if r["method"] == method]
        if stats:
            runtime.append(dict(method=method, n=len(stats), mean_seconds=sum(s["seconds"] for s in stats) / len(stats),
                                min_seconds=min(s["seconds"] for s in stats), max_seconds=max(s["seconds"] for s in stats),
                                peak_allocated_bytes=max(s["peak_allocated_bytes"] for s in stats),
                                peak_reserved_bytes=max(s["peak_reserved_bytes"] for s in stats)))
    summary = dict(at=stamp(), complete=not missing, expected_model_generations=408, observed_model_generations=sum(r["method"] in METHODS for r in records),
                   missing=missing, protocol_sha256=sha(OUT / "protocol.json"), paired_initialization_checks=paired_checks,
                   primary_output="native exact-support writeback", means=means, source_metrics=primary_sources,
                   raw_source_metrics=raw_sources, contrasts=contrast, gate=gate, input_comparisons=input_comparisons,
                   runtime=runtime, visual_review_preselection=declared_plan()["visual_review_preselection"],
                   limits=["Holdout is excluded only from this pilot's42-source training; historical inspection/prior experiments prevent claiming a fresh blind dataset.",
                           "Historical_dev is reported separately and must not choose the checkpoint or hyperparameters.",
                           "Bootstrap resamples12/5 source means;3 levels and2 seeds are correlated observations, not36/30 independent sources.",
                           "Inference condition posterior.mode differs from training posterior.sample, equally for both arms; no CFG during training, CFG7.5 during inference.",
                           "Both arms receive the full degraded image through shared strength0.4 initialization; the factor is continued evidence in the extra four-channel condition branch.",
                           "Support writeback forces outside MAE to zero; learned preservation must be judged in raw diagnostics.",
                           "Synthetic target sources can retain grain and old defects; no real-photo efficacy conclusion."])
    write(OUT / "evaluation_records.json", records)
    write(OUT / "evaluation_summary.json", summary)
    render(samples, lookup, summary)
    print(json.dumps(dict(complete=summary["complete"], model_generations=summary["observed_model_generations"], missing=len(missing), gate=gate), ensure_ascii=False))
    if require_complete and missing:
        raise SystemExit(2)


def render(samples, lookup, summary):
    def link(path):
        return html.escape(quote(os.path.relpath(path, OUT).replace("\\", "/"), safe="/"), quote=True)
    def fmt(x):
        return "—" if x is None else f"{x:.3f}"
    body = ['<h1>SDXL 条件保留：两臂 LoRA 机制试验</h1>',
            '<p class="note">' + ('完整408次模型评测' if summary["complete"] else '尚未完整：不得据部分来源均值下结论') + '</p>',
            '<p>A 的额外4通道条件分支将掩码内破损输入置零后编码；B 在该条件分支保留完整破损输入。'
            '两臂都通过strength0.4的共享初始latent获取整张破损图，因此不是“完全看不到原图”和“能看到原图”的比较。其余训练预算、初始化、配对随机量相同。'
            '另报各条件的无LoRA基础模型诊断。评测固定256长边、strength0.4、30计划步/12实际步、CFG7.5、seed42和817。</p>',
            '<p>主表是原尺寸、原support写回结果；区域外零误差由合成操作保证。raw整图结果单列，不能混在主表。'
            '每来源先平均3档×2种子，再对来源同权；输入、Telea和仅缩放各运行一次，不把确定性结果当两次独立试验。</p>']
    for item in summary["input_comparisons"]:
        if item["input_masked_mse_lower_than_all_four"] and item["input_full_mse_lower_than_all_four"]:
            body.append('<p class="note">' + html.escape(item["group"]) + '：不处理的原输入在平均损伤区MSE和整图MSE均优于四个模型臂。模型间相对改善不代表已经优于不修复。</p>')
    for group, title in (("pilot_holdout", "本轮留出 · 12个来源"), ("historical_dev", "历史开发集 · 5个来源")):
        body.append('<h2>' + title + '</h2>')
        for kind, title2 in (("writeback_primary", "原support写回 · 主结果"), ("raw_diagnostic", "原始整图 · 正常内容改写诊断")):
            body.append('<details' + (' open' if kind == 'writeback_primary' else '') + '><summary>' + title2 + '</summary><table><tr><th>方法</th><th>来源数</th><th>PSNR↑</th><th>损伤区MSE↓</th><th>SSIM↑</th><th>外部MAE↓</th></tr>')
            for method in (*BASELINES, *METHODS):
                r = next((r for r in summary["means"] if r["group"] == group and r["output"] == kind and r["method"] == method), None)
                if r:
                    body.append('<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in
                        (LABELS[method], r["n_sources"], fmt(r["full_psnr_db"]), fmt(r["masked_mse"]), fmt(r["full_ssim"]), fmt(r["outside_change_mae"]))) + '</tr>')
            body.append('</table></details>')
        body.append('<table><tr><th>配对比较（候选−参照）</th><th>来源数</th><th>胜率</th><th>损伤区MSE差</th><th>探索性95% bootstrap区间</th></tr>')
        for r in summary["contrasts"]:
            if r["group"] != group:
                continue
            name = LABELS[r["candidate"]] + ' − ' + LABELS[r["baseline"]] if "candidate" in r else 'LoRA×条件交互项'
            mean = r.get("candidate_minus_baseline_masked_mse", r.get("mean"))
            wins = f'{r["candidate_wins"]}/{r["n_sources"]}' if "candidate_wins" in r else '—'
            body.append('<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in
                (name, r["n_sources"], wins, fmt(mean), f'[{fmt(r["bootstrap95"][0])}, {fmt(r["bootstrap95"][1])}]')) + '</tr>')
        body.append('</table>')
    body.append('<p>预声明方向门槛：' + html.escape(str(summary["gate"])) + '</p><ul>' + ''.join('<li>' + html.escape(s) + '</li>' for s in summary["limits"]) + '</ul>')
    body.append('<p>预先固定人工查看：pilot_holdout 中 lrp_img47、lrp_img196、lrp_img90，各浅/中/深档，seed42；选择在输出产生前确定。</p>')
    body.append('<label>来源 <select id="sourceFilter"><option value="">全部</option>' + ''.join(
        '<option>' + html.escape(s) + '</option>' for s in sorted({r["source_id"] for r in samples})) + '</select></label> '
        '<label>程度 <select id="levelFilter"><option value="">全部</option><option>light</option><option>medium</option><option>heavy</option></select></label>')
    for row in samples:
        body.append('<article data-source="' + html.escape(row["source_id"], quote=True) + '" data-level="' + html.escape(row["level"], quote=True) + '"><h2>' + html.escape(row["id"] + ' · ' + row["group"]) + '</h2><div class="gallery">')
        images = [('参考源图', local(row['clean_path'])), ('破损输入', local(row['degraded_path']))]
        images += [(LABELS[m] + f' · seed{s}', local(lookup[(row['id'], m, s)]['outputs']['writeback']['path']))
                   for m in ("telea", "resize_only", *METHODS) for s in ([None] if m in BASELINES else SEEDS) if (row['id'], m, s) in lookup]
        for title, path in images:
            body.append(f'<figure><a href="{link(path)}"><img loading="lazy" src="{link(path)}"></a><figcaption>{html.escape(title)}</figcaption></figure>')
        body.append('</div><details><summary>逐图raw及指标记录</summary>')
        for method in METHODS:
            for seed in SEEDS:
                record = lookup.get((row["id"], method, seed))
                if record:
                    body.append('<p>' + html.escape(LABELS[method] + f' / seed{seed}') + '：' + ' · '.join(
                        f'<a href="{link(local(output["path"]))}">{html.escape(name)}</a>' for name, output in record['outputs'].items())
                        + f' · <a href="{link(folder(row, method, seed) / "record.json")}">逐图指标</a></p>')
        body.append('</details></article>')
    body.append('<p><a href="protocol.json">预声明协议</a> · <a href="evaluation_summary.json">来源汇总/区间</a> · <a href="evaluation_records.json">全部逐图记录</a></p>')
    body.append('<script>const sf=document.getElementById("sourceFilter"),lf=document.getElementById("levelFilter");function filter(){document.querySelectorAll("article[data-source]").forEach(e=>{e.hidden=(sf.value&&e.dataset.source!==sf.value)||(lf.value&&e.dataset.level!==lf.value);});}sf.addEventListener("change",filter);lf.addEventListener("change",filter);</script>')
    css = 'body{max-width:1500px;margin:32px auto;padding:0 24px;font:15px/1.65 system-ui,"Microsoft YaHei";background:#f3f5f8;color:#203040}table{border-collapse:collapse;width:100%;background:white}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}article{background:white;padding:20px;margin:24px 0}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}figure{margin:0}img{width:100%;height:220px;object-fit:contain;background:#eee}.note{padding:16px;background:#fff1c9}details{margin:16px 0}a{color:#0865a0}'
    (OUT / "index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>条件保留机制试验</title><style>' + css + '</style>' + ''.join(body) + '</html>', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--method", choices=METHODS)
    action.add_argument("--report", action="store_true")
    action.add_argument("--freeze", action="store_true", help="Bind preregistered numeric plan to the completed evaluator source")
    action.add_argument("--baselines", action="store_true", help="CPU-only input, Telea3 and256 resize-only references")
    action.add_argument("--check-imports", action="store_true", help="Import dependencies without loading weights or initializing CUDA")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Omit to run both preregistered seeds")
    parser.add_argument("--limit", type=int, help="Smoke scope only, never determines quality-based sample/seed selection")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 51:
        parser.error("limit must be1..51")
    if args.check_imports:
        import torch
        import cv2
        import numpy
        import PIL
        import peft
        from diffusers import StableDiffusionXLInpaintPipeline
        from skimage.metrics import structural_similarity
        print(json.dumps(dict(imports="passed", cuda_initialized=torch.cuda.is_initialized(),
                              methods=list(METHODS), baselines=list(BASELINES))), flush=True)
    elif args.freeze:
        freeze_evaluation()
    elif args.baselines:
        verify_evaluation_freeze()
        _, rows = protocol()
        baselines(rows)
        print(json.dumps(dict(baseline_records=len(rows) * len(BASELINES), gpu_used=False)), flush=True)
    elif args.report:
        report(args.require_complete)
    else:
        infer(args.method, [args.seed] if args.seed is not None else SEEDS, args.limit)


if __name__ == "__main__":
    main()
