"""Frozen evaluation of the old LoRA and two matched continuation arms.

Inference deliberately uses the original TwoStageRestorationPipeline.run path.
Only --method loads models; --freeze, --baselines and --report are CPU actions.
The observed v3 development set is not a new independent test set.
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
OUT = ROOT / "artifacts/evaluations/reconstruction_lora_pilot_20261017"
MODELS = ROOT / "models/checkpoints/reconstruction_lora_pilot_20261017"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
OLD = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
METHODS = ("old", "noise", "reconstruction")
REFERENCES = ("input", "telea")
SEEDS = (42, 817)
PROMPT = "restored old photo, repaired, clean, no scratches"
SCORES = ("full_mse", "full_psnr_db", "masked_mse", "masked_psnr_db", "full_ssim", "outside_change_mae")
LABELS = {"input": "未修复输入", "telea": "Telea · 原尺寸半径3", "old": "旧429步 LoRA",
          "noise": "A · 继续噪声训练", "reconstruction": "B · 增加重建监督"}
SETTINGS = dict(target_size=256, stage1_strength=0.4, stage2_strength=0.0,
                num_inference_steps=10, actual_steps=4, guidance_scale=7.5,
                use_swinir=False, blend_factor=1.0, mode="restore", prompt_stage1=PROMPT)
LIMITS = [
    "已反复观察的v3开发集：36对、12个照片来源；不是本轮v4条件保留数据，也不是封存测试。",
    "已知合成破损掩码、单个训练种子；两个推理种子不能代替训练随机性或真实照片验证。",
    "沿用旧训练square/maxpool和旧推理aspect-pad/nearest的区别，本轮没有声称修复该不一致。",
    "沿用旧推理提示词，区别于旧训练提示词；三组共用，未进行提示词调优。",
    "10个计划步在strength0.4下实际调用UNet四次；不是10次实际去噪。",
    "主结果使用原管线的工作图合成再原图写回；掩码外不变由合成保证，不是学习到的保护能力。",
    "raw_native仅用于诊断生成器的额外改动；不参与主效果门槛。",
]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def protocol():
    path = OUT / "protocol.json"
    if sha(path) != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol hash mismatch")
    value = read(path)
    samples = value["samples"]
    if isinstance(samples, dict):
        samples = [dict(row, group=group) for group, rows in samples.items() for row in rows]
    train = [row for row in samples if row["group"] == "train"]
    dev = [row for row in samples if row["group"] == "dev"]
    if len(train) != 1713 or len(dev) != 36 or len({r["source_id"] for r in dev}) != 12:
        raise ValueError("Expected1713 training pairs and36 development pairs from12 sources")
    if {r["source_id"] for r in train} & {r["source_id"] for r in dev}:
        raise ValueError("Train/development source overlap")
    if len({r["id"] for r in samples}) != len(samples):
        raise ValueError("Repeated sample identity")
    for source in {r["source_id"] for r in dev}:
        if {r["level"] for r in dev if r["source_id"] == source} != {"light", "medium", "heavy"}:
            raise ValueError("Each development source requires all3 levels")
    evaluation = value.get("evaluation", {})
    if evaluation.get("methods", list(METHODS)) != list(METHODS) or evaluation.get("seeds", list(SEEDS)) != list(SEEDS):
        raise ValueError("Protocol methods or inference seeds differ")
    expected = dict(target_size=256, strength=0.4, num_inference_steps=10, actual_denoising_steps=4,
                    guidance_scale=7.5, prompt=PROMPT, use_swinir=False, stage2_strength=0.0, blend_factor=1.0,
                    generation_mask_expansion=0, telea_radius=3, inference_count=216, reference_count=72)
    if any(evaluation.get(key) != expected_value for key, expected_value in expected.items()):
        raise ValueError("Inference constants differ from the preregistered protocol")
    old_split = read(OLD.parent / "split_sample_ids.json")
    if {r["id"] for r in dev} & set(old_split["train"]):
        raise ValueError("Development image occurred in the old429 checkpoint training")
    return value, train, dev


def check_sample(row):
    for role in ("clean", "degraded", "mask"):
        if sha(local(row[role + "_path"])) != row[role + "_sha256"]:
            raise ValueError(f"Changed frozen input {row['id']} {role}")


def dependency_files():
    files = [Path(__file__), ROOT / "src/photo_revival/two_stage_restoration.py",
             ROOT / "src/photo_revival/restoration_inputs.py", ROOT / "src/photo_revival/spatial_lora.py"]
    package = Path(next(iter(importlib.util.find_spec("diffusers").submodule_search_locations)))
    files += [package / "pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py",
              package / "schedulers/scheduling_euler_discrete.py", package / "image_processor.py"]
    return files


def base_files():
    files = [BASE / "model_index.json", BASE / "scheduler/scheduler_config.json"]
    for component in ("unet", "vae", "text_encoder", "text_encoder_2"):
        files.append(BASE / component / "config.json")
        weights = sorted((BASE / component).glob("*.fp16.safetensors"))
        if not weights:
            raise ValueError(f"Missing frozen FP16 component: {component}")
        files += weights
    for component in ("tokenizer", "tokenizer_2"):
        files += sorted(p for p in (BASE / component).iterdir() if p.is_file())
    return files


def freeze_evaluation():
    p, train, dev = protocol()
    for row in [train[0], *dev]:
        check_sample(row)
    config = dict(protocol_sha256=sha(OUT / "protocol.json"), methods=list(METHODS), seeds=list(SEEDS),
                  settings=SETTINGS, expected_generations=216, expected_references=72,
                  bootstrap_replicates=10000, bootstrap_seed=20261017,
                  code_sha256={str(path.resolve()): sha(path) for path in dependency_files()},
                  base_sha256={relative(path): sha(path) for path in base_files()},
                  versions={name: importlib.metadata.version(name) for name in
                            ("torch", "diffusers", "peft", "transformers", "Pillow", "numpy", "scikit-image", "opencv-python")},
                  visual_review=p["preselected_visual_review"], limits=LIMITS)
    wrapped = dict(signature=signature(config), config=config)
    path = OUT / "inference_config.json"
    if path.exists() and read(path) != wrapped:
        raise ValueError("Refusing to replace a different evaluator freeze")
    if not path.exists():
        write(path, wrapped)
    return wrapped


def verify_freeze(check_base=False):
    protocol()
    frozen = read(OUT / "inference_config.json")
    config = frozen["config"]
    if signature(config) != frozen["signature"] or config["protocol_sha256"] != sha(OUT / "protocol.json"):
        raise ValueError("Evaluator freeze invalid")
    if config["settings"] != SETTINGS:
        raise ValueError("Frozen evaluation settings changed")
    for path, digest in config["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Frozen source changed: {path}")
    for name, version in config["versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Dependency version changed: {name}")
    if check_base:
        for path, digest in config["base_sha256"].items():
            if sha(local(path)) != digest:
                raise ValueError(f"Base weights changed: {path}")
    return frozen


def picture(path, mode="RGB"):
    from PIL import Image
    with Image.open(path) as value:
        # Deliberately preserve the legacy benchmark's orientation convention.
        return value.convert(mode)


def metrics(clean, result, degraded, mask):
    import numpy as np
    from skimage.metrics import structural_similarity
    c, r, d = [np.asarray(image, dtype=np.float64) for image in (clean, result, degraded)]
    m = np.asarray(mask) > 0
    if c.shape != r.shape or c.shape != d.shape or c.shape[:2] != m.shape or not m.any():
        raise ValueError("Unaligned evaluation images or empty support")
    error = (r - c) ** 2
    full, damaged = float(error.mean()), float(error[m].mean())
    psnr = lambda value: None if value == 0 else 10 * math.log10(255**2 / value)
    return dict(full_mse=full, masked_mse=damaged, full_psnr_db=psnr(full), masked_psnr_db=psnr(damaged),
                full_ssim=float(structural_similarity(c, r, data_range=255, channel_axis=2)),
                outside_change_mae=float(abs(r - d)[~m].mean()) if (~m).any() else None,
                damaged_pixels=int(m.sum()), outside_pixels=int((~m).sum()))


def folder(row, method, seed, smoke=False):
    return OUT / ("smoke_predictions" if smoke else "predictions") / row["id"] / (method if seed is None else f"{method}__seed{seed}")


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "PNG")
    return dict(path=relative(path), sha256=sha(path), size=list(image.size))


def check_record(path, expected_signature=None):
    record = read(path)
    if expected_signature and record["inference_signature"] != expected_signature:
        raise ValueError(f"Stale record: {path}")
    for output in record["outputs"].values():
        if sha(local(output["path"])) != output["sha256"]:
            raise ValueError(f"Changed output: {output['path']}")
    return record


def baselines():
    import cv2
    import numpy as np
    from PIL import Image
    frozen = verify_freeze()
    _, _, rows = protocol()
    for row in rows:
        check_sample(row)
        degraded, support = picture(local(row["degraded_path"])), picture(local(row["mask_path"]), "L")
        clean = picture(local(row["clean_path"]))
        for method in REFERENCES:
            rsig = signature(dict(evaluation=frozen["signature"], method=method, row=row, seed=None))
            directory = folder(row, method, None)
            if (directory / "record.json").exists():
                check_record(directory / "record.json", rsig)
                continue
            result = degraded.copy() if method == "input" else Image.fromarray(
                cv2.inpaint(np.asarray(degraded), np.asarray(support), 3, cv2.INPAINT_TELEA))
            score = metrics(clean, result, degraded, support)
            if score["outside_change_mae"] not in (None, 0.0):
                raise ValueError("Reference changed pixels outside original support")
            write(directory / "record.json", dict(id=row["id"], source_id=row["source_id"], level=row["level"],
                  method=method, seed=None, inference_signature=rsig, outputs={"writeback": save_image(directory / "writeback.png", result)},
                  primary_metrics=score, reference=dict(radius=3 if method == "telea" else None, opencv_version=cv2.__version__)))


def training_audit():
    path = OUT / "training_pair_audit.json"
    audit = read(path)
    if audit.get("status") != "passed" or audit.get("smoke", False):
        raise ValueError("Final paired training audit must pass before development inference")
    if audit.get("matched_microsteps") != 600:
        raise ValueError("Paired training audit must verify600 common microsteps")
    freeze_path = OUT / "training_freeze.json"
    frozen = read(freeze_path)
    if (signature(frozen["config"]) != frozen["signature"]
            or frozen["config"]["protocol_sha256"] != sha(OUT / "protocol.json")
            or audit["training_freeze_signature"] != frozen["signature"]):
        raise ValueError("Training audit refers to another protocol or freeze")
    checked = {}
    for arm in ("noise", "reconstruction"):
        summary_path = OUT / arm / "training_summary.json"
        summary = read(summary_path)
        if (summary["status"] != "complete" or summary["optimizer_steps"] != 150
                or summary["microsteps_completed"] != 600 or summary["skipped_overflow_updates"]
                or summary["training_freeze_signature"] != frozen["signature"]
                or not summary["initial_adapter_tensors_match_source"] or not summary["frozen_weight_gradients_absent"]
                or summary["initial_adapter"] == summary["final_adapter"]):
            raise ValueError(f"Final training did not satisfy the frozen contract: {arm}")
        if (sha(MODELS / arm / "final/adapter_model.safetensors") != summary["adapter_sha256"]
                or sha(OUT / arm / "microsteps.jsonl") != summary["trace_sha256"]
                or audit["trace_sha256"][arm] != summary["trace_sha256"]):
            raise ValueError(f"Trained adapter or paired trace changed: {arm}")
        checked[arm] = dict(summary_sha256=sha(summary_path), adapter_sha256=summary["adapter_sha256"], trace_sha256=summary["trace_sha256"])
    return dict(path=relative(path), sha256=sha(path), training_freeze_sha256=sha(freeze_path), verified=checked)


def method_config(method, smoke):
    frozen = verify_freeze(check_base=True)
    adapter = OLD if method == "old" else MODELS / method / "final"
    audit = None if smoke else training_audit()
    if not adapter.is_dir():
        raise FileNotFoundError(adapter)
    files = sorted(p for p in adapter.iterdir() if p.suffix in {".json", ".safetensors"})
    required = {"adapter_model.safetensors", "adapter_config.json", "photo_revival_adapter.json"}
    if not required <= {p.name for p in files}:
        raise ValueError("Incomplete adapter checkpoint")
    if method != "old":
        contract = read(adapter / "restoration_preprocessing.json")
        if contract["version"] != "legacy_square_maxpool_v0" or contract["training_resolution"] != 256:
            raise ValueError("New adapters must preserve the legacy contract")
    config = dict(evaluator_signature=frozen["signature"], protocol_sha256=sha(OUT / "protocol.json"),
                  method=method, smoke=smoke, adapter_path=relative(adapter),
                  adapter_sha256={relative(path): sha(path) for path in files}, training_audit=audit, settings=SETTINGS)
    wrapped = dict(signature=signature(config), config=config)
    destination = OUT / "evaluation_configs" / (method + ("__smoke" if smoke else "") + ".json")
    if destination.exists() and read(destination) != wrapped:
        raise ValueError("Method configuration changed after freezing")
    if not destination.exists():
        write(destination, wrapped)
    return adapter, wrapped


def tensor_sha(value):
    tensor = value.detach().contiguous().cpu()
    h = hashlib.sha256(str((list(tensor.shape), str(tensor.dtype))).encode())
    h.update(tensor.view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return h.hexdigest()


def audit_loaded_adapter(unet, adapter):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    if not isinstance(unet, PeftModel):
        raise ValueError("Pipeline did not install an active PEFT adapter")
    expected = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    actual = get_peft_model_state_dict(unet)
    if set(expected) != set(actual):
        raise ValueError("Loaded adapter keys differ")
    for key, value in actual.items():
        if not torch.equal(value.detach().cpu(), expected[key].to(value.dtype)):
            raise ValueError(f"Loaded adapter tensor differs: {key}")
    modules = []
    for name, module in unet.named_modules():
        if not hasattr(module, "lora_A") or not len(module.lora_A):
            continue
        active = list(module.active_adapters)
        if module.disable_adapters or module.merged or active != ["default"] or float(module.scaling["default"]) != 1.0:
            raise ValueError(f"Inactive/merged/scaled LoRA layer: {name}")
        modules.append((name, module))
    if len(modules) * 2 != len(expected) or not any(bool(value.any()) for key, value in actual.items() if "lora_B" in key):
        raise ValueError("Adapter layer count or nonzero weights invalid")
    return dict(exact_saved_tensors_matched=len(expected), active_projections=len(modules), active_adapter="default", scale=1.0), modules


def infer(method, smoke=False):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
    from photo_revival import restoration_inputs as inputs
    adapter, frozen = method_config(method, smoke)
    _, train, dev = protocol()
    rows = train[:1] if smoke else dev
    seeds = SEEDS[:1] if smoke else SEEDS
    runner = TwoStageRestorationPipeline(str(BASE), lora_path=str(adapter), device="cuda")
    status_path = OUT / "evaluation_status" / (method + ("__smoke" if smoke else "") + ".json")
    status = dict(status="running", method=method, smoke=smoke, started_at=stamp(), completed=[])
    write(status_path, status)
    try:
        runner.load_sdxl()
        runner.sdxl_pipe.set_progress_bar_config(disable=True)
        runner.sdxl_pipe.unet.eval()
        loaded, lora_modules = audit_loaded_adapter(runner.sdxl_pipe.unet, adapter)
        if runner.spatial_lora_gate is not None:
            raise ValueError("This pilot requires standard, not spatially gated LoRA")
        for row in rows:
            check_sample(row)
            original = picture(local(row["degraded_path"]))
            support = picture(local(row["mask_path"]), "L")
            work, fitted = runner._prepare_working_image(original, 256)
            work_mask = runner._mask_to_working(support, fitted, work.size)
            if not work_mask.getbbox():
                raise ValueError("Downsampled mask is empty")
            expected_mask = F.interpolate(torch.from_numpy((np.asarray(work_mask) >= 128).copy()).float()[None, None],
                                          size=(work.height // 8, work.width // 8), mode="nearest")
            for seed in seeds:
                rsig = signature(dict(config_signature=frozen["signature"], row=row, seed=seed))
                directory = folder(row, method, seed, smoke)
                if (directory / "record.json").exists():
                    check_record(directory / "record.json", rsig)
                    status["completed"].append(f"{row['id']}:{seed}")
                    continue
                calls, raw_results, adapter_calls = [], [], []
                def before_unet(_module, args, kwargs):
                    sample = args[0] if args else kwargs["sample"]
                    timestep = args[1] if len(args) > 1 else kwargs["timestep"]
                    if sample.shape != (2, 9, work.height // 8, work.width // 8) or not torch.isfinite(sample).all():
                        raise ValueError("Unexpected CFG/9-channel UNet input")
                    if not torch.equal(sample[0], sample[1]):
                        raise ValueError("CFG branches have different image/mask condition")
                    if not torch.equal(sample[:1, 4:5].detach().cpu().float(), expected_mask):
                        raise ValueError("Inference mask is not the original nearest-downsampled support")
                    added = kwargs["added_cond_kwargs"]
                    expected_ids = torch.tensor([work.height, work.width, 0, 0, work.height, work.width], device=sample.device)
                    if added["time_ids"].shape != (2, 6) or not torch.equal(added["time_ids"], expected_ids.to(added["time_ids"].dtype).repeat(2, 1)):
                        raise ValueError("SDXL time IDs differ from original working geometry")
                    calls.append(dict(timestep=float(timestep.item()), initial_latent_sha256=tensor_sha(sample[:, :4]) if not calls else None,
                                      mask_sha256=tensor_sha(sample[:, 4:5]), condition_sha256=tensor_sha(sample[:, 5:]),
                                      text_sha256=tensor_sha(kwargs["encoder_hidden_states"]), pooled_sha256=tensor_sha(added["text_embeds"])))
                def after_unet(_module, _args, output):
                    value = output[0] if isinstance(output, tuple) else output.sample
                    if not torch.isfinite(value).all():
                        raise ValueError("Nonfinite model prediction")
                def adapter_forward(_module, _args, output):
                    if not torch.isfinite(output).all():
                        raise ValueError("Nonfinite LoRA contribution")
                    adapter_calls.append(float(output.detach().abs().max().item()))
                original_run = runner._run_sdxl
                def capture_raw(*args, **kwargs):
                    image, mask, prompt, strength, call_seed, cfg, planned_steps = args
                    if (image.tobytes() != work.tobytes() or mask.tobytes() != work_mask.tobytes()
                            or (prompt, strength, call_seed, cfg, planned_steps) != (PROMPT, 0.4, seed, 7.5, 10)):
                        raise ValueError("Original pipeline call differs from frozen inference")
                    result = original_run(*args, **kwargs)
                    raw_results.append(result.copy())
                    return result
                handles = [runner.sdxl_pipe.unet.register_forward_pre_hook(before_unet, with_kwargs=True),
                           runner.sdxl_pipe.unet.register_forward_hook(after_unet)]
                handles += [module.lora_B["default"].register_forward_hook(adapter_forward) for _, module in lora_modules[:2]]
                runner._run_sdxl = capture_raw
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                try:
                    with torch.inference_mode():
                        result = runner.run(original, stage1_strength=0.4, stage2_strength=0.0, use_swinir=False,
                                            seed=seed, mode="restore", guidance_scale=7.5, num_inference_steps=10,
                                            blend_factor=1.0, external_mask=support, target_size=256)
                finally:
                    runner._run_sdxl = original_run
                    for handle in handles:
                        handle.remove()
                torch.cuda.synchronize()
                elapsed_seconds = time.perf_counter() - started
                if len(calls) != 4 or len(raw_results) != 1 or not adapter_calls or max(adapter_calls) <= 0:
                    raise ValueError("Expected4 actual steps,1 image, and nonzero active LoRA forwards")
                for key in ("mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256"):
                    if len({item[key] for item in calls}) != 1:
                        raise ValueError(f"Condition changed during inference: {key}")
                raw = raw_results[0]
                raw_native = runner._to_original(raw, fitted, original.size)
                final = result["final"]
                reconstructed = inputs.composite_writeback(runner._to_original(inputs.composite_writeback(raw, work, work_mask), fitted,
                                                                              original.size), original, support)
                if not np.array_equal(np.asarray(final), np.asarray(reconstructed)):
                    raise ValueError("Main result no longer matches the original two-stage compositor")
                clean = picture(local(row["clean_path"]))
                score = metrics(clean, final, original, support)
                if score["outside_change_mae"] not in (None, 0.0):
                    raise ValueError("Final output changed original unmasked pixels")
                outputs = {name: save_image(directory / (name + ".png"), image) for name, image in
                           (("raw_working", raw), ("raw_native", raw_native), ("writeback", final))}
                stats = dict(seconds=elapsed_seconds, actual_steps=len(calls),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                             original_size=list(original.size), fitted_size=list(fitted), working_size=list(work.size),
                             work_image_sha256=hashlib.sha256(work.tobytes()).hexdigest(), work_mask_sha256=hashlib.sha256(work_mask.tobytes()).hexdigest(),
                             first_latent_sha256=calls[0]["initial_latent_sha256"], mask_sha256=calls[0]["mask_sha256"],
                             condition_sha256=calls[0]["condition_sha256"], text_sha256=calls[0]["text_sha256"], pooled_sha256=calls[0]["pooled_sha256"],
                             timesteps=[item["timestep"] for item in calls], adapter_runtime=loaded,
                             audited_adapter_forwards=len(adapter_calls), largest_audited_adapter_contribution=max(adapter_calls))
                write(directory / "record.json", dict(id=row["id"], source_id=row["source_id"], level=row["level"], method=method,
                      seed=seed, smoke=smoke, inference_signature=rsig, config_signature=frozen["signature"], outputs=outputs,
                      primary_metrics=score, raw_metrics=metrics(clean, raw_native, original, support), stats=stats))
                status["completed"].append(f"{row['id']}:{seed}")
                write(status_path, status)
                print(json.dumps(dict(method=method, id=row["id"], seed=seed, masked_mse=score["masked_mse"], seconds=stats["seconds"])), flush=True)
        status["status"] = "complete"
    except Exception as error:
        status.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        status["finished_at"] = stamp()
        write(status_path, status)
        runner.cleanup()
        del runner
        gc.collect()
        torch.cuda.empty_cache()


def aggregate(records, score_key):
    groups = defaultdict(list)
    for record in records:
        if score_key in record:
            groups[(record["source_id"], record["method"])].append(record)
    sources = []
    for (source, method), members in sorted(groups.items()):
        expected = 3 if method in REFERENCES else 6
        if len(members) != expected:
            continue
        if len({(r["id"], r["seed"]) for r in members}) != expected or {r["level"] for r in members} != {"light", "medium", "heavy"}:
            raise ValueError("Duplicate/incomplete source observations")
        row = dict(source_id=source, method=method, observations=expected)
        for key in SCORES:
            values = [r[score_key][key] for r in members if r[score_key][key] is not None]
            row[key] = sum(values) / len(values) if values else None
        sources.append(row)
    means = {}
    for method in (*REFERENCES, *METHODS):
        rows = [row for row in sources if row["method"] == method]
        if rows:
            means[method] = dict(n_sources=len(rows), **{key: sum(values) / len(values) if values else None
                for key in SCORES for values in [[row[key] for row in rows if row[key] is not None]]})
    return sources, means


def comparisons(sources):
    import numpy as np
    lookup = {(r["source_id"], r["method"]): r for r in sources}
    output = {}
    for candidate, baseline in (("reconstruction", "noise"), ("reconstruction", "old"), ("noise", "old"),
                                ("reconstruction", "input"), ("reconstruction", "telea")):
        ids = sorted({source for source, method in lookup if method == candidate and (source, baseline) in lookup})
        if not ids:
            continue
        deltas = np.asarray([lookup[(source, candidate)]["masked_mse"] - lookup[(source, baseline)]["masked_mse"] for source in ids])
        base = float(np.mean([lookup[(source, baseline)]["masked_mse"] for source in ids]))
        rng = np.random.default_rng(20261017)
        draws = deltas[rng.integers(0, len(ids), size=(10000, len(ids)))].mean(axis=1)
        output[candidate + "_minus_" + baseline] = dict(candidate=candidate, baseline=baseline, n_sources=len(ids),
            mean_masked_mse_delta=float(deltas.mean()), reduction_percent=None if base == 0 else float(-100 * deltas.mean() / base),
            source_wins=int((deltas < 0).sum()), bootstrap95=np.quantile(draws, [.025, .975]).tolist(),
            bootstrap_replicates=10000, bootstrap_seed=20261017, unit="mean within photo source over3 levels and2 seeds")
    return output


def report(require_complete=False):
    import numpy as np
    from photo_revival import restoration_inputs as inputs
    frozen = verify_freeze()
    p, _, rows = protocol()
    records, missing = [], []
    configs = {}
    for method in METHODS:
        path = OUT / "evaluation_configs" / (method + ".json")
        if path.exists():
            wrapped = read(path)
            if signature(wrapped["config"]) != wrapped["signature"] or wrapped["config"]["evaluator_signature"] != frozen["signature"]:
                raise ValueError("Method configuration invalid")
            for asset, digest in wrapped["config"]["adapter_sha256"].items():
                if sha(local(asset)) != digest:
                    raise ValueError("Adapter changed after inference")
            configs[method] = wrapped
    for row in rows:
        check_sample(row)
        clean, degraded, support = picture(local(row["clean_path"])), picture(local(row["degraded_path"])), picture(local(row["mask_path"]), "L")
        for method in (*REFERENCES, *METHODS):
            for seed in ([None] if method in REFERENCES else SEEDS):
                path = folder(row, method, seed) / "record.json"
                if not path.exists():
                    missing.append(dict(id=row["id"], method=method, seed=seed))
                    continue
                expected = signature(dict(evaluation=frozen["signature"], method=method, row=row, seed=None)) if method in REFERENCES else signature(
                    dict(config_signature=configs[method]["signature"], row=row, seed=seed))
                record = check_record(path, expected)
                if (record["id"], record["source_id"], record["level"], record["method"], record["seed"]) != (row["id"], row["source_id"], row["level"], method, seed):
                    raise ValueError("Record identity mismatch")
                for output_name, metric_name in (("writeback", "primary_metrics"), ("raw_native", "raw_metrics")):
                    if output_name not in record["outputs"]:
                        continue
                    result = metrics(clean, picture(local(record["outputs"][output_name]["path"])), degraded, support)
                    for key in SCORES:
                        a, b = result[key], record[metric_name][key]
                        if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):
                            raise ValueError(f"Saved pixel metric mismatch {path}: {key}")
                if record["primary_metrics"]["outside_change_mae"] not in (None, 0.0):
                    raise ValueError("Saved main output changed unmasked original pixels")
                if method in METHODS:
                    work, fitted = inputs.prepare_working_image(degraded, 256)
                    work_mask = inputs.mask_to_working(support, fitted, work.size)
                    raw = picture(local(record["outputs"]["raw_working"]["path"]))
                    if raw.size != work.size:
                        raise ValueError("Saved raw working geometry differs")
                    raw_native = inputs.to_original(raw, fitted, degraded.size)
                    if not np.array_equal(np.asarray(raw_native), np.asarray(picture(local(record["outputs"]["raw_native"]["path"])))):
                        raise ValueError("Saved raw-native projection differs")
                    rebuilt = inputs.composite_writeback(inputs.to_original(inputs.composite_writeback(raw, work, work_mask),
                                                                          fitted, degraded.size), degraded, support)
                    if not np.array_equal(np.asarray(rebuilt), np.asarray(picture(local(record["outputs"]["writeback"]["path"])))):
                        raise ValueError("Saved main output differs from legacy double composition")
                records.append(record)
    by = {(r["id"], r["method"], r["seed"]): r for r in records}
    paired = 0
    for row in rows:
        for seed in SEEDS:
            arms = [by.get((row["id"], method, seed)) for method in METHODS]
            if not all(arms):
                continue
            for key in ("first_latent_sha256", "mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256", "work_image_sha256", "work_mask_sha256"):
                if len({arm["stats"][key] for arm in arms}) != 1:
                    raise ValueError(f"Unmatched three-arm input {row['id']} {seed}: {key}")
            if any(arm["stats"]["actual_steps"] != 4 for arm in arms) or len({tuple(arm["stats"]["timesteps"]) for arm in arms}) != 1:
                raise ValueError("Actual denoising schedule differs")
            paired += 1
    source, means = aggregate(records, "primary_metrics")
    raw_source, raw_means = aggregate(records, "raw_metrics")
    contrast = comparisons(source)
    gate = None
    if not missing:
        training_audit()
        clauses = {}
        for baseline in ("noise", "old"):
            comparison = contrast["reconstruction_minus_" + baseline]
            clauses[f"B_vs_{baseline}_at_least5pct"] = comparison["reduction_percent"] is not None and comparison["reduction_percent"] >= 5.0
            clauses[f"B_vs_{baseline}_at_least8_of12_sources"] = comparison["source_wins"] >= 8
        practical = {f"B_{metric}_no_worse_than_{baseline}": means["reconstruction"][metric] <= means[baseline][metric]
                     for baseline in REFERENCES for metric in ("masked_mse", "full_mse")}
        gate = dict(research_status="passed" if all(clauses.values()) else "not_passed", research_clauses=clauses,
                    practical_status="passed" if all(practical.values()) else "not_passed", practical_clauses=practical,
                    eligible_for_scale_up=all(clauses.values()) and all(practical.values()),
                    statement="Development screening gate only; relative LoRA gain and practical competitiveness are reported separately")
    summary = dict(status="complete" if not missing else "incomplete", protocol_sha256=sha(OUT / "protocol.json"),
                   evaluator_signature=frozen["signature"], expected_model_generations=216,
                   observed_model_generations=sum(r["method"] in METHODS for r in records),
                   expected_references=72, observed_references=sum(r["method"] in REFERENCES for r in records),
                   missing=missing, paired_initialization_checks=paired, means=means, raw_means=raw_means,
                   source_metrics=source, raw_source_metrics=raw_source, contrasts=contrast, gate=gate,
                   visual_review=p["preselected_visual_review"], limits=LIMITS)
    write(OUT / "evaluation_summary.json", summary)
    write(OUT / "evaluation_records.json", records)
    render_report(summary, rows, by)
    if require_complete and missing:
        raise ValueError(f"Evaluation incomplete: {len(missing)} missing records")
    return summary


def render_report(summary, rows, lookup):
    def link(path):
        return quote(os.path.relpath(Path(path), OUT).replace("\\", "/"), safe="/:.")
    def number(value):
        return "—" if value is None else f"{value:.3f}"
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SDXL LoRA重建监督小试</title>',
             '<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1500px;margin:32px auto;padding:0 20px;color:#17212d;background:#f5f7fa}table{border-collapse:collapse;background:white;width:100%}th,td{padding:10px;text-align:left;border-bottom:1px solid #dde3ea}figure{margin:0;background:white;padding:10px}img{max-width:100%;height:240px;object-fit:contain;background:#eee}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}section{margin:30px 0}small{color:#526171}details{margin:12px 0}.note{padding:15px;background:#e8eef7}</style>',
             '<h1>SDXL＋LoRA：重建监督受控小试</h1>',
             f'<p class="note">状态：{html.escape(summary["status"])}；模型输出 {summary["observed_model_generations"]}/216，参照 {summary["observed_references"]}/72。来源等权聚合，三档退化和两个种子不作为独立照片。</p>',
             '<p>三组从同一旧429步模型出发；A继续噪声训练，B在相同预算上增加掩码内重建监督。主结果完全沿用旧管线，256工作长边、strength0.4、10计划步／4实际步、CFG7.5。</p>',
             '<table><tr><th>方法</th><th>来源数</th><th>破损MSE↓</th><th>整图PSNR↑</th><th>SSIM↑</th><th>整图MSE↓</th></tr>']
    for method in (*REFERENCES, *METHODS):
        row = summary["means"].get(method)
        if row:
            parts.append(f'<tr><td>{LABELS[method]}</td><td>{row["n_sources"]}</td><td>{number(row["masked_mse"])}</td><td>{number(row["full_psnr_db"])}</td><td>{number(row["full_ssim"])}</td><td>{number(row["full_mse"])}</td></tr>')
    parts += ['</table><h2>预设门槛</h2><pre>' + html.escape(json.dumps(summary["gate"], ensure_ascii=False, indent=2)) + '</pre>',
              '<h2>来源配对对照</h2><table><tr><th>对照</th><th>MSE下降%</th><th>胜出来源</th><th>平均差及来源bootstrap95%区间</th></tr>']
    for item in summary["contrasts"].values():
        parts.append(f'<tr><td>{LABELS[item["candidate"]]} 对 {LABELS[item["baseline"]]}</td><td>{number(item["reduction_percent"])}</td><td>{item["source_wins"]}/{item["n_sources"]}</td><td>{number(item["mean_masked_mse_delta"])} [{number(item["bootstrap95"][0])}, {number(item["bootstrap95"][1])}]</td></tr>')
    parts += ['</table><h2>原始生成图诊断 · 不参与主门槛</h2>',
              '<p>以下是未合成的生成图投回原尺寸后的指标；正常区域改动可见于最后一列。主结果掩码外不变由写回保证。</p>',
              '<table><tr><th>方法</th><th>破损MSE↓</th><th>整图PSNR↑</th><th>掩码外相对输入MAE↓</th></tr>']
    for method in METHODS:
        row = summary["raw_means"].get(method)
        if row:
            parts.append(f'<tr><td>{LABELS[method]}</td><td>{number(row["masked_mse"])}</td><td>{number(row["full_psnr_db"])}</td><td>{number(row["outside_change_mae"])}</td></tr>')
    parts += ['</table><h2>范围与限制</h2><ul>' + ''.join('<li>' + html.escape(value) + '</li>' for value in LIMITS) + '</ul>',
              '<p><a href="evaluation_summary.json">汇总与raw诊断</a> · <a href="evaluation_records.json">全部记录</a> · <a href="protocol.json">冻结协议</a> · <a href="inference_config.json">推理冻结</a></p>']
    def gallery(row, seed):
        panels = [("干净配对参考", local(row["clean_path"])), ("破损输入", local(row["degraded_path"]))]
        for method in ("telea", *METHODS):
            record = lookup.get((row["id"], method, None if method == "telea" else seed))
            if record:
                panels.append((LABELS[method] + " · MSE " + number(record["primary_metrics"]["masked_mse"]), local(record["outputs"]["writeback"]["path"])))
        result = '<div class="grid">' + ''.join(f'<figure><a href="{link(path)}"><img loading="lazy" src="{link(path)}"></a><figcaption>{html.escape(label)}</figcaption></figure>' for label, path in panels) + '</div>'
        raw = []
        for method in METHODS:
            record = lookup.get((row["id"], method, seed))
            if record:
                raw.append(f'<a href="{link(local(record["outputs"]["raw_native"]["path"]))}">{html.escape(LABELS[method])} 原始生成图</a>')
        return result + '<p><small>' + ' · '.join(raw) + '</small></p>'
    parts.append('<h2>训练前预选的三张中度样本 · seed42</h2>')
    sample_lookup = {row["id"]: row for row in rows}
    for choice in summary["visual_review"]["samples"]:
        row = sample_lookup[choice["id"]]
        parts.append('<section><h3>' + html.escape(row["id"]) + '</h3>' + gallery(row, choice["seed"]) + '</section>')
    parts.append('<h2>全部36对样本 · 两个种子均保留</h2>')
    for row in rows:
        parts.append('<details><summary>' + html.escape(row["source_id"] + " / " + row["id"]) + '</summary>')
        for seed in SEEDS:
            parts.append('<h3>seed ' + str(seed) + '</h3>' + gallery(row, seed))
        parts.append('</details>')
    parts.append('</html>')
    (OUT / "index.html").write_text('\n'.join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--baselines", action="store_true")
    action.add_argument("--method", choices=METHODS)
    action.add_argument("--report", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="One preregistered training example; never development selection")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.smoke and not args.method:
        parser.error("--smoke only applies to --method")
    if args.freeze:
        print(json.dumps({"frozen": freeze_evaluation()["signature"]}), flush=True)
    elif args.baselines:
        baselines()
    elif args.method:
        infer(args.method, args.smoke)
    else:
        result = report(args.require_complete)
        print(json.dumps({"status": result["status"], "gate": result["gate"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
