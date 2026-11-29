"""Cache actual frozen SDXL inference evidence for the A/B/C pixel-head pilot."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
OUT = ROOT / "artifacts/evaluations/pixel_fusion_pilot_20261018"
PRIOR = ROOT / "artifacts/evaluations/reconstruction_lora_pilot_20261017"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
LORA = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
SETTINGS = dict(target_size=256, stage1_strength=0.4, stage2_strength=0.0,
                num_inference_steps=10, actual_steps=4, guidance_scale=7.5,
                use_swinir=False, blend_factor=1.0, mode="restore",
                prompt_stage1="restored old photo, repaired, clean, no scratches")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def local(path):
    p = (ROOT / path).resolve()
    p.relative_to(ROOT.resolve())
    return p


def stamp():
    return datetime.now(timezone.utc).isoformat()


def protocol():
    path = OUT / "protocol.json"
    if sha(path) != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol hash changed")
    p = read(path)
    train = [r for r in p["samples"] if r["group"] == "train"]
    dev = [r for r in p["samples"] if r["group"] == "dev"]
    if len(train) != 192 or len(dev) != 36 or len(p["fit_sample_ids"]) != 8:
        raise ValueError("Unexpected fixed pilot population")
    if {r["source_id"] for r in train} & {r["source_id"] for r in dev}:
        raise ValueError("Source overlap")
    if any(r["original_size"] != [512, 512] for r in train + dev):
        raise ValueError("This pilot requires native512 images")
    expected = dict(target_size=256, strength=0.4, num_inference_steps=10,
                    actual_denoising_steps=4, guidance_scale=7.5,
                    prompt=SETTINGS["prompt_stage1"], use_swinir=False,
                    stage2_strength=0.0, blend_factor=1.0, generation_mask_expansion=0,
                    train_seeds=[42], dev_seeds=[42, 817], expected_total_entries=528)
    if any(p["cache"].get(k) != v for k, v in expected.items()):
        raise ValueError("Cache inference constants differ from the protocol")
    return p


def prior_helpers():
    path = ROOT / "scripts/evaluation/evaluate_reconstruction_lora_pilot.py"
    spec = importlib.util.spec_from_file_location("frozen_reconstruction_cache_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freeze():
    protocol()
    helper = prior_helpers()
    old = helper.verify_freeze(check_base=True)
    files = [Path(__file__), ROOT / "scripts/evaluation/evaluate_reconstruction_lora_pilot.py",
             ROOT / "src/photo_revival/two_stage_restoration.py", ROOT / "src/photo_revival/restoration_inputs.py",
             ROOT / "src/photo_revival/spatial_lora.py"]
    config = dict(protocol_sha256=sha(OUT / "protocol.json"), settings=SETTINGS,
                  prior_evaluator_signature=old["signature"],
                  code_sha256={str(p.resolve()): sha(p) for p in files},
                  base_sha256=old["config"]["base_sha256"], versions=old["config"]["versions"],
                  adapter_sha256={relative(p): sha(p) for p in sorted(LORA.iterdir())
                                  if p.suffix in {".json", ".safetensors"}},
                  latent_definition="decoder-input-derived scaled representation: VAE.decode actual argument converted to FP32 then multiplied by VAE scaling_factor; not claimed bitwise identical to scheduler final latent",
                  latent_alignment="bilinear align_corners=False to working image; crop fitted image; bilinear to native",
                  seed_rule="train42; dev42,817; same actual initial noise and image conditioning across base/lora",
                  features="raw generated RGB and latent, before both legacy composites; clean reference never conditions inference")
    wrapped = dict(signature=signature(config), config=config)
    path = OUT / "cache_config.json"
    if path.exists() and read(path) != wrapped:
        raise ValueError("Refusing to replace a different cache freeze")
    if not path.exists():
        write(path, wrapped)
    print(json.dumps({"frozen": wrapped["signature"]}), flush=True)


def verify_freeze(check_base=False):
    protocol()
    f = read(OUT / "cache_config.json")
    c = f["config"]
    if signature(c) != f["signature"] or c["protocol_sha256"] != sha(OUT / "protocol.json") or c["settings"] != SETTINGS:
        raise ValueError("Cache freeze mismatch")
    for path, digest in c["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Changed cache dependency: {path}")
    for path, digest in c["adapter_sha256"].items():
        if sha(local(path)) != digest:
            raise ValueError("Changed old LoRA")
    import importlib.metadata
    for name, version in c["versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("Changed package version")
    if check_base:
        for path, digest in c["base_sha256"].items():
            if sha(local(path)) != digest:
                raise ValueError("Changed base SDXL weights")
    return f


def selected(scope):
    p = protocol()
    if scope == "fit":
        by = {r["id"]: r for r in p["samples"]}
        return [by[i] for i in p["fit_sample_ids"]]
    return [r for r in p["samples"] if scope == "all" or r["group"] == scope]


def cache_path(method, row, seed):
    return OUT / "cache" / method / row["id"] / f"seed{seed}" / "record.json"


def check_data(row):
    for role in ("clean", "degraded", "mask"):
        if sha(local(row[role + "_path"])) != row[role + "_sha256"]:
            raise ValueError(f"Changed input: {row['id']} {role}")


def record_signature(frozen, method, row, seed):
    return signature(dict(config_signature=frozen["signature"], method=method, row=row, seed=seed))


def check_record(method, row, seed, frozen):
    r = read(cache_path(method, row, seed))
    if r["cache_signature"] != record_signature(frozen, method, row, seed) or r["config_signature"] != frozen["signature"]:
        raise ValueError("Stale cache record")
    if (r["id"], r["source_id"], r["method"], r["seed"]) != (row["id"], row["source_id"], method, seed):
        raise ValueError("Cache identity mismatch")
    for output in r["outputs"].values():
        if sha(local(output["path"])) != output["sha256"]:
            raise ValueError("Changed cached evidence")
    return r


def check_pair(a, b):
    if a["geometry"] != b["geometry"]:
        raise ValueError("Different base/LoRA geometry")
    for key in ("first_latent_sha256", "mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256", "timesteps", "actual_steps"):
        if a["stats"][key] != b["stats"][key]:
            raise ValueError(f"Unmatched actual inference condition: {key}")


def generate(method, scope):
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
    from photo_revival import restoration_inputs as inputs
    frozen = verify_freeze(check_base=True)
    helper = prior_helpers()
    rows = selected(scope)
    runner = TwoStageRestorationPipeline(str(BASE), lora_path=str(LORA) if method == "lora" else None, device="cuda")
    status_path = OUT / "cache_status" / f"{method}_{scope}.json"
    state = dict(status="loading", method=method, scope=scope, started_at=stamp(), completed=0, reused=0)
    write(status_path, state)
    try:
        runner.load_sdxl()
        runner.sdxl_pipe.set_progress_bar_config(disable=True)
        runner.sdxl_pipe.unet.eval()
        if method == "lora":
            loaded, modules = helper.audit_loaded_adapter(runner.sdxl_pipe.unet, LORA)
        else:
            if isinstance(runner.sdxl_pipe.unet, PeftModel) or any("lora_" in n for n, _ in runner.sdxl_pipe.unet.named_parameters()):
                raise ValueError("Base SD accidentally contains LoRA")
            loaded, modules = dict(base_without_adapter=True), []
        for row in rows:
            check_data(row)
            original = helper.picture(local(row["degraded_path"]))
            support = helper.picture(local(row["mask_path"]), "L")
            work, fitted = runner._prepare_working_image(original, 256)
            work_mask = runner._mask_to_working(support, fitted, work.size)
            expected_mask = F.interpolate(torch.from_numpy((np.asarray(work_mask) >= 128).copy()).float()[None, None],
                                          size=(work.height // 8, work.width // 8), mode="nearest")
            for seed in ([42] if row["group"] == "train" else [42, 817]):
                path = cache_path(method, row, seed)
                if path.exists():
                    check_record(method, row, seed, frozen)
                    state["reused"] += 1
                    continue
                calls, raw_results, latents, adapter_calls = [], [], [], []
                def before_unet(_module, args, kwargs):
                    sample = args[0] if args else kwargs["sample"]
                    t = args[1] if len(args) > 1 else kwargs["timestep"]
                    if sample.shape != (2, 9, work.height // 8, work.width // 8) or not torch.isfinite(sample).all():
                        raise ValueError("Invalid actual UNet input")
                    if not torch.equal(sample[0], sample[1]) or not torch.equal(sample[:1, 4:5].detach().cpu().float(), expected_mask):
                        raise ValueError("CFG/mask mismatch")
                    added = kwargs["added_cond_kwargs"]
                    calls.append(dict(timestep=float(t.item()), first_latent_sha256=helper.tensor_sha(sample[:, :4]) if not calls else None,
                                      mask_sha256=helper.tensor_sha(sample[:, 4:5]), condition_sha256=helper.tensor_sha(sample[:, 5:]),
                                      text_sha256=helper.tensor_sha(kwargs["encoder_hidden_states"]), pooled_sha256=helper.tensor_sha(added["text_embeds"])))
                def adapter_forward(_module, _args, value):
                    if not torch.isfinite(value).all():
                        raise ValueError("Nonfinite LoRA activation")
                    adapter_calls.append(float(value.detach().abs().max()))
                original_run = runner._run_sdxl
                original_decode = runner.sdxl_pipe.vae.decode
                def capture_raw(*args, **kwargs):
                    image, mask, prompt, strength, call_seed, cfg, planned_steps = args
                    if (image.tobytes() != work.tobytes() or mask.tobytes() != work_mask.tobytes()
                            or (prompt, strength, call_seed, cfg, planned_steps) != (SETTINGS["prompt_stage1"], 0.4, seed, 7.5, 10)):
                        raise ValueError("Changed SD inference recipe")
                    value = original_run(*args, **kwargs)
                    raw_results.append(value.copy())
                    return value
                def capture_decode(*args, **kwargs):
                    value = args[0] if args else kwargs["z"]
                    latent = value.detach().float().cpu() * float(runner.sdxl_pipe.vae.config.scaling_factor)
                    if latent.shape != (1, 4, work.height // 8, work.width // 8) or not torch.isfinite(latent).all():
                        raise ValueError("Invalid final denoised latent")
                    latents.append(latent[0].numpy().copy())
                    return original_decode(*args, **kwargs)
                handles = [runner.sdxl_pipe.unet.register_forward_pre_hook(before_unet, with_kwargs=True)]
                handles += [m.lora_B["default"].register_forward_hook(adapter_forward) for _, m in modules[:2]]
                runner._run_sdxl = capture_raw
                runner.sdxl_pipe.vae.decode = capture_decode
                started = time.perf_counter()
                try:
                    with torch.inference_mode(), redirect_stdout(io.StringIO()):
                        result = runner.run(original, stage1_strength=0.4, stage2_strength=0.0, use_swinir=False,
                                            seed=seed, mode="restore", guidance_scale=7.5, num_inference_steps=10,
                                            blend_factor=1.0, external_mask=support, target_size=256)
                finally:
                    runner._run_sdxl = original_run
                    runner.sdxl_pipe.vae.decode = original_decode
                    for handle in handles:
                        handle.remove()
                if len(calls) != 4 or len(latents) != 1 or len(raw_results) != 1:
                    raise ValueError("Expected exactly4 UNet forwards and1 VAE decoding")
                if method == "lora" and (not adapter_calls or max(adapter_calls) <= 0):
                    raise ValueError("LoRA produced no observed contribution")
                for key in ("mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256"):
                    if len({c[key] for c in calls}) != 1:
                        raise ValueError("Condition changed within generation")
                raw = raw_results[0]
                native = runner._to_original(raw, fitted, original.size)
                rebuilt = inputs.composite_writeback(runner._to_original(inputs.composite_writeback(raw, work, work_mask), fitted, original.size), original, support)
                if not np.array_equal(np.asarray(rebuilt), np.asarray(result["final"])):
                    raise ValueError("Legacy output reconstruction mismatch")
                directory = path.parent
                directory.mkdir(parents=True, exist_ok=True)
                outputs = {}
                for name, pic in (("raw_working", raw), ("raw_native", native), ("legacy_final", result["final"])):
                    destination = directory / (name + ".png")
                    pic.save(destination, "PNG")
                    outputs[name] = dict(path=relative(destination), sha256=sha(destination), size=list(pic.size))
                destination = directory / "latent.npy"
                np.save(destination, latents[0], allow_pickle=False)
                outputs["latent"] = dict(path=relative(destination), sha256=sha(destination), shape=list(latents[0].shape), dtype="float32")
                stats = {key: calls[0][key] for key in ("first_latent_sha256", "mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256")}
                stats.update(actual_steps=4, timesteps=[c["timestep"] for c in calls], adapter_runtime=loaded,
                             audited_adapter_forwards=len(adapter_calls), largest_adapter_contribution=max(adapter_calls) if adapter_calls else 0.0,
                             seconds=time.perf_counter() - started)
                record = dict(id=row["id"], source_id=row["source_id"], group=row["group"], level=row["level"], method=method, seed=seed,
                              config_signature=frozen["signature"], cache_signature=record_signature(frozen, method, row, seed),
                              outputs=outputs, geometry=dict(working_size=list(work.size), fitted_size=list(fitted), native_size=list(original.size)),
                              stats=stats, data_hashes={role: row[role + "_sha256"] for role in ("clean", "degraded", "mask")})
                peer = "lora" if method == "base" else "base"
                if cache_path(peer, row, seed).exists():
                    check_pair(record, check_record(peer, row, seed, frozen))
                # A prior result is reusable only as a read-only equivalence check.
                prior = PRIOR / "predictions" / row["id"] / f"old__seed{seed}" / "record.json"
                if method == "lora" and row["group"] == "dev" and prior.exists():
                    prior_record = read(prior)
                    for now, old in (("legacy_final", "writeback"), ("raw_native", "raw_native")):
                        if not np.array_equal(np.asarray(helper.picture(local(prior_record["outputs"][old]["path"]))), np.asarray(helper.picture(local(outputs[now]["path"])))):
                            raise ValueError("LoRA cache differs from independently verified old pipeline result")
                    record["prior_old_pixels_identical"] = True
                write(path, record)
                state["completed"] += 1
                state.update(status="running", last_sample=row["id"], last_seed=seed)
                write(status_path, state)
                if state["completed"] == 1 or state["completed"] % 10 == 0:
                    print(json.dumps({"method": method, "scope": scope, "completed": state["completed"], "reused": state["reused"]}), flush=True)
        state.update(status="complete", finished_at=stamp())
        print(json.dumps(state), flush=True)
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        write(status_path, state)
        runner.cleanup()
        del runner
        gc.collect()
        torch.cuda.empty_cache()


def audit(scope):
    import numpy as np
    frozen = verify_freeze()
    rows = selected(scope)
    records, pairs, distinct_latents, distinct_rgb = {}, 0, 0, 0
    for row in rows:
        check_data(row)
        for seed in ([42] if row["group"] == "train" else [42, 817]):
            values = []
            for method in ("base", "lora"):
                r = check_record(method, row, seed, frozen)
                a = np.load(local(r["outputs"]["latent"]["path"]), allow_pickle=False)
                if a.dtype != np.float32 or list(a.shape) != [4, 32, 32] or not np.isfinite(a).all() or not a.any():
                    raise ValueError("Malformed latent cache")
                records[relative(cache_path(method, row, seed))] = sha(cache_path(method, row, seed))
                values.append(r)
            check_pair(*values)
            pairs += 1
            distinct_latents += values[0]["outputs"]["latent"]["sha256"] != values[1]["outputs"]["latent"]["sha256"]
            distinct_rgb += values[0]["outputs"]["raw_native"]["sha256"] != values[1]["outputs"]["raw_native"]["sha256"]
    expected = 16 if scope == "fit" else 528 if scope == "all" else len(records)
    if len(records) != expected or distinct_latents != pairs or distinct_rgb != pairs:
        raise ValueError("Incomplete cache or inactive base/LoRA difference")
    result = dict(status="passed", scope=scope, protocol_sha256=sha(OUT / "protocol.json"),
                  cache_config_sha256=sha(OUT / "cache_config.json"), record_sha256=records,
                  records=len(records), paired_initialization_checks=pairs,
                  distinct_latent_pairs=distinct_latents, distinct_raw_rgb_pairs=distinct_rgb,
                  clean_targets_never_used_for_conditioning=True)
    write(OUT / ("cache_fit_audit.json" if scope == "fit" else "cache_audit.json"), result)
    print(json.dumps({k: v for k, v in result.items() if k != "record_sha256"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--method", choices=("base", "lora"))
    action.add_argument("--audit", action="store_true")
    parser.add_argument("--scope", choices=("fit", "train", "dev", "all"), default="all")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.audit:
        audit(args.scope)
    else:
        generate(args.method, args.scope)


if __name__ == "__main__":
    main()
