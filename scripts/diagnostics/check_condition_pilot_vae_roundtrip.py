"""Post-hoc VAE-only diagnostic on nine previously selected pilot examples.

This never changes the main experiment, its predictions, or its decision gate.
It is not an independent validator or a new primary experiment.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import gc
import importlib.metadata
import inspect
import json
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/evaluation"), str(ROOT / "src"), str(ROOT)]
import evaluate_condition_retention_pilot as ev

OUT = ev.OUT / "posthoc_vae_roundtrip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify inputs/assets without creating output or using CUDA")
    args = parser.parse_args()
    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLInpaintPipeline
    from diffusers.image_processor import VaeImageProcessor
    from photo_revival import restoration_inputs as inputs

    frozen_eval = ev.verify_evaluation_freeze()
    plan = ev.declared_plan()
    _, rows = ev.protocol()
    selected = plan["visual_review_preselection"]
    rows = [row for row in rows if row["group"] == selected["group"]
            and row["source_id"] in selected["source_ids"] and row["level"] in selected["levels"]]
    rows.sort(key=lambda row: (selected["source_ids"].index(row["source_id"]), selected["levels"].index(row["level"])))
    if len(rows) != 9 or selected["seed"] != 42:
        raise ValueError("This diagnostic is limited to the nine preselected examples at seed42")
    training = ev.read(ev.OUT / "training_freeze.json")
    assets = {name: record for name, record in training["config"]["base_assets"].items() if "/vae/" in name}
    if len(assets) != 2:
        raise ValueError("Expected exactly the frozen VAE config and fp16 safetensors")
    for name, record in assets.items():
        if ev.sha(ev.local(name)) != record["sha256"] or ev.local(name).stat().st_size != record["bytes"]:
            raise ValueError("VAE asset changed")
    vae_config = ev.read(ev.BASE / "vae/config.json")
    if vae_config["force_upcast"] is not False or vae_config["scaling_factor"] != 0.13025:
        raise ValueError("Unexpected VAE dtype/scale contract")
    code = [Path(__file__), Path(ev.__file__), Path(inputs.__file__),
            Path(inspect.getsourcefile(AutoencoderKL)), Path(inspect.getsourcefile(VaeImageProcessor)),
            Path(inspect.getsourcefile(StableDiffusionXLInpaintPipeline))]
    manifest = dict(status="prepared", posthoc=True, main_gate_unchanged=True, seed=42,
        claim="Nine preselected examples only; VAE reconstruction diagnosis, not new primary evidence or independent validation",
        protocol_sha256=ev.sha(ev.OUT / "protocol.json"), preregistered_plan_sha256=ev.PLAN_SHA,
        evaluator_freeze_signature=frozen_eval["signature"], selected_ids=[row["id"] for row in rows],
        assets=assets, code_sha256={str(path.resolve()): ev.sha(path) for path in code},
        versions={name: importlib.metadata.version(name) for name in ("torch", "diffusers", "Pillow", "numpy")},
        pipeline="Same256 aspect-pad geometry and VaeImageProcessor; official _encode_vae_image posterior.sample(cuda42), scale once, divide once, fp16 decode; no UNet or denoising",
        comparison_methods=["input", "resize_only", "lora_retained"])
    if args.check_only:
        print(json.dumps(dict(check="passed", examples=len(rows), cuda_initialized=torch.cuda.is_initialized())))
        return
    if OUT.exists():
        raise FileExistsError("Preserve existing diagnostic output; no overwrite or mixed resume")
    OUT.mkdir()
    ev.write(OUT / "manifest.json", manifest)
    records = []
    vae = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Root must run the explicit CUDA diagnostic")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(0.9, 0)
        vae = AutoencoderKL.from_pretrained(str(ev.BASE / "vae"), variant="fp16", use_safetensors=True,
                torch_dtype=torch.float16, local_files_only=True).eval().requires_grad_(False).to("cuda")
        vae.enable_slicing()
        processor = VaeImageProcessor(vae_scale_factor=2 ** (len(vae.config.block_out_channels) - 1))
        for row in rows:
            original, support, work, _, fitted, geometry = ev.geometry(row)
            with torch.inference_mode():
                image = processor.preprocess(work, height=work.height, width=work.width).to(device="cuda", dtype=torch.float16)
                generator = torch.Generator("cuda").manual_seed(42)
                # Execute the installed pipeline method itself; the minimal
                # namespace contains its sole dependency and creates no UNet.
                latent = StableDiffusionXLInpaintPipeline._encode_vae_image(SimpleNamespace(vae=vae), image, generator)
                decoded = vae.decode(latent / vae.config.scaling_factor, return_dict=False)[0]
                if not torch.isfinite(latent).all() or not torch.isfinite(decoded).all():
                    raise RuntimeError(f"Nonfinite VAE round trip: {row['id']}")
                raw = processor.postprocess(decoded, output_type="pil")[0].convert("RGB")
            native = inputs.to_original(raw, fitted, original.size)
            result = inputs.composite_writeback(native, original, support)
            clean = ev.picture(ev.local(row["clean_path"]))
            score = ev.metrics(clean, result, original, support)
            if score["outside_change_mae"] not in (0.0, None):
                raise ValueError("Diagnostic writeback changed an outside-support pixel")
            outputs = {name: ev.saved_image(OUT / row["id"] / (name + ".png"), image)
                       for name, image in (("raw_working", raw), ("raw_native", native), ("writeback", result))}
            comparisons = {}
            for method in manifest["comparison_methods"]:
                record_path = ev.folder(row, method, 42 if method == "lora_retained" else None) / "record.json"
                existing = ev.check_record(record_path)
                comparisons[method] = dict(record_sha256=ev.sha(record_path), metrics=existing["primary_metrics"])
            record = dict(id=row["id"], source_id=row["source_id"], level=row["level"], seed=42,
                posthoc=True, geometry=geometry, outputs=outputs, metrics=score,
                raw_metrics=ev.metrics(clean, native, original, support), comparisons=comparisons,
                scaled_sample_latent_sha256=ev.tensor_sha(latent), finite_encode_decode=True)
            ev.write(OUT / row["id"] / "record.json", record)
            records.append(record)
            print(json.dumps(dict(id=row["id"], full_psnr_db=score["full_psnr_db"], masked_mse=score["masked_mse"])), flush=True)
        metrics = ("full_psnr_db", "masked_mse", "full_ssim", "outside_change_mae")
        def mean(values):
            valid = [value for value in values if value is not None]
            return sum(valid) / len(valid) if valid else None
        means = {"vae_roundtrip": {k: mean([r["metrics"][k] for r in records]) for k in metrics}}
        for method in manifest["comparison_methods"]:
            means[method] = {k: mean([r["comparisons"][method]["metrics"][k] for r in records]) for k in metrics}
        ev.write(OUT / "summary.json", dict(posthoc=True, examples=9, source_count=3, seed=42,
            main_gate_unchanged=True, means=means, records=records, claim=manifest["claim"]))
        manifest.update(status="complete", completed_examples=len(records))
    except Exception as error:
        manifest.update(status="failed", error=repr(error), traceback=traceback.format_exc(), completed_examples=len(records))
        raise
    finally:
        ev.write(OUT / "manifest.json", manifest)
        del vae
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
