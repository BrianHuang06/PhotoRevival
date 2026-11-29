"""CPU-only verification of the versioned train/inference input contract."""
import csv
import argparse
import hashlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionXLInpaintPipeline
from diffusers.image_processor import VaeImageProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from photo_revival import restoration_inputs as inputs
from photo_revival.training.lora_trainer import _unified_sample
from photo_revival.two_stage_restoration import TwoStageRestorationPipeline

OUT = ROOT / "artifacts/evaluations/unified_inputs_verification_20260921"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--tests-only", action="store_true", help="Reuse prior real-data parity evidence; run regression tests only")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if not output_dir.is_relative_to((ROOT / "artifacts/evaluations").resolve()):
        raise ValueError("Verification output must be inside artifacts/evaluations")
    torch.set_num_threads(4)
    output_dir.mkdir(parents=True, exist_ok=True)
    suite = unittest.TestSuite()
    patterns = ("test_restoration_inputs.py", "test_training_loss.py", "test_spatial_lora.py",
                "test_restoration_pipeline.py", "test_training_loading.py", "test_training_manifest.py",
                "test_api_server.py", "test_benchmark_restoration.py", "test_mask_roles.py")
    for pattern in patterns:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern))
    with (output_dir / "tests.txt").open("w", encoding="utf-8") as handle:
        results = unittest.TextTestRunner(stream=handle, verbosity=2).run(suite)
    test_result = dict(run=results.testsRun, failures=len(results.failures), errors=len(results.errors), skipped=len(results.skipped))
    print(json.dumps(test_result), flush=True)
    if not results.wasSuccessful():
        raise RuntimeError(f"Tests failed; inspect {output_dir / 'tests.txt'}")
    if args.tests_only:
        result = dict(status="passed", device="cpu", weights_loaded=False, tests=test_result,
                      real_dataset_rechecked=False, scope="Mask-role independence and existing CPU input/pipeline regressions",
                      prior_data_parity_report=str(OUT / "verification.json"))
        (output_dir / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return
    with (ROOT / "data/work/combined_damage_v1/paired_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "validation"]
    files = sorted({ROOT / r[k] for r in rows for k in ("clean_path", "degraded_path", "mask_path")})
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    processor = VaeImageProcessor(vae_scale_factor=8)
    sizes = Counter()
    empty_unet = Counter()
    for row in rows:
        with Image.open(ROOT / row["degraded_path"]) as source:
            condition = source.convert("RGB")
        with Image.open(ROOT / row["clean_path"]) as source:
            clean = source.convert("RGB")
        mask_path = ROOT / row["mask_path"]
        target, train_image, support, valid, fitted = _unified_sample(condition, clean, mask_path, 256, "cpu")
        work, infer_fit = TwoStageRestorationPipeline._prepare_working_image(condition, 256)
        expected = processor.preprocess(work, height=work.height, width=work.width)
        torch.testing.assert_close(train_image, expected, rtol=0, atol=0)
        assert fitted == infer_fit and target.shape == train_image.shape
        shape = (work.height // 8, work.width // 8)
        condition_mask, supervision, valid_latent = inputs.latent_masks(support, shape, valid)
        # Produce the inference mask independently through the public geometry path.
        with Image.open(mask_path) as source:
            inference_support = inputs.mask_tensor(TwoStageRestorationPipeline._mask_to_working(source, infer_fit, work.size))
        torch.testing.assert_close(support, inference_support, rtol=0, atol=0)
        expected_mask, _ = StableDiffusionXLInpaintPipeline.prepare_mask_latents(
            SimpleNamespace(vae_scale_factor=8), inference_support,
            torch.zeros(1, 4, *shape), 1, work.height, work.width, torch.float32, "cpu", None, False)
        torch.testing.assert_close(condition_mask, expected_mask, rtol=0, atol=0)
        assert (supervision * valid_latent).sum() > 0
        sizes[str(work.size)] += 1
        if condition_mask.sum() == 0:
            empty_unet[row["source_dataset"]] += 1
    for p in files:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[str(p)]
    result = dict(status="passed", device="cpu", weights_loaded=False, tests=test_result,
                  actual_validation_pairs=len(rows), resolution=256,
                  domains=dict(Counter(r["source_dataset"] for r in rows)),
                  working_sizes=dict(sizes), empty_nearest_unet_masks=dict(empty_unet),
                  image_and_unet_mask_parity="bit-exact against installed Diffusers preprocessing",
                  input_files_verified_unchanged=len(files), contract=inputs.preprocessing_contract(inputs.UNIFIED, 256),
                  limitations=["No full SDXL forward, optimizer update or restoration quality experiment",
                               "Real-data parity checked at 256; CPU synthetic cases additionally test geometry and explicit resolution transfer",
                               "Mask-conditioned inpainting still removes covered condition content; this change does not solve transparent-damage modeling"])
    (output_dir / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
