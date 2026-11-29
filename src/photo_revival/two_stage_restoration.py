# -*- coding: utf-8 -*-
"""
Two-Stage Photo Restoration Pipeline

Stage 1: Scratch/Damage Repair
  - Auto-detect scratches, cracks, and damaged regions
  - Generate automatic thin-scratch candidate masks
  - Use higher strength (0.5-0.7) to repair only masked regions

Stage 2: Fine Enhancement
  - Use full mask for global processing
  - Use lower strength (0.05-0.15) for subtle enhancement
  - Improve clarity and sharpness while preserving details
"""

import os
import sys
import gc
import math
from contextlib import nullcontext
from numbers import Integral, Real
import torch
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageOps
from datetime import datetime
from typing import Optional, Tuple, List, Dict
from pathlib import Path

from photo_revival.paths import BASE_MODELS_DIR, THIRD_PARTY_DIR, WEIGHTS_DIR
from photo_revival import restoration_inputs as inputs

try:
    import cv2
except ImportError:
    print("Warning: cv2 not found, install with: pip install opencv-python")
    cv2 = None


from photo_revival.learned_scratch_detection import LearnedScratchDetector as ScratchDetector


class TwoStageRestorationPipeline:
    """Restore damage and optionally enhance the whole photograph.

    Images keep their aspect ratio in a padded working space. Public results
    and preview masks always use the original image coordinates.
    """
    
    def __init__(
        self,
        sdxl_model_path: str,
        lora_path: Optional[str] = None,
        swinir_model_path: Optional[str] = None,
        device: str = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                print("[WARNING] CUDA not available, using CPU (will be slow)")
        
        self.device = device
        self.sdxl_model_path = sdxl_model_path
        self.lora_path = lora_path
        self.preprocessing_contract = inputs.load_preprocessing_contract(lora_path) if lora_path else None
        self.swinir_model_path = swinir_model_path
        
        self.swinir_model = None
        self.sdxl_pipe = None
        self.spatial_lora_gate = None
        self.scratch_detector = ScratchDetector()
        
        print(f"[TwoStagePipeline] Initializing on {device}...")

    @property
    def _is_cuda(self) -> bool:
        return torch.device(self.device).type == "cuda"

    @staticmethod
    def _bounded_number(name: str, value: float, low: float, high: float) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a number between {low} and {high}")
        value = float(value)
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}")
        return value

    @staticmethod
    def _positive_integer(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return int(value)

    @staticmethod
    def _prepare_working_image(image: Image.Image, target_size: int = 512):
        """Fit the longest edge to target_size, then pad right/bottom to 64."""
        return inputs.prepare_working_image(image, target_size)

    @staticmethod
    def _to_original(image: Image.Image, resized_size, original_size, *, mask=False):
        return inputs.to_original(image, resized_size, original_size, mask=mask)

    @staticmethod
    def _mask_to_working(mask: Image.Image, resized_size, working_size):
        return inputs.mask_to_working(mask, resized_size, working_size)

    @staticmethod
    def detect_preview(image: Image.Image, sensitivity: float = 0.5, target_size: int = 512):
        """Automatically detect thin scratch candidates in original coordinates.

        Shared by API preview and restoration. Detector resolution is bounded
        internally (1600 max side), independent of the diffusion target_size.
        The latter remains accepted and validated for caller compatibility.
        """
        sensitivity = TwoStageRestorationPipeline._bounded_number("sensitivity", sensitivity, 0, 1)
        TwoStageRestorationPipeline._positive_integer("target_size", target_size)
        if not isinstance(image, Image.Image):
            raise ValueError("image must be a PIL image")
        return Image.fromarray(ScratchDetector(sensitivity).detect(np.asarray(image.convert("RGB"))))
    
    def load_swinir(self):
        """Load local DiffBIR SwinIR weights once, without network fallback."""
        if self.swinir_model is not None:
            return self
        weights_path = (
            Path(self.swinir_model_path)
            if self.swinir_model_path
            else WEIGHTS_DIR / "realesrgan_s4_swinir_100k.pth"
        )
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"SwinIR weights not found: {weights_path}. "
                "Provide the local DiffBIR realesrgan_s4_swinir_100k.pth weights."
            )
        import importlib.util
        
        swinir_path = os.path.join(
            THIRD_PARTY_DIR,
            "DiffBIR",
            "diffbir",
            "model",
            "swinir.py",
        )
        spec = importlib.util.spec_from_file_location("swinir_module", swinir_path)
        swinir_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(swinir_mod)
        SwinIR = swinir_mod.SwinIR
        
        model = SwinIR(
            img_size=64,
            patch_size=1,
            in_chans=3,
            embed_dim=180,
            depths=[6, 6, 6, 6, 6, 6, 6, 6],
            num_heads=[6, 6, 6, 6, 6, 6, 6, 6],
            window_size=8,
            mlp_ratio=2,
            sf=8,
            img_range=1.0,
            upsampler="nearest+conv",
            resi_connection="1conv",
            unshuffle=True,
            unshuffle_scale=8,
        )
        
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        if isinstance(state_dict, dict) and len(state_dict) > 0:
            first_key = list(state_dict.keys())[0]
            if isinstance(first_key, str) and first_key.startswith("module."):
                state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
        
        try:
            model.load_state_dict(state_dict, strict=True)
        except (RuntimeError, TypeError) as exc:
            raise RuntimeError(
                f"SwinIR weights are incompatible with the DiffBIR architecture: {weights_path}. "
                "The small SwinIR trained by train_swinir.py requires its own architecture."
            ) from exc
        # Keep SwinIR on CPU between forwards to leave VRAM available for SDXL.
        self.swinir_model = model.eval().to("cpu")
        print("[TwoStagePipeline] SwinIR loaded")
        return self
    
    def load_sdxl(self):
        """Load local SDXL/LoRA once; a failed load never marks it as ready."""
        if self.sdxl_pipe is not None:
            return self
        if not Path(self.sdxl_model_path).is_dir():
            raise FileNotFoundError(f"Local SDXL Inpainting model not found: {self.sdxl_model_path}")
        if self.lora_path and not Path(self.lora_path).is_dir():
            raise FileNotFoundError(f"Local LoRA directory not found: {self.lora_path}")
        from diffusers import StableDiffusionXLInpaintPipeline, UNet2DConditionModel

        torch_dtype = torch.float16 if self._is_cuda else torch.float32

        # Load the largest safetensors component before the smaller components.
        # On Windows, loading this multi-GB UNet last has caused native mmap /
        # storage access violations. Passing it explicitly also prevents the
        # pipeline loader from opening the same UNet checkpoint a second time.
        unet = UNet2DConditionModel.from_pretrained(
            str(Path(self.sdxl_model_path) / "unet"),
            torch_dtype=torch_dtype,
            variant="fp16",
            local_files_only=True,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )

        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            self.sdxl_model_path,
            torch_dtype=torch_dtype,
            variant="fp16" if self._is_cuda else None,
            local_files_only=True,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            unet=unet,
        )
        
        spatial_gate = None
        if self.lora_path:
            from peft import PeftModel
            from photo_revival.spatial_lora import (
                SpatialLoRAGateController,
                checkpoint_uses_spatial_lora,
            )
            pipe.unet = PeftModel.from_pretrained(
                pipe.unet,
                self.lora_path,
                local_files_only=True,
            )
            print(f"[TwoStagePipeline] LoRA loaded from {self.lora_path}")
            if checkpoint_uses_spatial_lora(self.lora_path):
                spatial_gate = SpatialLoRAGateController(pipe.unet)
                print(
                    "[TwoStagePipeline] Spatial LoRA gate enabled "
                    f"for {spatial_gate.hook_count} projections"
                )

        try:
            if self._is_cuda:
                if self.swinir_model is not None:
                    self.swinir_model.to("cpu")
                torch.cuda.empty_cache()
                pipe.enable_model_cpu_offload(gpu_id=torch.device(self.device).index or 0)
                pipe.enable_vae_tiling()
                pipe.enable_vae_slicing()
            else:
                pipe.to(self.device)
        except Exception:
            if spatial_gate is not None:
                spatial_gate.close()
            raise
        self.sdxl_pipe = pipe
        self.spatial_lora_gate = spatial_gate
        print("[TwoStagePipeline] SDXL Inpainting loaded")
        return self
    
    def load(self, load_sdxl: bool = True):
        """Load the adapter's default components; enhancement can load SwinIR later."""
        if not self.preprocessing_contract or self.preprocessing_contract["version"] != inputs.UNIFIED:
            self.load_swinir()
        if load_sdxl:
            self.load_sdxl()
        return self

    @torch.no_grad()
    def _run_swinir_working(self, image: Image.Image) -> Image.Image:
        self.load_swinir()
        if self._is_cuda and self.sdxl_pipe is not None:
            offload = getattr(self.sdxl_pipe, "maybe_free_model_hooks", None)
            if offload is not None:
                offload()
        img_np = np.asarray(image).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(self.device)
        self.swinir_model.to(self.device)
        try:
            autocast = torch.amp.autocast("cuda") if self._is_cuda else nullcontext()
            with autocast:
                output = self.swinir_model(img_tensor)
            if tuple(output.shape) != tuple(img_tensor.shape):
                raise RuntimeError("SwinIR output dimensions do not match the configured restoration architecture")
            output_np = output.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
            return Image.fromarray((output_np * 255).clip(0, 255).round().astype(np.uint8))
        finally:
            if self._is_cuda:
                self.swinir_model.to("cpu")
                del img_tensor
                torch.cuda.empty_cache()
    
    @torch.no_grad()
    def run_swinir(self, image: Image.Image, target_size: int = 512) -> Image.Image:
        """Run SwinIR with aspect-preserving padding and original-size output."""
        working, resized_size = self._prepare_working_image(image, target_size)
        output = self._run_swinir_working(working)
        return self._to_original(output, resized_size, image.size)
    
    def detect_scratches(self, image: Image.Image, sensitivity: float = 0.5, target_size: int = 512) -> Image.Image:
        """Compatibility wrapper for the shared preview/restoration detector."""
        return self.detect_preview(image, sensitivity, target_size)

    def _stage_enabled(self, strength: float, num_inference_steps: int) -> bool:
        strength = self._bounded_number("strength", strength, 0, 1)
        steps = self._positive_integer("num_inference_steps", num_inference_steps)
        # Diffusers takes floor(steps * strength) denoising steps. A zero-step
        # request is a no-op, rather than silently increasing the user's strength.
        return strength > 0 and int(strength * steps) >= 1

    def _run_sdxl(self, image, mask, prompt, strength, seed, guidance_scale, num_inference_steps):
        guidance_scale = self._bounded_number("guidance_scale", guidance_scale, 0, 100)
        self.load_sdxl()
        generator = torch.Generator(self.device).manual_seed(seed)
        gate_context = nullcontext()
        if self.spatial_lora_gate is not None:
            from photo_revival.spatial_lora import image_mask_to_latent

            scale = int(getattr(self.sdxl_pipe, "vae_scale_factor", 8))
            latent_size = (max(1, image.height // scale), max(1, image.width // scale))
            gate_context = self.spatial_lora_gate.use_mask(image_mask_to_latent(mask, latent_size))
        try:
            with gate_context:
                result = self.sdxl_pipe(
                    prompt=prompt,
                    image=image,
                    mask_image=mask,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    height=image.height,
                    width=image.width,
                    generator=generator,
                ).images[0].convert("RGB")
            if result.size != image.size:
                raise RuntimeError("SDXL output dimensions do not match the working image")
            return result
        finally:
            if self._is_cuda:
                offload = getattr(self.sdxl_pipe, "maybe_free_model_hooks", None)
                if offload is not None:
                    offload()
                torch.cuda.empty_cache()
    
    def stage1_repair(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str = "restored old photo, repaired, clean, no scratches",
        strength: float = 0.6,
        seed: int = 42,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 25,
        *,
        writeback_mask: Optional[Image.Image] = None,
    ) -> Image.Image:
        """
        Stage 1: Repair scratches and damaged regions
        
        Uses higher strength to effectively repair damaged areas
        mask controls model generation. writeback_mask independently controls
        compositing in working coordinates; omission preserves legacy behavior.
        """
        if mask.size != image.size:
            raise ValueError("The repair mask must match the image dimensions")
        mask = mask.convert("L")
        if writeback_mask is not None:
            inputs.validate_generation_writeback(mask, writeback_mask, image.size)
        writeback_mask = mask.copy() if writeback_mask is None else writeback_mask.convert("L")
        if not self._stage_enabled(strength, num_inference_steps) or writeback_mask.getbbox() is None:
            return image.copy()
        result = self._run_sdxl(image, mask, prompt, strength, seed, guidance_scale, num_inference_steps)
        # Inpainting model outputs can modify unmasked pixels too. Composite
        # explicitly so local repair never changes the unmasked working image.
        return inputs.composite_writeback(result, image, writeback_mask)
    
    def stage2_enhance(
        self,
        image: Image.Image,
        prompt: str = "high quality restored photo, clear, sharp, natural colors",
        strength: float = 0.1,
        seed: int = 42,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 25,
    ) -> Image.Image:
        """
        Stage 2: Fine enhancement for overall quality
        
        Uses lower strength for subtle, natural enhancement
        Processes entire image with full mask
        """
        if not self._stage_enabled(strength, num_inference_steps):
            return image.copy()
        full_mask = Image.new("L", image.size, 255)
        return self._run_sdxl(image, full_mask, prompt, strength, seed, guidance_scale, num_inference_steps)
    
    def run(
        self,
        image: Image.Image,
        stage1_strength: float = 0.6,
        stage2_strength: float = 0.1,
        use_swinir: Optional[bool] = None,
        prompt_stage1: str = "restored old photo, repaired, clean, no scratches",
        prompt_stage2: str = "high quality restored photo, clear, sharp, natural colors",
        seed: int = 42,
        save_intermediates: bool = False,
        output_dir: str = "output",
        *,
        mode: str = "restore",
        guidance_scale: float = 7.5,
        num_inference_steps: int = 25,
        blend_factor: float = 1.0,
        external_mask: Optional[Image.Image] = None,
        detection_sensitivity: float = 0.5,
        target_size: Optional[int] = None,
        allow_resolution_mismatch: bool = False,
        generation_mask: Optional[Image.Image] = None,
    ) -> Dict[str, Image.Image]:
        """
        Run local repair and optional global enhancement, or SwinIR alone.

        external_mask is the original-coordinate writeback support. The optional
        generation_mask controls only model conditioning, also in original coordinates.
        When omitted, generation uses the same support, preserving prior behavior.
        Automatic masks use exactly the same path as detect_preview. Strengths
        below one denoising step are skipped. blend_factor=0 returns the original
        and 1 returns the processed result. All returned images match image.size.
        In enhance_only mode, SwinIR runs without detecting damage or using SDXL.
        """
        if mode not in {"restore", "enhance_only"}:
            raise ValueError("mode must be 'restore' or 'enhance_only'")
        if generation_mask is not None and mode != "restore":
            raise ValueError("generation_mask is only supported in restore mode")
        stage1_strength = self._bounded_number("stage1_strength", stage1_strength, 0, 1)
        stage2_strength = self._bounded_number("stage2_strength", stage2_strength, 0, 1)
        guidance_scale = self._bounded_number("guidance_scale", guidance_scale, 0, 100)
        blend_factor = self._bounded_number("blend_factor", blend_factor, 0, 1)
        detection_sensitivity = self._bounded_number("detection_sensitivity", detection_sensitivity, 0, 1)
        num_inference_steps = self._positive_integer("num_inference_steps", num_inference_steps)
        contract = self.preprocessing_contract
        unified = contract is not None and contract["version"] == inputs.UNIFIED
        if target_size is None:
            target_size = contract["training_resolution"] if unified else 512
        if unified and mode == "restore":
            if target_size != contract["training_resolution"] and not allow_resolution_mismatch:
                raise ValueError("target_size differs from LoRA training resolution; explicitly set allow_resolution_mismatch=True for a transfer experiment")
            if use_swinir:
                raise ValueError("aspect_pad_v1 LoRA expects the original condition image; set use_swinir=False")
        if use_swinir is None:
            use_swinir = not unified
        # New versioned adapters use the same orientation convention as training.
        if unified:
            image = ImageOps.exif_transpose(image)
            if external_mask is not None:
                external_mask = ImageOps.exif_transpose(external_mask)
            if generation_mask is not None:
                if not isinstance(generation_mask, Image.Image):
                    raise ValueError("generation_mask must be a PIL image")
                generation_mask = ImageOps.exif_transpose(generation_mask)
        working, resized_size = self._prepare_working_image(image, target_size)
        original = image.convert("RGB")
        if external_mask is not None:
            if not isinstance(external_mask, Image.Image) or external_mask.size != original.size:
                raise ValueError("external_mask must be a PIL image with the original image dimensions")
            external_mask = external_mask.convert("L")

        # Resolve and validate role-specific masks before loading optional models.
        original_writeback_mask = original_generation_mask = None
        if mode == "restore":
            original_writeback_mask = external_mask if external_mask is not None else self.detect_preview(
                original, sensitivity=detection_sensitivity, target_size=target_size)
            original_generation_mask = original_writeback_mask.copy() if generation_mask is None else generation_mask
            if generation_mask is not None:
                inputs.validate_generation_writeback(original_generation_mask, original_writeback_mask, original.size)

        run_swinir = use_swinir or mode == "enhance_only"
        if run_swinir:
            working = self._run_swinir_working(working)
            baseline = self._to_original(working, resized_size, original.size)
        else:
            # Preserve the exact original pixels outside local repair, rather
            # than returning a downsampled/upsampled copy of undamaged regions.
            baseline = original.copy()
        results = {"swinir": baseline}

        if mode == "enhance_only":
            results["scratch_mask"] = Image.new("L", original.size, 0)
            results["stage1_repaired"] = baseline.copy()
            results["stage2_enhanced"] = baseline.copy()
        else:
            working_generation_mask = self._mask_to_working(original_generation_mask, resized_size, working.size)
            working_writeback_mask = self._mask_to_working(original_writeback_mask, resized_size, working.size)
            results["scratch_mask"] = original_writeback_mask.copy()
            if generation_mask is not None:
                results["generation_mask"] = original_generation_mask.copy()
            repair_enabled = self._stage_enabled(stage1_strength, num_inference_steps) and working_writeback_mask.getbbox() is not None
            repaired = self.stage1_repair(
                working, working_generation_mask, prompt_stage1, stage1_strength, seed,
                guidance_scale=guidance_scale, num_inference_steps=num_inference_steps,
                writeback_mask=working_writeback_mask if generation_mask is not None else None,
            )
            if repair_enabled:
                projected = self._to_original(repaired, resized_size, original.size)
                results["stage1_repaired"] = inputs.composite_writeback(projected, baseline, original_writeback_mask)
            else:
                results["stage1_repaired"] = baseline.copy()
            if self._stage_enabled(stage2_strength, num_inference_steps):
                enhanced = self.stage2_enhance(
                    repaired, prompt_stage2, stage2_strength, seed,
                    guidance_scale=guidance_scale, num_inference_steps=num_inference_steps,
                )
                results["stage2_enhanced"] = self._to_original(enhanced, resized_size, original.size)
            else:
                results["stage2_enhanced"] = results["stage1_repaired"].copy()
        results["final"] = Image.blend(original, results["stage2_enhanced"], blend_factor)
        
        if save_intermediates:
            os.makedirs(output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for name, img in results.items():
                suffix = "png" if name.endswith("_mask") else "jpg"
                path = os.path.join(output_dir, f"{timestamp}_{name}.{suffix}")
                if suffix == "png":
                    img.save(path, "PNG")
                else:
                    img.save(path, "JPEG", quality=95)
            print(f"\n[Output] Results saved to {output_dir}")
        
        print("[TwoStagePipeline] Done!")
        
        return results
    
    def cleanup(self):
        """Free GPU memory"""
        if self.swinir_model is not None:
            del self.swinir_model
            self.swinir_model = None
        if self.spatial_lora_gate is not None:
            self.spatial_lora_gate.close()
            self.spatial_lora_gate = None
        if self.sdxl_pipe is not None:
            offload = getattr(self.sdxl_pipe, "maybe_free_model_hooks", None)
            if offload is not None:
                offload()
            del self.sdxl_pipe
            self.sdxl_pipe = None
        torch.cuda.empty_cache()
        gc.collect()
        print("[TwoStagePipeline] Memory cleaned up")


def evaluate_two_stage(
    pipeline: TwoStageRestorationPipeline,
    test_pairs: List[Tuple[str, str]],
    stage1_strengths: List[float] = [0.5, 0.6, 0.7],
    stage2_strengths: List[float] = [0.05, 0.1, 0.15],
    seed: int = 42,
) -> Dict:
    """
    Evaluate two-stage pipeline with different strength combinations
    
    Args:
        pipeline: TwoStageRestorationPipeline instance
        test_pairs: List of (degraded_path, clean_path) tuples
        stage1_strengths: List of strengths to try for Stage 1
        stage2_strengths: List of strengths to try for Stage 2
        seed: Random seed
        
    Returns:
        Dictionary with evaluation results
    """
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    
    results = {}
    
    for s1 in stage1_strengths:
        for s2 in stage2_strengths:
            key = f"s1={s1}_s2={s2}"
            metrics = {"psnr": [], "ssim": []}
            
            print(f"\n[Evaluating] Stage1={s1}, Stage2={s2}")
            
            for degraded_path, clean_path in test_pairs:
                try:
                    degraded = Image.open(degraded_path).convert("RGB")
                    clean = Image.open(clean_path).convert("RGB").resize((512, 512), Image.LANCZOS)
                    
                    result = pipeline.run(
                        degraded,
                        stage1_strength=s1,
                        stage2_strength=s2,
                        use_swinir=True,
                        seed=seed,
                    )
                    
                    final = result["final"].resize((512, 512), Image.LANCZOS)
                    
                    clean_arr = np.array(clean)
                    final_arr = np.array(final)
                    
                    metrics["psnr"].append(psnr(clean_arr, final_arr))
                    metrics["ssim"].append(ssim(clean_arr, final_arr, channel_axis=2))
                    
                except Exception as e:
                    print(f"  Error: {e}")
                    continue
            
            if metrics["psnr"]:
                results[key] = {
                    "stage1_strength": s1,
                    "stage2_strength": s2,
                    "psnr": float(np.mean(metrics["psnr"])),
                    "ssim": float(np.mean(metrics["ssim"])),
                }
                print(f"  PSNR={results[key]['psnr']:.2f}, SSIM={results[key]['ssim']:.4f}")
    
    if results:
        best_key = max(results, key=lambda k: results[k]["psnr"])
        print(f"\n[Best] {best_key}: PSNR={results[best_key]['psnr']:.2f}, SSIM={results[best_key]['ssim']:.4f}")
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Two-Stage Photo Restoration Pipeline")
    parser.add_argument("--input", type=str, required=True, help="Input image or directory")
    parser.add_argument("--output", type=str, required=True, help="Output image or directory")
    parser.add_argument("--sdxl_model", type=str, 
                        default=str(BASE_MODELS_DIR / "AI-ModelScope" / "stable-diffusion-xl-1___0-inpainting-0___1"),
                        help="Path to SDXL Inpainting model")
    parser.add_argument("--lora", type=str, default=None, help="Path to LoRA weights")
    parser.add_argument("--swinir", type=str, default=None, help="Path to SwinIR weights")
    parser.add_argument("--stage1_strength", type=float, default=0.6, 
                        help="Stage 1 strength (scratch repair, 0.5-0.7)")
    parser.add_argument("--stage2_strength", type=float, default=0.1,
                        help="Stage 2 strength (fine enhancement, 0.05-0.15)")
    parser.add_argument("--skip_swinir", action="store_true", help="Skip SwinIR preprocessing")
    parser.add_argument("--target-size", type=int, default=None,
                        help="Defaults to the versioned adapter's training resolution, otherwise 512")
    parser.add_argument("--allow-resolution-mismatch", action="store_true",
                        help="Explicitly allow inference at a different resolution from a new adapter's training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save_intermediates", action="store_true", help="Save intermediate results")
    
    args = parser.parse_args()
    
    pipeline = TwoStageRestorationPipeline(
        sdxl_model_path=args.sdxl_model,
        lora_path=args.lora,
        swinir_model_path=args.swinir,
    )
    pipeline.load()
    
    if os.path.isfile(args.input):
        image = Image.open(args.input).convert("RGB")
        
        results = pipeline.run(
            image,
            stage1_strength=args.stage1_strength,
            stage2_strength=args.stage2_strength,
            use_swinir=False if args.skip_swinir else None,
            target_size=args.target_size,
            allow_resolution_mismatch=args.allow_resolution_mismatch,
            seed=args.seed,
            save_intermediates=args.save_intermediates,
            output_dir=os.path.dirname(args.output) or "output",
        )
        
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        results["final"].save(args.output, "JPEG", quality=95)
        
        if args.save_intermediates:
            base = os.path.splitext(args.output)[0]
            results["swinir"].save(f"{base}_swinir.jpg", "JPEG", quality=95)
            results["scratch_mask"].save(f"{base}_mask.jpg")
            results["stage1_repaired"].save(f"{base}_stage1.jpg", "JPEG", quality=95)
        
        print(f"\nResults saved to {args.output}")
    
    elif os.path.isdir(args.input):
        os.makedirs(args.output, exist_ok=True)
        
        files = []
        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            files.extend(Path(args.input).glob(f"*{ext}"))
            files.extend(Path(args.input).glob(f"*{ext.upper()}"))
        files = sorted(set(files))
        
        print(f"Found {len(files)} images to process")
        
        for idx, file_path in enumerate(files):
            print(f"\n[{idx+1}/{len(files)}] Processing: {file_path.name}")
            
            try:
                image = Image.open(file_path).convert("RGB")
                
                results = pipeline.run(
                    image,
                    stage1_strength=args.stage1_strength,
                    stage2_strength=args.stage2_strength,
                    use_swinir=False if args.skip_swinir else None,
                    target_size=args.target_size,
                    allow_resolution_mismatch=args.allow_resolution_mismatch,
                    seed=args.seed,
                )
                
                output_path = os.path.join(args.output, f"{file_path.stem}_restored.jpg")
                results["final"].save(output_path, "JPEG", quality=95)
                
            except Exception as e:
                print(f"Error: {e}")
                continue
        
        print(f"\nBatch processing done! Results saved to {args.output}")
    
    else:
        print(f"Error: Input path does not exist: {args.input}")
        sys.exit(1)
    
    pipeline.cleanup()
    print("\nDone!")


if __name__ == "__main__":
    main()
