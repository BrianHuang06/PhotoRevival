"""Recovered SDXL + LoRA mainline, BF16 training; legacy FP16 source preserved.
Derived 2026-11-09 from lora_trainer.py SHA256 610647ab4e53b73d4fedd344f879aa445a6ae3014cae92d1c8410a8556790997.
No Telea/A fallback. Full-model validation awaits restored base weights.
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm

from photo_revival.training.common import EMAModel, log, min_snr_weight, set_seed, ssim_loss
from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig as TrainingConfig
from photo_revival.training.precision import validate_precision, training_autocast
from photo_revival.training.preprocessing import TrainingSample
from photo_revival import restoration_inputs as inputs
from photo_revival.spatial_lora import (
    SpatialLoRAGateController,
    checkpoint_uses_spatial_lora,
    image_mask_to_latent,
    load_adapter_metadata,
    lora_target_modules,
    resize_binary_mask,
    save_adapter_metadata,
)


def _load_inpaint_pipeline(config: TrainingConfig):
    """Load the large UNet first, then inject it while assembling SDXL.

    This fixes the loading order for the Windows safetensors access violation
    observed when the large UNet was loaded after the other components.
    Neither loader moves model weights to CUDA; callers control placement.
    """
    from diffusers import StableDiffusionXLInpaintPipeline, UNet2DConditionModel

    loading_kwargs = {
        "torch_dtype": torch.bfloat16 if config.precision == "bf16" else torch.float32,
        "variant": config.weight_variant,
        "local_files_only": True,
        "low_cpu_mem_usage": True,
        "use_safetensors": True,
    }
    log("Loading SDXL UNet before the other pipeline components")
    unet = UNet2DConditionModel.from_pretrained(
        str(Path(config.base_model) / "unet"), **loading_kwargs
    )
    log("SDXL UNet loaded; assembling the remaining pipeline components")
    try:
        return StableDiffusionXLInpaintPipeline.from_pretrained(
            config.base_model, unet=unet, **loading_kwargs
        )
    except Exception:
        # Do not return a partial pipeline or let callers report a successful load.
        del unet
        gc.collect()
        raise


def _image_tensor(image: Image.Image, resolution: int, device: str) -> torch.Tensor:
    image = ImageOps.exif_transpose(image).resize((resolution, resolution), Image.Resampling.LANCZOS)
    values = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)


def _mask_tensor(mask_path: Path | None, resolution: int, device: str) -> torch.Tensor:
    if mask_path is None:
        return torch.ones(1, 1, resolution, resolution, device=device, dtype=torch.float16)
    image = ImageOps.exif_transpose(Image.open(mask_path)).convert("L").resize(
        (resolution, resolution), Image.Resampling.NEAREST
    )
    values = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(values).unsqueeze(0).unsqueeze(0).to(device, dtype=torch.float16)


def _save_checkpoint(unet, path, config, target_modules):
    unet.save_pretrained(path)
    save_adapter_metadata(path, config.spatial_lora, target_modules)
    inputs.save_preprocessing_contract(path, config.preprocessing_version, config.resolution)


def _unified_sample(condition_image, clean_image, mask_path, resolution, device, flip=False):
    condition_image = ImageOps.exif_transpose(condition_image).convert("RGB")
    clean_image = ImageOps.exif_transpose(clean_image).convert("RGB")
    if mask_path is None:
        mask = Image.new("L", condition_image.size, 255)
    else:
        with Image.open(mask_path) as source:
            mask = ImageOps.exif_transpose(source).convert("L")
    # Flip content before padding: right/bottom padding stays right/bottom.
    if flip:
        condition_image, clean_image, mask = map(ImageOps.mirror, (condition_image, clean_image, mask))
    work, target, support, valid, fitted = inputs.prepare_pair(
        condition_image, clean_image, mask, resolution,
    )
    return (inputs.image_tensor(target, device), inputs.image_tensor(work, device),
            inputs.mask_tensor(support, device), inputs.mask_tensor(valid, device), fitted)


def _load_lpips(device: str):
    import lpips

    model = lpips.LPIPS(net="alex").to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def _build_optimizer(model, config: TrainingConfig):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if config.use_8bit_adam:
        try:
            import bitsandbytes as bnb

            log("Using 8-bit AdamW")
            return bnb.optim.AdamW8bit(
                parameters,
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
        except ImportError:
            log("bitsandbytes is unavailable; using torch AdamW", "WARN")
    return torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def _training_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    noisy_latent: torch.Tensor,
    clean_image: torch.Tensor,
    timesteps: torch.Tensor,
    noise_scheduler,
    vae,
    vae_scaling_factor: float,
    config: TrainingConfig,
    lpips_model,
    latent_mask: torch.Tensor | None = None,
    valid_latent_mask: torch.Tensor | None = None,
    image_content_size: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Noise loss; the historical latent_mask argument means LOSS supervision only.

    UNet conditioning and final compositing masks must never be passed here.
    """
    pixel_mse = F.mse_loss(prediction.float(), target.float(), reduction="none").mean(dim=1)
    valid = torch.ones_like(pixel_mse)
    if valid_latent_mask is not None:
        valid = valid_latent_mask.to(device=prediction.device, dtype=pixel_mse.dtype)[:, 0]
        if valid.shape != pixel_mse.shape or not torch.isfinite(valid).all() or (valid < 0).any() or (valid > 1).any():
            raise ValueError("valid latent weights must match the prediction and lie in [0,1]")
        if (valid.sum(dim=(1, 2)) <= 0).any():
            raise ValueError("Each sample needs valid image content")
    values: dict[str, float] = {}
    if config.mask_normalized_loss:
        if latent_mask is None:
            raise ValueError("mask-normalized loss requires a latent damage mask")
        mask = resize_binary_mask(latent_mask, prediction.shape[-2:]).to(
            device=prediction.device, dtype=pixel_mse.dtype
        )[:, 0]
        if mask.shape[0] == 1 and prediction.shape[0] > 1:
            mask = mask.expand(prediction.shape[0], -1, -1)
        if mask.shape[0] != prediction.shape[0]:
            raise ValueError("latent mask batch size does not match the prediction")
        damage_weights = mask * valid
        damage_pixels = damage_weights.sum(dim=(1, 2))
        if bool((damage_pixels <= 0).any()):
            raise ValueError("mask-normalized loss requires a nonempty damage mask per sample")
        damage_mse = (pixel_mse * damage_weights).sum(dim=(1, 2)) / damage_pixels

        # A one-latent-pixel ring teaches boundary continuity without letting
        # the much larger intact region dominate the local restoration signal.
        dilated = F.max_pool2d(mask.unsqueeze(1), kernel_size=3, stride=1, padding=1)[:, 0]
        context_mask = (dilated - mask).clamp_min(0) * valid
        context_pixels = context_mask.sum(dim=(1, 2))
        context_mse = (pixel_mse * context_mask).sum(dim=(1, 2)) / context_pixels.clamp_min(1e-8)
        context_mse = torch.where(context_pixels > 0, context_mse, torch.zeros_like(context_mse))
        per_sample_mse = damage_mse + config.mask_context_weight * context_mse
        values.update(
            damage_mse=float(damage_mse.mean().detach()),
            context_mse=float(context_mse.mean().detach()),
            latent_mask_coverage=float(mask.mean().detach()),
        )
    else:
        per_sample_mse = (pixel_mse * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2))
    weights = min_snr_weight(noise_scheduler, timesteps, config.snr_gamma)
    mse = (per_sample_mse * weights).mean()
    total = config.mse_weight * mse
    values["mse"] = float(mse.detach())

    if config.lpips_weight <= 0 and config.ssim_weight <= 0:
        return total, values
    if noise_scheduler.config.prediction_type != "epsilon":
        raise ValueError("Image-space losses currently require epsilon prediction")

    alpha = noise_scheduler.alphas_cumprod.to(noisy_latent.device)[timesteps]
    alpha = alpha.to(noisy_latent.dtype).view(-1, 1, 1, 1)
    predicted_clean_latent = (
        noisy_latent - (1 - alpha).sqrt() * prediction
    ) / alpha.sqrt().clamp_min(1e-6)
    predicted_image = vae.decode((predicted_clean_latent / vae_scaling_factor).to(vae.dtype)).sample.clamp(-1, 1)
    if image_content_size is not None:
        width, height = image_content_size
        predicted_image = predicted_image[..., :height, :width]
        clean_image = clean_image[..., :height, :width]

    if config.lpips_weight > 0:
        lpips_value = lpips_model(predicted_image.float(), clean_image.float()).mean()
        total = total + config.lpips_weight * lpips_value
        values["lpips"] = float(lpips_value.detach())
    if config.ssim_weight > 0:
        ssim_value = ssim_loss(predicted_image.float(), clean_image.float())
        total = total + config.ssim_weight * ssim_value
        values["ssim"] = float(ssim_value.detach())
    return total, values


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    samples: list[TrainingSample],
    config: TrainingConfig,
) -> dict[str, float]:
    from peft import PeftModel
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    pipe = _load_inpaint_pipeline(config)
    pipe.unet = PeftModel.from_pretrained(pipe.unet, checkpoint_path, local_files_only=True)
    checkpoint_spatial = checkpoint_uses_spatial_lora(checkpoint_path)
    if checkpoint_spatial != config.spatial_lora:
        raise ValueError("Checkpoint spatial-LoRA metadata does not match the training configuration")
    gate_controller = SpatialLoRAGateController(pipe.unet) if checkpoint_spatial else None
    pipe.enable_model_cpu_offload()

    psnr_values = []
    ssim_values = []
    for condition_path, clean_path, mask_path, _ in samples:
        unified = config.preprocessing_version == inputs.UNIFIED
        condition_source = Image.open(condition_path).convert("RGB")
        clean_source = Image.open(clean_path).convert("RGB")
        mask_source = None if mask_path is None else Image.open(mask_path).convert("L")
        if unified:
            condition_source = ImageOps.exif_transpose(condition_source)
            clean_source = ImageOps.exif_transpose(clean_source)
            mask_source = (Image.new("L", condition_source.size, 255) if mask_source is None
                           else ImageOps.exif_transpose(mask_source))
            condition, clean, mask, _, fitted = inputs.prepare_pair(
                condition_source, clean_source, mask_source, config.resolution)
        else:
            condition = condition_source.resize((config.resolution, config.resolution), Image.Resampling.LANCZOS)
            clean = clean_source.resize(condition.size, Image.Resampling.LANCZOS)
            mask = (Image.new("L", condition.size, 255) if mask_source is None
                    else mask_source.resize(condition.size, Image.Resampling.NEAREST))
        generator = torch.Generator().manual_seed(config.seed)
        latent_mask = image_mask_to_latent(
            mask,
            (condition.height // pipe.vae_scale_factor, condition.width // pipe.vae_scale_factor),
        )
        gate_context = gate_controller.use_mask(latent_mask) if gate_controller else nullcontext()
        with gate_context:
            restored = pipe(
                prompt=config.prompt,
                image=condition,
                mask_image=mask,
                height=condition.height,
                width=condition.width,
                strength=0.2,
                num_inference_steps=25,
                generator=generator,
            ).images[0]
        if unified:
            working_writeback_mask = mask
            restored = inputs.composite_writeback(restored, condition, working_writeback_mask)
            restored = inputs.to_original(restored, fitted, condition_source.size)
            original_writeback_mask = mask_source
            restored = inputs.composite_writeback(restored, condition_source, original_writeback_mask)
            clean = clean_source
        clean_values = np.asarray(clean)
        restored_values = np.asarray(restored)
        psnr_values.append(peak_signal_noise_ratio(clean_values, restored_values, data_range=255))
        ssim_values.append(
            structural_similarity(clean_values, restored_values, channel_axis=2, data_range=255)
        )

    if gate_controller:
        gate_controller.close()
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
    }


def train_lora(
    train_samples: list[TrainingSample],
    validation_samples: list[TrainingSample],
    config: TrainingConfig,
) -> Path:
    from diffusers import DDPMScheduler
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, PeftModel, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("Unified LoRA training currently requires CUDA")
    config.validate()
    validate_precision(config.precision)
    if config.resume_from:
        inputs.validate_resume_contract(config.resume_from, config.preprocessing_version, config.resolution)
    if not train_samples:
        raise ValueError("No train samples")
    if config.manifest and any(sample[2] is None for sample in train_samples + validation_samples):
        raise ValueError("Manifest restoration requires a trusted external mask for every sample")
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / "config.json")

    if config.resume_from:
        resume_metadata = load_adapter_metadata(config.resume_from)
        resume_spatial = bool(resume_metadata and resume_metadata["spatial_lora"])
        if resume_spatial != config.spatial_lora:
            raise ValueError("--resume-from adapter and current spatial_lora setting do not match")

    target_modules = lora_target_modules(config.spatial_lora, config.lora_targets)
    if config.resume_from and resume_metadata:
        if config.lora_targets != "auto" and resume_metadata["target_modules"] != target_modules:
            raise ValueError("--resume-from adapter and current lora_targets setting do not match")
        target_modules = resume_metadata["target_modules"]

    log("Loading SDXL inpainting pipeline")
    pipe = _load_inpaint_pipeline(config)
    if config.resume_from:
        log(f"Resuming trainable LoRA from {config.resume_from}")
        unet = PeftModel.from_pretrained(
            pipe.unet,
            config.resume_from,
            is_trainable=True,
            local_files_only=True,
        )
    else:
        unet = get_peft_model(
            pipe.unet,
            LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=target_modules,
                bias="none",
            ),
        )
    trainable_parameter_count = sum(
        parameter.numel() for parameter in unet.parameters() if parameter.requires_grad
    )
    total_parameter_count = sum(parameter.numel() for parameter in unet.parameters())
    gate_controller = SpatialLoRAGateController(unet) if config.spatial_lora else None
    if config.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    # Frozen backbone uses configured precision; trainable LoRA master weights stay FP32.
    for parameter in unet.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    if any("lora_" not in name for name, p in unet.named_parameters() if p.requires_grad):
        raise RuntimeError("Only LoRA parameters may be trainable on the mainline")

    device = "cuda"
    unet = unet.to(device)
    # SDXL's original VAE can overflow in fp16 even when the UNet is stable.
    pipe.vae = pipe.vae.to(device=device, dtype=torch.float32).eval()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    for parameter in pipe.vae.parameters():
        parameter.requires_grad = False
    scaling_factor = pipe.vae.config.scaling_factor

    optimizer = _build_optimizer(unet, config)
    updates_per_epoch = math.ceil(len(train_samples) / config.gradient_accumulation)
    total_updates = max(1, updates_per_epoch * (config.epochs - config.start_epoch))
    if config.max_train_steps is not None:
        total_updates = min(total_updates, config.max_train_steps)
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=0 if config.smoke else min(config.warmup_steps, max(0, total_updates - 1)),
        num_training_steps=total_updates,
    )
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    if noise_scheduler.config.prediction_type not in {"epsilon", "v_prediction"}:
        raise ValueError(f"Unsupported prediction type: {noise_scheduler.config.prediction_type}")
    with torch.no_grad():
        prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(
            config.prompt,
            device="cpu",
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
        prompt_embeds = prompt_embeds.to(device)
        pooled_embeds = pooled_embeds.to(device)
    # Encoding once is sufficient for the fixed prompt; release these large CPU models.
    pipe.text_encoder = None
    pipe.text_encoder_2 = None
    gc.collect()
    lpips_model = _load_lpips(device) if config.lpips_weight > 0 else None
    ema = EMAModel(unet, config.ema_decay) if config.use_ema else None
    # BF16/FP32 need no GradScaler. Nonfinite gradients fail before optimizer.step().
    optimizer.zero_grad()

    # Adapter variants allocate different numbers of randomly initialized weights.
    # Reset after every model component is built so architecture comparisons share
    # the same shuffle, augmentation, VAE sampling, diffusion noise, and timesteps.
    set_seed(config.seed)
    log(f"Training random state reset after adapter initialization (seed={config.seed})")

    best_psnr = float("-inf")
    patience_count = 0
    history = []
    optimizer_steps = 0
    checkpoint_steps = set(config.checkpoint_steps)
    saved_optimizer_step_checkpoints = []
    skipped_overflow_updates = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    training_peak_allocated = 0
    training_peak_reserved = 0
    training_started = time.perf_counter()
    memory_trace_path = output_dir / "training_memory.jsonl"

    def trace_memory(stage, epoch=None, sample_index=None, **metrics):
        if not config.memory_profile:
            return
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        record = {
            "stage": stage, "epoch": epoch, "sample_index": sample_index,
            "optimizer_steps": optimizer_steps,
            "elapsed_seconds": time.perf_counter() - training_started,
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "cuda_free_bytes": free, "cuda_total_bytes": total,
            **metrics,
        }
        with memory_trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    trace_memory("training_ready")
    reached_step_limit = False
    log(
        f"Training {len(train_samples)} pairs with preprocessor={config.preprocessor}, "
        f"mask={config.mask_mode}"
    )
    log(
        "LoRA variant: spatial binary gate "
        f"({gate_controller.hook_count} gated projections)"
        if gate_controller
        else "LoRA variant: standard"
    )
    log(
        f"Trainable parameters: {trainable_parameter_count:,} / {total_parameter_count:,}"
    )
    log(
        f"Loss weights: MSE={config.mse_weight}, LPIPS={config.lpips_weight}, "
        f"SSIM={config.ssim_weight}"
    )
    log(
        f"Diffusion loss: {'damage-normalized' if config.mask_normalized_loss else 'full-image'}"
        + (f", context ring={config.mask_context_weight}" if config.mask_normalized_loss else "")
    )

    for epoch in range(config.start_epoch, config.epochs):
        unet.train()
        # A local shuffler prevents model-side dropout from changing later epoch
        # sample order when two adapter architectures consume different RNG counts.
        epoch_samples = list(train_samples)
        random.Random(config.seed + epoch).shuffle(epoch_samples)
        epoch_loss = 0.0
        successful_steps = 0
        progress = tqdm(enumerate(epoch_samples, start=1), total=len(epoch_samples), desc=f"Epoch {epoch + 1}")
        for sample_index, (condition_path, clean_path, mask_path, name) in progress:
            try:
                # Reset before all sample stochasticity. Extra LoRA modules may use
                # more dropout draws during forward, but cannot alter the next
                # sample's flip, VAE latent, diffusion noise, or timestep.
                sample_seed = (config.seed + epoch * len(epoch_samples) + sample_index) % (2 ** 32)
                set_seed(sample_seed)
                clean_image = Image.open(clean_path).convert("RGB")
                condition_image = Image.open(condition_path).convert("RGB")
                flip = random.random() < 0.5
                valid_tensor, content_size = None, None
                if config.preprocessing_version == inputs.UNIFIED:
                    clean_tensor, condition_tensor, mask_tensor, valid_tensor, content_size = _unified_sample(
                        condition_image, clean_image, mask_path, config.resolution, device, flip)
                else:
                    mask_tensor = _mask_tensor(mask_path, config.resolution, device)
                    clean_tensor = _image_tensor(clean_image, config.resolution, device)
                    condition_tensor = _image_tensor(condition_image, config.resolution, device)
                    if flip:
                        clean_tensor = torch.flip(clean_tensor, dims=(3,))
                        condition_tensor = torch.flip(condition_tensor, dims=(3,))
                        mask_tensor = torch.flip(mask_tensor, dims=(3,))

                # No expansion by default. Keep the roles explicit so changing
                # conditioning later cannot silently expand the training labels.
                generation_support = mask_tensor
                loss_support = mask_tensor
                masked_condition = condition_tensor * (generation_support < 0.5)
                with torch.no_grad():
                    clean_latent = (pipe.vae.encode(clean_tensor).latent_dist.sample() * scaling_factor).float()
                    condition_latent = (pipe.vae.encode(masked_condition).latent_dist.sample() * scaling_factor).float()
                    if not torch.isfinite(clean_latent).all() or not torch.isfinite(condition_latent).all():
                        raise RuntimeError("VAE produced nonfinite latents")
                trace_memory("after_vae_encode", epoch, sample_index)

                noise = torch.randn_like(clean_latent)
                if config.noise_offset > 0:
                    noise += config.noise_offset * torch.randn(
                        noise.shape[0], noise.shape[1], 1, 1, device=device
                    )
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (clean_latent.shape[0],),
                    device=device,
                )
                noisy_latent = noise_scheduler.add_noise(clean_latent, noise, timesteps)
                valid_latent_mask = None
                if config.preprocessing_version == inputs.UNIFIED:
                    mask_roles = inputs.build_latent_mask_roles(
                        generation_support=generation_support, loss_support=loss_support,
                        size=clean_latent.shape[-2:], valid=valid_tensor)
                    unet_mask = mask_roles.unet_input.to(dtype=clean_latent.dtype)
                    supervision_mask = mask_roles.loss_supervision.to(dtype=clean_latent.dtype)
                    gate_mask = mask_roles.spatial_gate.to(dtype=clean_latent.dtype)
                    valid_latent_mask = mask_roles.valid_content
                else:
                    supervision_mask = resize_binary_mask(mask_tensor, clean_latent.shape[-2:]).to(
                        device=device, dtype=clean_latent.dtype)
                    unet_mask = supervision_mask
                    gate_mask = supervision_mask
                height, width = clean_tensor.shape[-2:]
                time_ids = torch.tensor([[height, width, 0, 0, height, width]], device=device, dtype=prompt_embeds.dtype)

                gate_context = gate_controller.use_mask(gate_mask) if gate_controller else nullcontext()
                # Keep the gate active through backward: gradient checkpointing
                # recomputes LoRA forwards during the backward pass.
                with gate_context:
                    with training_autocast(config.precision):
                        # Diffusers inpainting order: noisy latents, mask, masked-image latents.
                        model_input = torch.cat([noisy_latent, unet_mask, condition_latent], dim=1)
                        prediction = unet(
                            model_input,
                            timesteps,
                            encoder_hidden_states=prompt_embeds,
                            added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": time_ids},
                        ).sample
                    trace_memory("after_unet_forward", epoch, sample_index,
                                 prediction_dtype=str(prediction.dtype), input_shape=list(model_input.shape))
                    target = (
                        noise
                        if noise_scheduler.config.prediction_type == "epsilon"
                        else noise_scheduler.get_velocity(clean_latent, noise, timesteps)
                    )
                    loss, loss_values = _training_loss(
                        prediction,
                        target,
                        noisy_latent,
                        clean_tensor,
                        timesteps,
                        noise_scheduler,
                        pipe.vae,
                        scaling_factor,
                        config,
                        lpips_model,
                        supervision_mask,
                        valid_latent_mask,
                        content_size,
                    )

                    if not torch.isfinite(loss):
                        raise RuntimeError("Training loss is not finite")
                    group_start = ((sample_index - 1) // config.gradient_accumulation) * config.gradient_accumulation
                    group_size = min(config.gradient_accumulation, len(epoch_samples) - group_start)
                    (loss / group_size).backward()
                    trace_memory("after_backward", epoch, sample_index, loss=float(loss.detach()), loss_dtype=str(loss.dtype))
                should_update = (
                    sample_index % config.gradient_accumulation == 0
                    or sample_index == len(epoch_samples)
                )
                if should_update:
                    gradient_norm = torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                    finite_gradients = bool(torch.isfinite(gradient_norm))
                    if not finite_gradients:
                        raise RuntimeError("Nonfinite LoRA gradients; no optimizer update was performed")
                    optimizer.step()
                    optimizer.zero_grad()
                    if finite_gradients:
                        lr_scheduler.step()
                        optimizer_steps += 1
                        trace_memory("after_optimizer_step", epoch, sample_index,
                                     gradient_norm=float(gradient_norm.detach()))
                        if ema:
                            ema.update(unet)
                        if optimizer_steps in checkpoint_steps:
                            checkpoint_backup = ema.apply(unet) if ema else None
                            step_checkpoint = output_dir / f"step{optimizer_steps}"
                            _save_checkpoint(unet, step_checkpoint, config, target_modules)
                            if ema and checkpoint_backup is not None:
                                ema.restore(unet, checkpoint_backup)
                            saved_optimizer_step_checkpoints.append(optimizer_steps)
                            log(f"Optimizer-step checkpoint saved: {step_checkpoint}")


                loss_value = float(loss.detach())
                epoch_loss += loss_value
                successful_steps += 1
                progress.set_postfix(loss=f"{loss_value:.4f}", **loss_values)
                if config.max_train_steps is not None and optimizer_steps >= config.max_train_steps:
                    reached_step_limit = True
                    break
            except RuntimeError as error:
                if config.memory_profile:
                    # Record allocator state before clearing OOM leftovers.
                    (output_dir / "training_failure.json").write_text(json.dumps({
                        "error": str(error), "optimizer_steps": optimizer_steps,
                        "epoch": epoch, "sample_index": sample_index,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    }, indent=2), encoding="utf-8")
                if "out of memory" in str(error).lower():
                    optimizer.zero_grad()
                    torch.cuda.empty_cache()
                log(f"Training step failed for {name}: {error}", "ERROR")
                raise

        if successful_steps == 0:
            raise RuntimeError("Every training step failed; inspect the preceding warnings")
        average_loss = epoch_loss / successful_steps
        history.append({"epoch": epoch + 1, "loss": average_loss, "steps": successful_steps,
                        "optimizer_steps": optimizer_steps})
        with (output_dir / "loss_log.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, ensure_ascii=False, indent=2)
        log(f"Epoch {epoch + 1}: loss={average_loss:.6f}")

        training_peak_allocated = max(training_peak_allocated, torch.cuda.max_memory_allocated())
        training_peak_reserved = max(training_peak_reserved, torch.cuda.max_memory_reserved())
        should_save = (epoch + 1) % config.save_every == 0
        should_evaluate = (not config.smoke) and validation_samples and (epoch + 1) % config.eval_every == 0
        if should_save or should_evaluate:
            backup = ema.apply(unet) if ema else None
            checkpoint = output_dir / f"epoch{epoch + 1}"
            _save_checkpoint(unet, checkpoint, config, target_modules)
            if should_evaluate:
                unet.to("cpu")
                torch.cuda.empty_cache()
                metrics = evaluate_checkpoint(checkpoint, validation_samples, config)
                unet.to(device)
                torch.cuda.reset_peak_memory_stats()
                log(f"Evaluation: PSNR={metrics['psnr']:.2f}, SSIM={metrics['ssim']:.4f}")
                if metrics["psnr"] > best_psnr:
                    best_psnr = metrics["psnr"]
                    _save_checkpoint(unet, output_dir / "best", config, target_modules)
                    patience_count = 0
                else:
                    patience_count += 1
            if ema and backup is not None:
                ema.restore(unet, backup)
            if should_evaluate and patience_count >= config.patience:
                log("Early stopping")
                break
        if reached_step_limit:
            break

    if optimizer_steps == 0:
        raise RuntimeError("No successful optimizer update occurred; no final checkpoint will be saved")
    if config.smoke and optimizer_steps != config.max_train_steps:
        raise RuntimeError(f"Smoke run completed only {optimizer_steps}/{config.max_train_steps} requested optimizer steps")
    final_backup = ema.apply(unet) if ema else None
    final_path = output_dir / "final"
    _save_checkpoint(unet, final_path, config, target_modules)
    if ema and final_backup is not None:
        ema.restore(unet, final_backup)
    experiment_kind = (
        "smoke"
        if config.smoke
        else "assistant_visual_pilot"
        if config.allow_assistant_visual
        else "training"
    )
    claim = (
        "Optimization execution check only; not evidence of restoration quality"
        if config.smoke
        else "Assistant-reviewed pilot training; not evidence of generalization or human-validated quality"
        if config.allow_assistant_visual
        else "Validation-selected restoration training"
    )
    summary = {
        "experiment_kind": experiment_kind,
        "preprocessing": inputs.preprocessing_contract(config.preprocessing_version, config.resolution),
        "optimizer_steps": optimizer_steps,
        "skipped_overflow_updates": skipped_overflow_updates,
        "max_train_steps": config.max_train_steps,
        "saved_optimizer_step_checkpoints": saved_optimizer_step_checkpoints,
        "reached_step_limit": reached_step_limit,
        "train_samples": len(train_samples),
        "validation_samples": len(validation_samples),
        "test_samples_used": 0,
        "final_loss": history[-1]["loss"],
        "elapsed_seconds": time.perf_counter() - training_started,
        "peak_cuda_memory_allocated_bytes": training_peak_allocated,
        "peak_cuda_memory_reserved_bytes": training_peak_reserved,
        "memory_scope": "Training loop CUDA allocator peaks, excluding evaluation peaks; not total process VRAM",
        "method": "SDXL Inpainting + LoRA",
        "precision": config.precision,
        "trainable_master_dtype": "float32",
        "loss_dtype": "float32",
        "grad_scaler": False,
        "memory_trace": str(memory_trace_path) if config.memory_profile else None,
        "memory_profile_synchronizes_stages": config.memory_profile,
        "trainer_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),
        "checkpoint": str(final_path.resolve()),
        "lora_variant": "spatial_lora" if config.spatial_lora else "standard_lora",
        "lora_target_modules": target_modules,
        "trainable_parameter_count": trainable_parameter_count,
        "total_parameter_count": total_parameter_count,
        "training_rng_policy": "local_epoch_shuffle_and_per_sample_seed",
        "training_rng_base_seed": config.seed,
        "loss_region": "damage_plus_context_ring" if config.mask_normalized_loss else "full_image",
        "mask_context_weight": config.mask_context_weight if config.mask_normalized_loss else None,
        "spatial_gate_mode": "binary_max_pool" if config.spatial_lora else None,
        "gated_projection_count": gate_controller.hook_count if gate_controller else 0,
        "matched_gate_calls": gate_controller.matched_calls if gate_controller else 0,
        "unmatched_gate_calls": gate_controller.unmatched_calls if gate_controller else 0,
        "claim": claim,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Final LoRA saved to {final_path}")
    if gate_controller:
        gate_controller.close()
    return final_path
