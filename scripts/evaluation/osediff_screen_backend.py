"""Read-only OSEDiff checkpoint inference for the local screening experiment.

This is a compatibility port of cswry/OSEDiff's one-step inference to the
installed Diffusers API, not a newly trained model or the authors' SR benchmark.
It preserves the released LoRA modules, input convolution, timestep, posterior
sampling and optional AdaIN color correction. It never silently resizes inputs
or substitutes empty prompts for the authors' DAPE conditioning.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import ToPILImage, ToTensor


def prepare_work_image(image: Image.Image, process_size: int = 512) -> tuple[Image.Image, dict[str, Any]]:
    """Official test_osediff.py preprocessing for upscale=1, with a size record."""
    image = image.convert("RGB")
    original_size = image.size
    minimum_resized = min(image.size) < process_size
    if minimum_resized:
        scale = process_size / min(image.size)
        image = image.resize((int(image.width * scale), int(image.height * scale)))
    work_size = (image.width - image.width % 8, image.height - image.height % 8)
    image = image.resize(work_size, Image.Resampling.LANCZOS)
    return image, {
        "original_size": list(original_size), "work_size": list(work_size),
        "process_size": process_size, "upscale": 1,
        "minimum_side_resized": minimum_resized,
        "restore_original_size": work_size != original_size,
        "restore_resample": "Lanczos",
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _adain_color_fix(target: Image.Image, source: Image.Image) -> Image.Image:
    """Same tensor/quantization order as OSEDiff's wavelet_color_fix.py."""
    content = ToTensor()(target).unsqueeze(0)
    style = ToTensor()(source).unsqueeze(0)

    def mean_std(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = tensor.reshape(tensor.shape[0], tensor.shape[1], -1)
        mean = flat.mean(dim=2).reshape(tensor.shape[0], tensor.shape[1], 1, 1)
        std = (flat.var(dim=2) + 1e-5).sqrt().reshape_as(mean)
        return mean, std

    content_mean, content_std = mean_std(content)
    style_mean, style_std = mean_std(style)
    result = (content - content_mean) / content_std * style_std + style_mean
    return ToPILImage()(result.squeeze(0).clamp_(0, 1))


class OSEDiffBackend:
    """Single-image, same-size OSEDiff inference with validated checkpoint load.

    Work-image sizing follows the official upscale=1/minimum-side=512 path.
    Every size change and activated tile path is recorded. Output is explicitly
    returned to original size so the caller can score it against that input.
    """

    def __init__(
        self,
        base_path: str | Path,
        checkpoint_path: str | Path,
        device: str = "cuda",
        *,
        align_method: str = "adain",
        repo_path: str | Path | None = None,
        process_size: int = 512,
        latent_tile_size: int = 96,
        latent_tile_overlap: int = 32,
        vae_encoder_tile_size: int = 512,
        vae_decoder_tile_size: int = 64,
    ) -> None:
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig
        from transformers import AutoTokenizer, CLIPTextModel

        if align_method not in {"adain", "nofix"}:
            raise ValueError("align_method must be 'adain' or 'nofix'")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.align_method = align_method
        self.process_size = process_size
        self.latent_tile_size = latent_tile_size
        self.latent_tile_overlap = latent_tile_overlap
        self.vae_encoder_tile_size = vae_encoder_tile_size
        self.vae_decoder_tile_size = vae_decoder_tile_size
        if not 0 <= latent_tile_overlap < latent_tile_size:
            raise ValueError("latent overlap must be smaller than tile size")
        self.base_path = Path(base_path).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.to_tensor = ToTensor()
        self.to_pil = ToPILImage()
        self._closed = False

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        required = {
            "rank_unet", "rank_vae", "unet_lora_encoder_modules",
            "unet_lora_decoder_modules", "unet_lora_others_modules",
            "vae_lora_encoder_modules", "state_dict_unet", "state_dict_vae",
        }
        missing = required - checkpoint.keys()
        if missing:
            raise ValueError(f"Not a complete released OSEDiff checkpoint: {sorted(missing)}")

        load_args = dict(
            local_files_only=True, torch_dtype=self.dtype,
            variant="fp16", use_safetensors=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_path, subfolder="tokenizer", local_files_only=True
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.base_path, subfolder="text_encoder", **load_args
        ).eval()
        self.vae = AutoencoderKL.from_pretrained(
            self.base_path, subfolder="vae", **load_args
        ).eval()
        self.unet = UNet2DConditionModel.from_pretrained(
            self.base_path, subfolder="unet", **load_args
        ).eval()
        self.scheduler = DDPMScheduler.from_pretrained(
            self.base_path, subfolder="scheduler", local_files_only=True
        )
        # Modern DDPM searches its timestep list. [999] preserves the released
        # model's single t=999 -> previous_t=-1 step instead of set_timesteps(1),
        # which produces [0] with the SD 2.1 scheduler and then fails at t=999.
        self.scheduler.set_timesteps(timesteps=[999], device=self.device)
        self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)
        self.timestep = torch.tensor([999], device=self.device, dtype=torch.long)

        unet_names = ["default_encoder", "default_decoder", "default_others"]
        for name, key in zip(unet_names, [
            "unet_lora_encoder_modules", "unet_lora_decoder_modules",
            "unet_lora_others_modules",
        ]):
            self.unet.add_adapter(LoraConfig(
                r=int(checkpoint["rank_unet"]), lora_alpha=8,
                init_lora_weights="gaussian", target_modules=checkpoint[key],
            ), adapter_name=name)
        self.vae.add_adapter(LoraConfig(
            r=int(checkpoint["rank_vae"]), lora_alpha=8,
            init_lora_weights="gaussian",
            target_modules=checkpoint["vae_lora_encoder_modules"],
        ), adapter_name="default_encoder")
        self.unet.set_adapters(unet_names)
        # Diffusers 0.33 set_adapters has no AutoencoderKL scale-expansion
        # entry. The generic singular API activates the same unit-scale LoRA.
        self.vae.set_adapter("default_encoder")
        if self.unet.active_adapters() != unet_names or self.vae.active_adapters() != ["default_encoder"]:
            raise RuntimeError("Released LoRA adapters were not all activated")
        # Alpha=8 is the original PEFT LoraConfig default, not alpha=rank.
        # The release does not store alpha and relies on that default.
        load_report = {
            "unet": self._load_adapter(self.unet, checkpoint["state_dict_unet"], True),
            "vae": self._load_adapter(self.vae, checkpoint["state_dict_vae"], False),
        }
        del checkpoint
        for model in (self.text_encoder, self.vae, self.unet):
            model.requires_grad_(False).to(self.device, dtype=self.dtype).eval()
        if repo_path is None:
            repo_path = Path(__file__).resolve().parents[2] / "third_party" / "OSEDiff"
        self.repo_path = Path(repo_path).resolve()
        hook_path = self.repo_path / "my_utils" / "vaehook.py"
        if not hook_path.is_file():
            raise FileNotFoundError(f"Official OSEDiff tiled VAE source missing: {hook_path}")
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))
        from my_utils.vaehook import VAEHook
        self.vae.encoder.original_forward = self.vae.encoder.forward
        self.vae.decoder.original_forward = self.vae.decoder.forward
        encoder_hook = VAEHook(
            self.vae.encoder, vae_encoder_tile_size, is_decoder=False,
            fast_decoder=False, fast_encoder=False, color_fix=False, to_gpu=True,
        )

        def encoder_forward(x: torch.Tensor) -> torch.Tensor:
            # This cast is the only numerical forward customization in the
            # released AutoencoderKL, after its tiled encoder and before its
            # quant_conv. Current native Diffusers does not contain that cast.
            return encoder_hook(x).to(dtype=self.vae.quant_conv.weight.dtype)

        self.vae.encoder.forward = encoder_forward
        self.vae.decoder.forward = VAEHook(
            self.vae.decoder, vae_decoder_tile_size, is_decoder=True,
            fast_decoder=False, fast_encoder=False, color_fix=False, to_gpu=True,
        )
        self.config_record = {
            "implementation": "native_diffusers_compatibility_port",
            "source": "https://github.com/cswry/OSEDiff",
            "base_path": str(self.base_path),
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_sha256": _sha256(self.checkpoint_path),
            "dtype": str(self.dtype), "device": str(self.device),
            "timestep": 999, "inference_steps": 1, "upscale": 1,
            "align_method": align_method, "lora_alpha": 8,
            "active_unet_adapters": self.unet.active_adapters(),
            "active_vae_adapters": self.vae.active_adapters(),
            "compatibility_changes": [
                "native_diffusers_same_SD21_config_and_checkpoint_keys",
                "explicit_DDPM_timestep_999_previous_minus_one",
                "encoder_output_cast_before_quant_conv_retained",
                "VAE_generic_set_adapter_at_default_unit_scale",
                "seed_set_immediately_before_VAE_posterior_sampling",
                "VAE_tile_sizes_512_and_64_for_8GB_recorded",
                "explicit_Lanczos_return_to_original_dimensions",
            ],
            "process_size": process_size,
            "vae_encoder_tile_size": vae_encoder_tile_size,
            "vae_decoder_tile_size": vae_decoder_tile_size,
            "latent_tile_size": latent_tile_size,
            "latent_tile_overlap": latent_tile_overlap,
            "official_vae_hook_sha256": _sha256(hook_path),
            "checkpoint_load": load_report,
            "versions": {name: importlib.metadata.version(name) for name in
                         ("torch", "torchvision", "diffusers", "transformers", "peft")},
        }

    @staticmethod
    def _load_adapter(model: Any, state: dict[str, torch.Tensor], unet: bool) -> dict[str, Any]:
        parameters = dict(model.named_parameters())
        expected = {
            key for key in parameters
            if "lora" in key or (unet and "conv_in" in key)
        }
        # The published checkpoint also stores VAE decoder LoRA tensors.
        # The official inference loader constructs only the encoder adapter,
        # then copies by current-model parameter names, leaving those unused.
        # Match that behavior explicitly; never enable an unrequested decoder.
        unused_decoder = {
            key for key in set(state) - expected
            if not unet and key.startswith(("decoder.", "post_quant_conv."))
            and any(key.endswith(f".lora_{part}.default_decoder.weight") for part in ("A", "B"))
        }
        if expected != set(state) - unused_decoder:
            raise ValueError(
                "Checkpoint key mismatch: "
                f"missing={sorted(expected - set(state))}; "
                f"unexpected={sorted(set(state) - expected - unused_decoder)}"
            )
        reshaped: list[dict[str, Any]] = []
        with torch.no_grad():
            for key in sorted(expected):
                destination = parameters[key]
                source = state[key]
                if tuple(source.shape) != tuple(destination.shape):
                    # PEFT versions represented pointwise-convolution LoRA as
                    # either a matrix or a [out,in,1,1] tensor. Only that exact,
                    # element-preserving layout conversion is allowed.
                    src_shape, dst_shape = tuple(source.shape), tuple(destination.shape)
                    valid = (
                        "lora" in key and
                        ((len(src_shape) == 2 and dst_shape == src_shape + (1, 1)) or
                         (len(dst_shape) == 2 and src_shape == dst_shape + (1, 1)))
                    )
                    if not valid:
                        raise ValueError(f"Checkpoint shape mismatch for {key}: {src_shape} != {dst_shape}")
                    source = source.reshape(destination.shape)
                    reshaped.append({"key": key, "from": src_shape, "to": dst_shape})
                if not torch.isfinite(source).all():
                    raise ValueError(f"Non-finite checkpoint tensor: {key}")
                destination.copy_(source.to(dtype=destination.dtype))
        return {"loaded_tensors": len(expected), "layout_conversions": reshaped,
                "unused_decoder_keys_matching_official_loader": sorted(unused_decoder)}

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A recorded non-empty DAPE prompt is required; no silent empty-prompt fallback")
        tokens = self.tokenizer(
            prompt, max_length=self.tokenizer.model_max_length,
            padding="max_length", truncation=True, return_tensors="pt",
        ).input_ids.to(self.device)
        return self.text_encoder(tokens)[0]

    @torch.inference_mode()
    def _predict(self, latent: torch.Tensor, embeddings: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Official OSEDiff Gaussian blending and tile order, one tile per call."""
        _, _, height, width = latent.shape
        size, overlap = self.latent_tile_size, self.latent_tile_overlap
        if height * width <= size * size:
            return self.unet(latent, self.timestep, encoder_hidden_states=embeddings).sample, 1
        size = min(size, height, width)
        if overlap >= size:
            raise ValueError("Actual latent tile is smaller than overlap")
        import numpy as np
        variance = 0.01
        x_mid, y_mid = (size - 1) / 2, size / 2
        x_probs = [np.exp(-(x-x_mid)**2 / size**2 / (2*variance)) / np.sqrt(2*np.pi*variance) for x in range(size)]
        y_probs = [np.exp(-(y-y_mid)**2 / size**2 / (2*variance)) / np.sqrt(2*np.pi*variance) for y in range(size)]
        weights = torch.tile(torch.tensor(np.outer(y_probs, x_probs), device=self.device), (1, latent.shape[1], 1, 1))
        columns = max(1, math.ceil((width - size) / (size - overlap)) + 1)
        rows = max(1, math.ceil((height - size) / (size - overlap)) + 1)
        prediction = torch.zeros(latent.shape, device=self.device)
        contributors = torch.zeros(latent.shape, device=self.device)
        # The original loops over width first, then height. Preserve that order.
        for column in range(columns):
            x = width - size if column == columns - 1 else column * (size - overlap)
            for row in range(rows):
                y = height - size if row == rows - 1 else row * (size - overlap)
                tile = latent[:, :, y:y+size, x:x+size]
                out = self.unet(tile, self.timestep, encoder_hidden_states=embeddings.to(self.dtype)).sample
                prediction[:, :, y:y+size, x:x+size] += out * weights
                contributors[:, :, y:y+size, x:x+size] += weights
        if (contributors == 0).any():
            raise RuntimeError("Tiling left uncovered pixels")
        return prediction / contributors, columns * rows

    @torch.inference_mode()
    def infer(self, image: Image.Image, prompt: str, seed: int = 42) -> tuple[Image.Image, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Backend has been closed")
        image, preprocessing = prepare_work_image(image, self.process_size)
        width, height = image.size
        devices = [] if self.device.type != "cuda" else [
            self.device.index if self.device.index is not None else torch.cuda.current_device()
        ]
        _sync(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        # Set the seed immediately before sampling so model initialization and
        # DAPE processing cannot accidentally change this image's posterior.
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            embeddings = self.encode_prompt(prompt)
            lq = (self.to_tensor(image).unsqueeze(0) * 2 - 1).to(self.device, dtype=self.dtype)
            latent = self.vae.encode(lq).latent_dist.sample() * self.vae.config.scaling_factor
            if not torch.isfinite(latent).all():
                raise RuntimeError("Non-finite VAE latent; do not score this result")
            prediction, tile_count = self._predict(latent, embeddings)
            if not torch.isfinite(prediction).all():
                raise RuntimeError("Non-finite UNet prediction; do not score this result")
            denoised = self.scheduler.step(prediction, self.timestep, latent, return_dict=True).prev_sample
            if not torch.isfinite(denoised).all():
                raise RuntimeError("Non-finite scheduler output; do not score this result")
            decoded = self.vae.decode(denoised.to(self.dtype) / self.vae.config.scaling_factor).sample
            if not torch.isfinite(decoded).all():
                raise RuntimeError("Non-finite OSEDiff output; do not score this result")
            decoded = decoded.clamp(-1, 1)
            result = self.to_pil(decoded[0].cpu() * 0.5 + 0.5)
        self.last_pre_alignment_output = result.copy()
        if self.align_method == "adain":
            result = _adain_color_fix(result, image)
        if preprocessing["restore_original_size"]:
            result = result.resize(tuple(preprocessing["original_size"]), Image.Resampling.LANCZOS)
            self.last_pre_alignment_output = self.last_pre_alignment_output.resize(
                tuple(preprocessing["original_size"]), Image.Resampling.LANCZOS)
        _sync(self.device)
        stats = {
            "seconds": time.perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if devices else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if devices else None,
            "seed": int(seed), "prompt": prompt, "input_size": [width, height],
            "output_size": list(result.size), "config": self.config_record,
            "preprocessing": preprocessing, "latent_tile_count": tile_count,
            "vae_encoder_tiled": max(width, height) > self.vae_encoder_tile_size + 64,
            "vae_decoder_tiled": max(width // 8, height // 8) > self.vae_decoder_tile_size + 22,
        }
        return result, stats

    def close(self) -> None:
        for name in ("text_encoder", "vae", "unet", "tokenizer", "scheduler"):
            if hasattr(self, name):
                delattr(self, name)
        self._closed = True
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class DAPEPromptGenerator:
    """Run released RAM+DAPE separately, then close before loading OSEDiff.

    repo_path must contain the official OSEDiff ram directory and its config/tag
    files. This loader fixes only legacy import locations and the hardcoded
    Linux tokenizer path; it does not replace RAM or DAPE with another tagger.
    """

    def __init__(
        self, repo_path: str | Path, ram_path: str | Path,
        dape_path: str | Path, bert_tokenizer_path: str | Path,
        device: str = "cuda",
    ) -> None:
        from torchvision import transforms
        from transformers import BertTokenizer
        import transformers.modeling_utils as modeling_utils
        import transformers.pytorch_utils as pytorch_utils

        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        repo_path = Path(repo_path).resolve()
        isolated_dependencies = repo_path.parent / "osediff_runtime_deps"
        if isolated_dependencies.is_dir() and str(isolated_dependencies) not in sys.path:
            sys.path.insert(0, str(isolated_dependencies))
        for name, path in (("RAM", ram_path), ("DAPE", dape_path)):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Missing {name} checkpoint: {path}")
        if not (repo_path / "ram" / "models" / "ram_lora.py").is_file():
            raise FileNotFoundError(f"Official OSEDiff RAM source missing under {repo_path}")
        try:
            importlib.import_module("loralib")
        except ImportError as exc:
            raise RuntimeError("Official DAPE needs loralib; install this small dependency separately, not the old full requirements") from exc
        # RAM's old BERT implementation imports three helpers from their old
        # Transformers location. Supply aliases before importing the source.
        for name in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
            if not hasattr(modeling_utils, name):
                setattr(modeling_utils, name, getattr(pytorch_utils, name))
        if "ram" in sys.modules:
            origin = Path(sys.modules["ram"].__file__).resolve()
            if not origin.is_relative_to(repo_path):
                raise RuntimeError(f"Another RAM package is already loaded: {origin}")
        sys.path.insert(0, str(repo_path))
        ram_module = importlib.import_module("ram.models.ram_lora")

        def local_tokenizer() -> Any:
            tokenizer = BertTokenizer.from_pretrained(str(bert_tokenizer_path), local_files_only=True)
            tokenizer.add_special_tokens({"bos_token": "[DEC]"})
            tokenizer.add_special_tokens({"additional_special_tokens": ["[ENC]"]})
            tokenizer.enc_token_id = tokenizer.additional_special_tokens_ids[0]
            return tokenizer

        # Preserve the authors' constructor and checkpoint transformation path,
        # but inspect both strict=False loads before accepting a tag generator.
        # generate_tag uses these six components; tag_encoder/text_decoder are
        # not called by that forward path (some base weights are tied).
        generation_components = {
            "visual_encoder", "image_proj", "label_embed", "wordvec_proj",
            "tagging_head", "fc",
        }
        load_audit: list[dict[str, Any]] = []
        original_ram_class = ram_module.RAMLora

        def generation_key(key: str) -> bool:
            return key.split(".", 1)[0] in generation_components

        class AuditedRAM(original_ram_class):
            def load_state_dict(model_self, state_dict, strict=True, **kwargs):
                stage = "ram_base" if not load_audit else "dape_lora"
                if len(load_audit) >= 2:
                    raise RuntimeError("Unexpected extra RAM checkpoint load")
                model_state = model_self.state_dict()
                submitted = set(state_dict)
                lora_keys = {key for key in model_state if ".lora_" in key}
                # Include shared aliases, especially the tagging_head weights
                # tied to tag_encoder, rather than accepting a random alias.
                required_base = {
                    key for key, _ in model_self.named_parameters(remove_duplicate=False)
                    if generation_key(key) and key not in lora_keys
                }
                if stage == "ram_base":
                    absent = required_base - submitted
                    if absent:
                        raise RuntimeError(f"RAM lacks generate_tag base parameters: {sorted(absent)}")
                else:
                    absent, extra = lora_keys - submitted, submitted - lora_keys
                    if not lora_keys or absent or extra:
                        raise RuntimeError(f"DAPE must exactly cover RAM LoRA parameters; missing={sorted(absent)}, extra={sorted(extra)}")
                    for key, tensor in state_dict.items():
                        if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all().item():
                            raise RuntimeError(f"DAPE contains an invalid tensor: {key}")
                shape_errors = {
                    key: {"checkpoint": list(state_dict[key].shape), "model": list(model_state[key].shape)}
                    for key in submitted & set(model_state)
                    if tuple(state_dict[key].shape) != tuple(model_state[key].shape)
                }
                if shape_errors:
                    raise RuntimeError(f"RAM/DAPE checkpoint shape mismatches: {shape_errors}")
                message = super().load_state_dict(state_dict, strict=strict, **kwargs)
                missing = set(message.missing_keys)
                allowed_rebuilt_buffers = {
                    key for key in missing
                    if key.endswith(".relative_position_index") or key.endswith(".attn_mask")
                }
                if stage == "ram_base":
                    bad_missing = {
                        key for key in missing
                        if generation_key(key) and key not in lora_keys
                        and key not in allowed_rebuilt_buffers
                    }
                else:
                    bad_missing = missing & lora_keys
                if bad_missing:
                    raise RuntimeError(f"Unloaded parameters used by RAM+DAPE: {sorted(bad_missing)}")
                load_audit.append({
                    "stage": stage, "strict": strict,
                    "checkpoint_key_count": len(submitted),
                    "checkpoint_keys": sorted(submitted),
                    "required_generate_tag_base_parameter_count": len(required_base),
                    "required_generate_tag_base_parameters": sorted(required_base),
                    "expected_lora_count": len(lora_keys),
                    "expected_generate_tag_lora_keys": sorted(key for key in lora_keys if generation_key(key)),
                    "missing_keys": sorted(missing),
                    "unexpected_keys": sorted(message.unexpected_keys),
                    "allowed_rebuilt_buffers": sorted(allowed_rebuilt_buffers),
                    "generate_tag_coverage_verified": True,
                })
                return message

        # Local module proxies limit explicit safe/mapped loads to the two
        # requested files. Do not replace torch.load process-wide or load RAM
        # again just to audit it. The official RAM archive uses the ZIP format.
        ram_utils = importlib.import_module("ram.models.utils")
        official_ram_path, official_dape_path = Path(ram_path).resolve(), Path(dape_path).resolve()
        checkpoint_loads: list[dict[str, Any]] = []

        class LocalTorchProxy:
            def __getattr__(proxy_self, name):
                return getattr(torch, name)

            def load(proxy_self, filename, *args, **kwargs):
                resolved = Path(filename).resolve()
                if resolved not in {official_ram_path, official_dape_path}:
                    raise RuntimeError(f"Unexpected checkpoint load from official RAM: {resolved}")
                kwargs.update(map_location="cpu", weights_only=True)
                if resolved == official_ram_path:
                    kwargs["mmap"] = True
                checkpoint_loads.append({"path": str(resolved), "weights_only": True,
                                         "map_location": "cpu", "mmap": bool(kwargs.get("mmap", False))})
                return torch.load(filename, *args, **kwargs)

        original_tokenizer = ram_module.init_tokenizer
        original_ram_torch, original_utils_torch = ram_module.torch, ram_utils.torch
        try:
            ram_module.init_tokenizer = local_tokenizer
            ram_module.RAMLora = AuditedRAM
            ram_module.torch = ram_utils.torch = LocalTorchProxy()
            self.model = ram_module.ram(
                pretrained=str(ram_path), pretrained_condition=str(dape_path),
                image_size=384, vit="swin_l",
            )
        finally:
            ram_module.init_tokenizer = original_tokenizer
            ram_module.RAMLora = original_ram_class
            ram_module.torch, ram_utils.torch = original_ram_torch, original_utils_torch
        if [entry["stage"] for entry in load_audit] != ["ram_base", "dape_lora"]:
            raise RuntimeError("Both official RAM and DAPE loads must be audited")
        self.model = self.model.eval().requires_grad_(False).to(self.device, dtype=self.dtype)
        self.transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.record = {
            "kind": "official_ram_dape", "repo_path": str(repo_path),
            "ram_sha256": _sha256(Path(ram_path)),
            "dape_sha256": _sha256(Path(dape_path)),
            "bert_tokenizer_path": str(Path(bert_tokenizer_path).resolve()),
            "device": str(self.device), "dtype": str(self.dtype),
            "compatibility_changes": ["legacy_transformers_helper_aliases", "local_bert_tokenizer_path"],
            "checkpoint_loads": checkpoint_loads, "weight_load_audit": load_audit,
        }

    @torch.inference_mode()
    def generate(self, image: Image.Image, user_prompt: str = "") -> dict[str, Any]:
        image, preprocessing = prepare_work_image(image)
        tensor = ToTensor()(image).unsqueeze(0).to(self.device)
        tensor = self.transform(tensor).to(self.dtype)
        tags, _ = self.model.generate_tag(tensor)
        if len(tags) != 1:
            raise RuntimeError(f"Expected one DAPE tag string, got {len(tags)}")
        return {
            "tags": tags[0], "user_prompt": user_prompt,
            "prompt": f"{tags[0]}, {user_prompt},", "generator": self.record,
            "preprocessing": preprocessing,
        }

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def write_prompt_cache(path: str | Path, records: dict[str, dict[str, Any]]) -> None:
    """Serialize caller-assigned image IDs without uploading any input image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
