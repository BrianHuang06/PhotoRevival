"""One-time, assertion-checked derivation; never edit the historical FP16 trainer."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[2]
source = ROOT / "src/photo_revival/training/lora_trainer.py"
target = ROOT / "src/photo_revival/training/diffusion_lora_trainer.py"
text = source.read_text(encoding="utf-8")
source_hash = hashlib.sha256(source.read_bytes()).hexdigest()


def replace(old, new, count=1):
    global text
    assert text.count(old) == count, (old, text.count(old))
    text = text.replace(old, new)


replace('"""Unified SDXL inpainting LoRA training loop."""',
        '"""Recovered SDXL + LoRA mainline, BF16 training; legacy FP16 source preserved.\n'
        f'Derived 2026-11-09 from lora_trainer.py SHA256 {source_hash}.\n'
        'No Telea/A fallback. Full-model validation awaits restored base weights.\n"""')
replace('from photo_revival.training.config import TrainingConfig',
        'from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig as TrainingConfig\n'
        'from photo_revival.training.precision import validate_precision, training_autocast')
replace('"torch_dtype": torch.float16,',
        '"torch_dtype": torch.bfloat16 if config.precision == "bf16" else torch.float32,')
replace('"variant": "fp16",', '"variant": config.weight_variant,')
replace('    config.validate()\n', '    config.validate()\n    validate_precision(config.precision)\n')
replace('    # GradScaler cannot unscale fp16 trainable parameters. Frozen base weights stay fp16.',
        '    # Frozen backbone uses configured precision; trainable LoRA master weights stay FP32.')
replace('        if parameter.requires_grad:\n            parameter.data = parameter.data.float()',
        '        if parameter.requires_grad:\n            parameter.data = parameter.data.float()\n'
        '    if any("lora_" not in name for name, p in unet.named_parameters() if p.requires_grad):\n'
        '        raise RuntimeError("Only LoRA parameters may be trainable on the mainline")')
replace('    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)',
        '    # BF16/FP32 need no GradScaler. Nonfinite gradients fail before optimizer.step().')
replace('    training_started = time.perf_counter()',
        '    torch.cuda.synchronize()\n    torch.cuda.reset_peak_memory_stats()\n'
        '    training_peak_allocated = 0\n    training_peak_reserved = 0\n'
        '    training_started = time.perf_counter()')
replace('.latent_dist.sample() * scaling_factor).to(dtype=torch.float16)',
        '.latent_dist.sample() * scaling_factor).float()', count=2)
replace('                    with torch.amp.autocast("cuda"):',
        '                    with training_autocast(config.precision):')
# The diffusion target and losses are computed outside autocast in FP32.
start = text.index('                        target = (', text.index('def train_lora('))
end = text.index('\n                    if not torch.isfinite(loss):', start)
block = text[start:end]
text = text[:start] + '\n'.join(line[4:] if line.startswith('    ') else line for line in block.split('\n')) + text[end:]
replace('                    scaler.scale(loss / group_size).backward()',
        '                    (loss / group_size).backward()')
replace('                    scaler.unscale_(optimizer)\n', '')
replace('                    scaler.step(optimizer)\n                    scaler.update()',
        '                    if not finite_gradients:\n'
        '                        raise RuntimeError("Nonfinite LoRA gradients; no optimizer update was performed")\n'
        '                    optimizer.step()')
# Retain the historical summary field (always zero here), remove unreachable FP16 branch.
start = text.index('                    else:\n                        skipped_overflow_updates += 1')
end = text.index('\n\n                loss_value', start)
text = text[:start] + text[end:]
replace('        should_save = (epoch + 1) % config.save_every == 0',
        '        training_peak_allocated = max(training_peak_allocated, torch.cuda.max_memory_allocated())\n'
        '        training_peak_reserved = max(training_peak_reserved, torch.cuda.max_memory_reserved())\n'
        '        should_save = (epoch + 1) % config.save_every == 0')
replace('                unet.to(device)\n                log(',
        '                unet.to(device)\n                torch.cuda.reset_peak_memory_stats()\n                log(')
replace('        "peak_cuda_memory_allocated_bytes": torch.cuda.max_memory_allocated(),',
        '        "peak_cuda_memory_allocated_bytes": training_peak_allocated,\n'
        '        "peak_cuda_memory_reserved_bytes": training_peak_reserved,\n'
        '        "memory_scope": "Training loop CUDA allocator peaks, excluding evaluation peaks; not total process VRAM",\n'
        '        "method": "SDXL Inpainting + LoRA",\n'
        '        "precision": config.precision,\n'
        '        "trainable_master_dtype": "float32",\n'
        '        "loss_dtype": "float32",\n'
        '        "grad_scaler": False,\n'
        '        "trainer_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),')
assert 'scaler.' not in text
if target.exists():
    raise FileExistsError(target)
target.write_text(text, encoding="utf-8")
print(target)
