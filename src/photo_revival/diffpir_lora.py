"""Minimal zero-initialized LoRA for DiffPIR's 1x1 Conv1d attention layers.

The pinned guided-diffusion U-Net uses torch.nn.Conv1d for qkv/proj_out.
The installed PEFT LoRA dispatcher does not support that layer type, so this
adapter keeps the original convolution frozen and adds a rank-r residual.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class LoRAConv1x1(nn.Module):
    def __init__(self, base: nn.Conv1d, rank: int = 4, alpha: float = 4.0):
        super().__init__()
        if not isinstance(base, nn.Conv1d) or base.kernel_size != (1,) or base.groups != 1:
            raise ValueError("DiffPIR attention LoRA requires an ordinary 1x1 Conv1d")
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.down = nn.Conv1d(base.in_channels, rank, 1, bias=False)
        self.up = nn.Conv1d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.down.to(device=base.weight.device, dtype=base.weight.dtype)
        self.up.to(device=base.weight.device, dtype=base.weight.dtype)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.up(self.down(x)) * self.scale


def inject_attention_lora(model: nn.Module, rank: int = 4, alpha: float = 4.0) -> dict:
    model.requires_grad_(False)
    blocks = 0
    for module in model.modules():
        if module.__class__.__name__ != "AttentionBlock":
            continue
        if not isinstance(module.qkv, nn.Conv1d) or not isinstance(module.proj_out, nn.Conv1d):
            raise TypeError("AttentionBlock had an unexpected or already adapted projection")
        module.qkv = LoRAConv1x1(module.qkv, rank, alpha)
        module.proj_out = LoRAConv1x1(module.proj_out, rank, alpha)
        blocks += 1
    if not blocks:
        raise ValueError("No DiffPIR AttentionBlock was found")
    return {
        "attention_blocks": blocks,
        "adapted_convolutions": blocks * 2,
        "rank": rank,
        "alpha": alpha,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def enable_resblock_checkpointing(model: nn.Module) -> int:
    blocks = 0
    for module in model.modules():
        if module.__class__.__name__ == "ResBlock":
            module.use_checkpoint = True
            blocks += 1
    return blocks


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Save only the small LoRA residual, never a copy of the 2.2GB base."""
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            if ".down.weight" in name or ".up.weight" in name}


def load_adapter_state_dict(model: nn.Module, adapter: dict[str, torch.Tensor]) -> None:
    expected = set(adapter_state_dict(model))
    if set(adapter) != expected:
        raise ValueError(f"Adapter keys differ: missing={sorted(expected-set(adapter))}, extra={sorted(set(adapter)-expected)}")
    missing, unexpected = model.load_state_dict(adapter, strict=False)
    if unexpected or set(missing) != set(model.state_dict()) - expected:
        raise ValueError("LoRA adapter load did not match the frozen model")
