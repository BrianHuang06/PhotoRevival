"""Project observed, masked luminance at native pixel phases into SDXL conditioning."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MaskedObservation(nn.Module):
    def __init__(self):
        super().__init__()
        # A zero start reproduces the original four masked-image latent channels.
        self.weight = nn.Parameter(torch.zeros(4, 64, 1, 1))

    def forward(self, observed, zero=False):
        phases = F.pixel_unshuffle(observed, 8)
        return F.conv2d(torch.zeros_like(phases) if zero else phases, self.weight)


def observed_luminance(image, mask):
    rgb = np.asarray(image, dtype=np.float32) / 127.5 - 1
    intensity = rgb @ np.array([.299, .587, .114], dtype=np.float32)
    pixels = np.where(np.asarray(mask) > 0, intensity, 0)
    return torch.from_numpy(pixels.copy())[None, None]
