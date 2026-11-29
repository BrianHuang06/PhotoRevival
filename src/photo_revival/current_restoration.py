"""Retained automatic detector + Telea + A, with optional mild enhancement."""
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import threading
import cv2
import numpy as np
from PIL import Image
import torch
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival.telea_residual_pilot import load_head, sha256

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json'
HEAD = ROOT / 'models/checkpoints/telea_residual_pilot_20261018/A/final/head.pt'
HEAD_SHA = 'cf6dd160a33ca1232304a12d13c2fa110a0c2971319a21a1942e2350b0d596d0'
VERSION = 'hard010-telea-A-mild-20261103'


def mild(array):
    lab = cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0].astype(np.float32)
    h, w = light.shape
    lo, hi = np.percentile(light[h//20:h-h//20, w//20:w-w//20], [1, 99])
    gain = min(1.4, 245 / max(float(hi-lo), 1))
    target = np.clip((light-lo)*gain+5, 0, 255)
    toned = np.clip(.5*light+.5*target, 0, 255).astype(np.uint8)
    local = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(toned)
    lab[:, :, 0] = np.rint(.85*toned+.15*local).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


class CurrentRestorationPipeline:
    def __init__(self, device='auto'):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        self.detector = NativeZooScratchDetector(CONFIG, self.device)
        self.head = None
        self.lock = threading.RLock()

    def load(self):
        with self.lock:
            if self.head is None:
                if sha256(HEAD) != HEAD_SHA:
                    raise ValueError('Retained A checkpoint hash differs')
                self.head = load_head(HEAD, self.device).requires_grad_(False)
        return self

    def detect_preview(self, image):
        with self.lock:
            return Image.fromarray(self.detector.detect(np.array(image.convert('RGB'))))

    def repair(self, array, mask):
        self.load()
        work = Image.fromarray(array)
        work.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        small_mask = np.array(Image.fromarray(mask).resize(work.size, Image.Resampling.NEAREST))
        filled = cv2.inpaint(np.array(work), small_mask, 3, cv2.INPAINT_TELEA)
        projected = np.array(Image.fromarray(filled).resize((array.shape[1], array.shape[0]), Image.Resampling.BICUBIC))
        telea = array.copy()
        telea[mask > 0] = projected[mask > 0]
        h, w = mask.shape
        pad = ((64, ((h+383)//384)*384-h+64), (64, ((w+383)//384)*384-w+64))
        po = np.pad(array, (*pad, (0, 0)), mode='reflect')
        pt = np.pad(telea, (*pad, (0, 0)), mode='reflect')
        pm = np.pad(mask, pad, mode='reflect')
        result = array.copy()
        with torch.inference_mode():
            for y in range(0, h, 384):
                for x in range(0, w, 384):
                    rh, rw = min(384, h-y), min(384, w-x)
                    support = mask[y:y+rh, x:x+rw] > 0
                    if not support.any():
                        continue
                    region = np.s_[y:y+512, x:x+512]
                    inp = torch.cat((
                        torch.from_numpy(po[region].astype(np.float32)/127.5-1).permute(2, 0, 1),
                        torch.from_numpy(pt[region].astype(np.float32)/127.5-1).permute(2, 0, 1),
                        torch.from_numpy((pm[region] > 0).astype(np.float32))[None],
                        torch.zeros((7, 512, 512))), 0)[None].to(self.device)
                    pred = self.head(inp)
                    if not torch.isfinite(pred).all():
                        raise ValueError('Nonfinite repair output')
                    pixels = np.clip(np.rint(pred[0, :, 64:64+rh, 64:64+rw].permute(1, 2, 0).cpu().numpy()*255), 0, 255).astype(np.uint8)
                    result[y:y+rh, x:x+rw][support] = pixels[support]
        return result, telea

    def run(self, image, *, mode='restore', mild_enhancement=True, blend_factor=1.0):
        if mode not in ('restore', 'enhance_only'):
            raise ValueError('Unknown restoration mode')
        if not isinstance(mild_enhancement, bool):
            raise ValueError('mild_enhancement must be boolean')
        if not 0 <= blend_factor <= 1:
            raise ValueError('blend_factor must be between 0 and 1')
        with self.lock:
            original = image.convert('RGB')
            array = np.array(original)
            mask = np.zeros(array.shape[:2], np.uint8)
            repaired, telea = array.copy(), array.copy()
            if mode == 'restore' and blend_factor > 0:
                mask = self.detector.detect(array)
                if mask.any():
                    repaired, telea = self.repair(array, mask)
            enhanced = mild(repaired) if mild_enhancement or mode == 'enhance_only' else repaired
            return {'final': Image.blend(original, Image.fromarray(enhanced), blend_factor),
                    'scratch_mask': Image.fromarray(mask), 'telea': Image.fromarray(telea),
                    'stage1_repaired': Image.fromarray(repaired), 'stage2_enhanced': Image.fromarray(enhanced)}

    def cleanup(self):
        with self.lock:
            self.head = None
