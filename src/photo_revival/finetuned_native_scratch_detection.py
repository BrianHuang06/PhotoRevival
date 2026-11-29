"""Explicitly configured native512 research detector; no production switch."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from photo_revival.learned_scratch_detection import _LOCK, _load_model
from photo_revival.scratch_detection import ScratchDetection

ROOT=Path(__file__).resolve().parents[2]


def _sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


class FineTunedNative512ScratchDetector:
    """Load a hash-bound experiment configuration and predict from the image only.

    Input must already be512x512 uint8 grayscale, RGB or RGBA. The constructor
    requires an explicit configuration; it never replaces the default detector.
    """

    VERSION='local-unet-native512-finetuned-v1'

    def __init__(self,config_path):
        import torch
        self.config_path=Path(config_path).resolve()
        config=json.loads(self.config_path.read_text(encoding='utf-8-sig'))
        self.config=config
        threshold=config['threshold']
        if isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Invalid selected threshold')
        if config['native_size'] != 512 or config['confirmation_gate_passed'] is not True:
            raise ValueError('This entry requires a confirmed native512 experiment configuration')
        self.threshold=float(threshold)
        for path,digest in config['bindings'].items():
            if _sha(ROOT/path) != digest:
                raise ValueError('Changed experiment file: '+path)
        checkpoint_path=ROOT/config['checkpoint_path']
        if _sha(checkpoint_path) != config['checkpoint_sha256']:
            raise ValueError('Fine-tuned checkpoint changed')
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
        with _LOCK:
            original,self.provenance=_load_model()
            if checkpoint['base_sha256'] != self.provenance['weights_sha256'] or checkpoint['base_sha256'] != config['base_sha256']:
                raise ValueError('Base weights do not match fine-tuning provenance')
            if checkpoint['protocol_sha256'] != config['protocol_sha256'] or checkpoint['native_size'] != 512:
                raise ValueError('Fine-tuning protocol mismatch')
            self.model=copy.deepcopy(original).float().eval().requires_grad_(False)
        parameters=dict(self.model.named_parameters())
        state=checkpoint['trainable_state']
        if set(state) != set(config['trainable_names']):
            raise ValueError('Unexpected trained parameter set')
        with torch.no_grad():
            for name,value in state.items():
                if not name.startswith(('up_path.2.','up_path.3.','last.')) or name not in parameters:
                    raise ValueError('Unexpected decoder parameter')
                if value.shape != parameters[name].shape or not bool(torch.isfinite(value).all()):
                    raise ValueError('Invalid checkpoint tensor')
                parameters[name].copy_(value)

    def detect(self,image):
        return self.detect_with_details(image).mask

    def detect_with_details(self,image):
        import torch
        started=time.perf_counter()
        image=np.asarray(image)
        if image.dtype != np.uint8 or image.shape[:2] != (512,512):
            raise ValueError('FineTunedNative512ScratchDetector requires native512 uint8 input')
        if image.ndim != 2 and not (image.ndim == 3 and image.shape[2] in (3,4)):
            raise ValueError('Expected grayscale, RGB or RGBA')
        gray=np.array(Image.fromarray(image[...,:3] if image.ndim==3 else image).convert('L'))
        tensor=torch.from_numpy(gray).float()[None,None]/127.5-1
        with torch.inference_mode():
            score=torch.sigmoid(self.model(tensor))[0,0].numpy().copy()
        if not np.isfinite(score).all():
            raise RuntimeError('Nonfinite detector response')
        mask=(score>=self.threshold).astype(np.uint8)*255
        return ScratchDetection(mask,score,dict(algorithm=self.VERSION,threshold=self.threshold,
            device='cpu',network_size=[512,512],network_calls=1,uses_annotations=False,
            mask_origin='automatic_algorithm',score_is_probability=False,score_type='uncalibrated_sigmoid',
            checkpoint_path=self.config['checkpoint_path'],checkpoint_sha256=self.config['checkpoint_sha256'],
            training_protocol_sha256=self.config['protocol_sha256'],configuration_path=str(self.config_path),
            coverage=float(np.count_nonzero(mask)/mask.size),seconds=time.perf_counter()-started,
            limitations=self.config['limitations'],**self.provenance))
