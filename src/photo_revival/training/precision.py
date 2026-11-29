"""Precision policy for new training runs (historical frozen runners are unchanged)."""
from contextlib import contextmanager
import torch

DEFAULT_PRECISION = 'bf16'

def validate_precision(precision=DEFAULT_PRECISION, device='cuda'):
    if precision not in ('bf16', 'fp32'):
        raise ValueError('Training precision must be bf16 or explicit fp32.')
    device = torch.device(device)
    if precision == 'bf16':
        if device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('Default BF16 training requires a supported CUDA GPU; no silent fallback.')
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError('This CUDA GPU does not support BF16; choose FP32 explicitly for a documented exception.')

@contextmanager
def training_autocast(precision=DEFAULT_PRECISION, device='cuda'):
    """Wrap forward only; keep losses/backward/optimizer outside this context."""
    validate_precision(precision, device)
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=precision=='bf16'):
        yield

def a_forward(model, inputs, precision=DEFAULT_PRECISION):
    """Same A parameters/architecture; final tanh/residual arithmetic stays FP32."""
    if inputs.dtype != torch.float32 or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Keep A inputs and master parameters FP32; use autocast rather than model.bfloat16().')
    handle=model.output.register_forward_hook(lambda module,args,result:result.float())
    try:
        with training_autocast(precision, inputs.device):
            prediction=model(inputs)
        return prediction.float()
    finally:
        handle.remove()
