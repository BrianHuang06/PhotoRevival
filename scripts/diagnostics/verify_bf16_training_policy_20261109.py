"""Check actual layer dtypes, FP32 compatibility, and default CLI behavior."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch
from scripts.training.train_A import parser,read,write,HEAD,load_head,sha
from photo_revival.training.precision import a_forward,validate_precision
torch.set_num_threads(4)
assert parser().parse_args(['--output','unused']).precision=='bf16'
try:validate_precision('bf16','cpu')
except RuntimeError:pass
else:raise AssertionError('CPU must not silently substitute for requested CUDA BF16')
model=load_head(HEAD,'cuda');x=torch.randn(1,14,64,64,device='cuda');observed=[]
hook=model.encoder1.layers[0].register_forward_hook(lambda module,args,result:observed.append(str(result.dtype)))
with torch.no_grad():
    native=model(x);fp32=a_forward(model,x,'fp32');bf16=a_forward(model,x)
assert torch.equal(native,fp32)
assert observed==['torch.float32','torch.float32','torch.bfloat16'],observed
assert bf16.dtype==torch.float32 and torch.isfinite(bf16).all()
assert not model.output._forward_hooks
hook.remove()
folder=ROOT/'artifacts/evaluations/bf16_entry_smoke_20261109';p=read(folder/'protocol.json');t=read(folder/'training.json')
assert p['precision']==t['precision']=='bf16' and t['steps']==2 and t['reload_fp32_max_error']==0
assert sha(HEAD)==p['initial_sha256']
state=torch.load(folder/'head.pt',map_location='cpu',weights_only=True)['model_state'];base=model.state_dict()
assert all(v.dtype==torch.float32 for v in state.values())
assert any(not torch.equal(v,base[k].cpu()) for k,v in state.items())
result=dict(status='passed',default_precision='bf16',actual_first_convolution_dtype=observed[-1],output_dtype=str(bf16.dtype),explicit_fp32_matches_native=True,cpu_bf16_rejected=True,hook_removed=True,optimizer_updates_completed=2,saved_parameters_dtype='float32',saved_model_loads_in_existing_FP32_pipeline=True,reload_max_error=0,production_checkpoint_unchanged=True,quality_evaluated=False)
write(folder/'verification.json',result);print(result)
