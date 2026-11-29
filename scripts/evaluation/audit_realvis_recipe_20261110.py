from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation')]
from evaluate_sdxl_legacy_repro_20261110 import read,write,sha

def main():
 import torch
 from safetensors.torch import load_file
 out=ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110'
 results={}
 for arm in ('control','improved'):
  folder=Path(f'D:/PhotoRevivalData/experiments/realvis_lora_recipe_20261110/{arm}')
  if not (out/f'{arm}_completion.json').exists():continue
  summary=read(folder/'training_summary.json')
  trace=[json.loads(line) for line in (folder/'training_memory.jsonl').read_text().splitlines()]
  forward=[r for r in trace if r['stage']=='after_unet_forward']
  updates=[r for r in trace if r['stage']=='after_optimizer_step']
  weights=load_file(str(folder/'final/adapter_model.safetensors'))
  audit=dict(forward_samples=len(forward),optimizer_updates=len(updates),
    all_bf16=all(r['prediction_dtype']=='torch.bfloat16' for r in forward),
    all_gradients_finite=all(torch.isfinite(torch.tensor(r['gradient_norm'])).item() for r in updates),
    all_weights_finite=all(torch.isfinite(v).all().item() for v in weights.values()),
    master_dtypes=sorted({str(v.dtype) for v in weights.values()}),
    nonzero_B=sum(bool(v.count_nonzero()) for k,v in weights.items() if 'lora_B' in k),
    checkpoint_sha256=sha(folder/'final/adapter_model.safetensors'),
    actual_loss_downsample='area of separate pixel-level regions' if arm=='improved' else 'historical max_pool; identity fallback full-image')
  assert audit['forward_samples']==2284 and audit['optimizer_updates']==571
  assert audit['all_bf16'] and audit['all_gradients_finite'] and audit['all_weights_finite']
  assert audit['master_dtypes']==['torch.float32'] and audit['nonzero_B']==560
  results[arm]=audit
 write(out/'training_audit.json',results)
 print(json.dumps(results,indent=2))

if __name__=='__main__':main()
