"""Three-update feasibility check only; no checkpoint or production mutation."""
import sys, time, hashlib, json, functools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import finetune_eomt_20261115 as base
import torch
from torch.utils.checkpoint import checkpoint
OUT=ROOT/'artifacts/evaluations/eomt_full_feasibility_20261115'
def digest(v):
    return hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'result.json').exists()
    base.setup();torch.manual_seed(2026111501);torch.cuda.manual_seed_all(2026111501)
    protocol=base.read(base.OUT/'protocol.json')
    model=base.load_model(protocol['source']['path']).requires_grad_(True)
    teacher=base.load_model(protocol['source']['path'])
    # Explicit non-reentrant recomputation while retaining the prior eval-mode
    # attention behavior; this release disables its built-in checkpoint switch.
    for layer in model.layers:
        original=layer.forward
        def recompute(*args,_forward=original,**kwargs):
            return checkpoint(_forward,*args,use_reentrant=False,**kwargs)
        layer.forward=recompute
    opt=base.optimizer(model)
    for group in opt.param_groups:group['foreach']=False
    schedule=base.read(protocol['schedule_path'])
    samples=[next(x for x in schedule if x['kind']==kind) for kind in ('material','replay','clean')]
    before={n:digest(v) for n,v in model.named_parameters()}
    total=sum(v.numel() for v in model.parameters())
    base.write(OUT/'protocol.json',dict(scope='3 implementation updates only; no formal training/checkpoint',training_script_sha256=base.sha(ROOT/'scripts/training/finetune_eomt_20261115.py'),script_sha256=base.sha(__file__),parent_protocol_sha256=base.sha(base.OUT/'protocol.json'),parameters=total,trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),precision='BF16 autocast, FP32 masters/state/loss',resolution=512,batch=1,checkpointing='all24blocks non-reentrant, eval mode unchanged',optimizer='same prior AdamW, foreach=False to limit temporary allocations',hardware=torch.cuda.get_device_name()))
    logs=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    try:
        for i,item in enumerate(samples):
            t=time.monotonic();row=base.step(model,teacher,opt,item,(i+1)/50)
            row.update(step=i+1,kind=item['kind'],seconds=time.monotonic()-t,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            logs.append(row);base.write(OUT/'logs.json',logs);print(json.dumps(row),flush=True)
        unchanged=[n for n,v in model.named_parameters() if digest(v)==before[n]]
        missing_grad=[n for n,v in model.named_parameters() if v.grad is None]
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in model.parameters())
        assert all(v.dtype==torch.float32 for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
        assert not missing_grad,missing_grad
        assert digest(model.embeddings.patch_embeddings.weight)!=before['embeddings.patch_embeddings.weight']
        result=dict(passed=True,steps=3,seconds=time.monotonic()-start,parameters=total,trainable_parameters=total,changed_tensors=len(before)-len(unchanged),total_tensors=len(before),unchanged_tensors=unchanged,missing_gradient_tensors=missing_grad,fp32_master_optimizer=True,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,formal_training_started=False,checkpoint_saved=False)
    except Exception as exc:
        result=dict(passed=False,completed_steps=len(logs),error=repr(exc),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,formal_training_started=False,checkpoint_saved=False)
        base.write(OUT/'result.json',result);raise
    base.write(OUT/'result.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
