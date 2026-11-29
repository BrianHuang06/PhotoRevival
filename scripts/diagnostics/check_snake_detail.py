"""Independent operator checks and native512 resource probe, before training."""
from __future__ import annotations
import gc
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
import torch
from torch.nn import functional as F
from photo_revival import snake_detail_models as m
from scripts.training import compare_cldice_scratch_detector as prior


def operator_checks():
    torch.manual_seed(11)
    x=torch.randn(2,3,5,9,dtype=torch.float32)
    increments=torch.rand(2,6,5,9)*1.6-.8
    checks=[]
    for axis in (0,1):
        values=m.sample(x,increments,axis).reshape(2,3,7,5,9).numpy()
        expected=np.empty_like(values);xn=x.numpy();inc=increments.numpy()
        for b in range(2):
            for y in range(5):
                for xx in range(9):
                    displacements=[float(inc[b,k:3,y,xx].sum()) for k in range(3)]+[0.]+[float(inc[b,3:k,y,xx].sum()) for k in range(4,7)]
                    for k,offset in enumerate(displacements):
                        yy=np.clip(y+(offset if axis==0 else k-3),0,4)
                        xxx=np.clip(xx+(k-3 if axis==0 else offset),0,8)
                        y0,x0=int(np.floor(yy)),int(np.floor(xxx));y1,x1=min(y0+1,4),min(x0+1,8)
                        fy,fx=yy-y0,xxx-x0
                        expected[b,:,k,y,xx]=(1-fy)*((1-fx)*xn[b,:,y0,x0]+fx*xn[b,:,y0,x1])+fy*((1-fx)*xn[b,:,y1,x0]+fx*xn[b,:,y1,x1])
        error=float(np.max(np.abs(values-expected)));assert error<3e-6
        zero=m.sample(x,torch.zeros_like(increments),axis)
        weight=torch.randn(4,3,7)
        actual=F.conv2d(zero,weight.reshape(4,21,1,1))
        pad=(3,3,0,0) if axis==0 else (0,0,3,3)
        kernel=weight.reshape(4,3,1,7) if axis==0 else weight.reshape(4,3,7,1)
        reference=F.conv2d(F.pad(x,pad,mode="replicate"),kernel)
        assert torch.allclose(actual,reference,atol=6e-6,rtol=2e-6)
        steps=increments.clone().requires_grad_(True)
        # A linear ramp makes the perpendicular offset derivative analytic.
        ramp=(torch.arange(5)[:,None]*10+torch.arange(9)[None,:]).float()[None,None].repeat(2,1,1,1)
        ramp_result=m.sample(ramp,steps,axis).reshape(2,1,7,5,9)
        scalar=ramp_result[0,0,4,2,4];grad=torch.autograd.grad(scalar,steps)[0]
        assert abs(float(grad[0,3,2,4])-(10 if axis==0 else 1))<1e-4
        assert int(torch.count_nonzero(grad))==1
        checks.append(dict(axis=axis,numpy_bilinear_max_error=error,zero_offset_matches_directional_convolution=True,analytic_offset_gradient=True))
    return checks


def run():
    prior.configure();p=prior.check();out=ROOT/"artifacts/evaluations/segformer_snake_detail_20261025";out.mkdir(parents=True,exist_ok=True)
    assert not (out/"protocol.json").exists()
    checks=operator_checks();jobs=prior.read(prior.OLD/"training_manifest.json")
    job=next(j for j in jobs if j["group"]=="faint_dark")
    with np.load(job["versions"]["r0"]["path"]) as z:
        image=z["image"];target=torch.from_numpy(z["truth"].astype(np.float32))[None,None].cuda();valid=torch.from_numpy((~z["ignore"]).astype(np.float32))[None,None].cuda()
    x=prior.models.tensor(image,"cuda")
    base=prior.base.previous.load_model(p["initialization"]["path"]).eval()
    with torch.inference_mode():initial=base(x).detach()
    resources={}
    for arm in ("baseline","conv","snake"):
        model=base if arm=="baseline" else m.initialize(arm,p["initialization"]["path"])
        model.eval()
        with torch.inference_mode():assert torch.equal(model(x),initial),arm
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for _ in range(4):model(x)
            torch.cuda.synchronize();tick=time.perf_counter()
            for _ in range(12):model(x)
            torch.cuda.synchronize();latency=(time.perf_counter()-tick)/12
        timing=[];active={}
        if arm!="baseline":
            prior.models.training_mode(model);optimizer=prior.models.optimizer(model);scaler=torch.amp.GradScaler("cuda",init_scale=256.)
            for group,lr in zip(optimizer.param_groups,(5e-6,5e-5)):group["lr"]=lr
            for step in range(3):
                tick=time.perf_counter();optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):logits=model(x)
                loss=prior.base.parent.loss_value(logits,target,valid,False);scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if step==2:
                    active={n:float(v.grad.norm()) for n,v in model.named_parameters() if n.startswith("detail_adapter.")}
                    assert all(np.isfinite(v) and v>0 for v in active.values()),active
                before=scaler.get_scale();scaler.step(optimizer);scaler.update();assert scaler.get_scale()>=before
                torch.cuda.synchronize();timing.append(time.perf_counter()-tick)
            del optimizer,scaler,logits,loss
        resources[arm]=dict(parameters=sum(v.numel() for v in model.parameters()),initial_logits_exact=True,inference_seconds_per_native512=latency,
            peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,training_step_seconds=timing,adapter_gradient_norms=active)
        print("PREFLIGHT",arm,resources[arm],flush=True)
        if arm!="baseline":del model;gc.collect();torch.cuda.empty_cache()
    assert resources["snake"]["peak_reserved_GiB"]<6.5
    extras={a:resources[a]["parameters"]-resources["baseline"]["parameters"] for a in m.ARMS}
    assert abs(extras["snake"]-extras["conv"])/extras["snake"]<.05
    prior.write(out/"preflight.json",dict(status="passed",created_utc=prior.now(),operator_checks=checks,resources=resources,additional_parameters=extras,
        numeric_script_sha256=prior.sha(__file__),model_sha256=prior.sha(m.__file__),probe_job=job["key"],probe_cache_sha256=job["versions"]["r0"]["sha256"],
        preflight_weights_discarded=True,training_started=False,cuda_grid_sample_backward_may_be_nondeterministic=True))


if __name__=="__main__":run()
