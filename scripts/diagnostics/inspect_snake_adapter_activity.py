"""Supplementary frozen-weight activity check on fixed training examples only."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
import torch
from scripts.training import compare_snake_detail as exp


def main():
    exp.configure();p=exp.check();jobs=exp.read(exp.OUT/"training_manifest.json");records=[]
    selected=[next(j for j in jobs if j["group"]==g) for g in ("control","faint_bright","faint_dark","broken_bright","legacy_lines")]
    for arm in ("conv","snake"):
        ident=f"{arm}_s1";model=exp.detail.load(exp.OUT/ident/"endpoint.pt","cpu").eval().requires_grad_(False)
        threshold=exp.read(exp.OUT/ident/"selection.json")["threshold"]
        for job in selected:
            cache=job["versions"]["r0"];assert exp.sha(cache["path"])==cache["sha256"]
            with np.load(cache["path"]) as z:image=z["image"];truth=z["truth"];ignore=z["ignore"]
            x=exp.models.tensor(image,"cpu");stats={}
            def inspect(module,inputs,output):
                feature=inputs[0];stats["feature_rms"]=float(feature.square().mean().sqrt());stats["residual_rms"]=float(output.square().mean().sqrt())
                stats["relative_feature_rms"]=stats["residual_rms"]/stats["feature_rms"]
                if arm=="snake":
                    steps=module.offset_norm(module.offset(feature).float()).tanh()
                    moves=torch.cat((exp.detail.accumulate(steps[:,:6]),exp.detail.accumulate(steps[:,6:])),1)
                    stats["mean_absolute_offset_step_pixels"]=float(steps.abs().mean());stats["mean_absolute_accumulated_offset_pixels"]=float(moves.abs().mean())
            hook=model.detail_adapter.register_forward_hook(inspect)
            with torch.inference_mode():enabled=model(x).sigmoid()[0,0].numpy()
            hook.remove();hook=model.detail_adapter.register_forward_hook(lambda module,inputs,output:torch.zeros_like(output))
            with torch.inference_mode():disabled=model(x).sigmoid()[0,0].numpy()
            hook.remove();difference=np.abs(enabled-disabled)
            records.append(dict(arm=arm,run=ident,key=job["key"],group=job["group"],stats=stats,mean_score_change=float(difference.mean()),max_score_change=float(difference.max()),
                mask_flips=int(np.count_nonzero((enabled>=threshold)!=(disabled>=threshold))),positive_pixels=int(truth.sum()),
                known_positive_recall_enabled=float((enabled[truth]>=threshold).mean()) if truth.any() else None,
                known_positive_recall_disabled=float((disabled[truth]>=threshold).mean()) if truth.any() else None))
        del model
    exp.write(exp.OUT/"adapter_activity.json",dict(created_utc=exp.now(),role="Supplementary mechanistic diagnostic,not a new independently trained control or validation metric",
        selection="First training job of each listed group,seed1 only; no historical evaluation inputs",post_hoc=True,weights_modified=False,
        intervention="Zero residual output with the same trained backbone/head; separate ordinary-conv training control remains the formal comparator",
        records=records,script_sha256=exp.sha(__file__)))
    print("ACTIVITY CHECK",[{k:r[k] for k in ("arm","group","stats","mean_score_change","max_score_change","mask_flips")} for r in records],flush=True)


if __name__=="__main__":main()
