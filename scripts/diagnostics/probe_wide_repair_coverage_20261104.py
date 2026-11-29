"""Synthetic-only oracle support probe after candidate selection; not a deployable result."""
from pathlib import Path
import sys,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from photo_revival.wide_repair_research import OUT,load,tiled,read,write
from photo_revival.lama_preserve_research import BASE
from scripts.evaluation.evaluate_wide_repair_20261104 import measured

def main():
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    arm=read(OUT/'selection.json')['selected'];model=load(arm);raw=torch.jit.load(str(BASE),map_location='cuda').eval()
    old={r['id']:r for r in read(OUT/'development.json')};records=[]
    for r in read(OUT/'manifest.json'):
        if r['split']!='development' or not r['kind'].startswith('wide_'):continue
        with np.load(r['path']) as z:a,y,v,d,s=[z[k] for k in ['x','y','valid','damage','score1']]
        auto=s>=.1;union=(auto|(d>0)).astype(np.uint8)*255
        # Scores stay fixed: only the completeness of support changes.
        new=tiled(model,a,union,s);base=tiled(raw,a,union,s,adapted=False);proposal=tiled(model.lama,a,union,s,adapted=False)
        records.append(dict(id=r['id'],kind=r['kind'],source=r['source'],arms=dict(trained_auto=old[r['id']]['arms'][arm],trained_complete=measured(new,y,v,d,union),pretrained_complete=measured(base,y,v,d,union),trained_decoder_complete=measured(proposal,y,v,d,union))))
        if len(records)%10==0:print('SYNTHETIC SUPPORT PROBE',len(records),flush=True)
    totals=collections.defaultdict(collections.Counter)
    for r in records:
        for name,v in r['arms'].items():totals[name].update(v)
    summary={name:dict(core_mse=v['core_squared_error']/max(v['core_pixels'],1),damage_mse=v['damage_squared_error']/max(v['damage_pixels'],1),normal_mae=v['normal_absolute_error']/max(v['normal_pixels'],1)) for name,v in totals.items()}
    write(OUT/'coverage_probe.json',dict(scope='38 synthetic development pairs ONLY; oracle support union of actual automatic mask and known synthetic damage; score unchanged; not automated end-to-end performance; no real photo mask changed; probe after frozen candidate selection cannot alter choice',summary=summary,records=records))
    print(summary,flush=True)
if __name__=='__main__':main()
