"""Training-only fitting diagnostic after weights and operating points freeze."""
import gc,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.training import refine_segformer_boundary_guard as exp


def main():
    import torch
    exp.configure();p=exp.check();frozen=exp.read(exp.OUT/'frozen_selections.json');results={}
    images={r['id']:r['image'] for r in p['real_train']+p['normal_train']+p['paired_train']}
    for arm in exp.ARMS:
        model=exp.load(arm).requires_grad_(False);scores={}
        for sid,path in images.items():
            with torch.inference_mode(): scores[sid]=model(exp.models.tensor(exp.rgb(path),'cuda')).sigmoid()[0,0].cpu().numpy()
        results[arm]={}
        for key,t in (('fixed',exp.PRIMARY),('calibrated',frozen[arm]['calibrated_supplement_threshold'])):
            core=found=dark=dfound=hard=hfound=guard=gfound=0
            for r in p['real_train']:
                m=exp.gray(r['label'])==1;core+=int(m.sum());found+=int(((scores[r['id']]>=t)&m).sum())
            for r in p['paired_train']:
                m=exp.gray(r['added_positive'])>0;dark+=int(m.sum());dfound+=int(((scores[r['id']]>=t)&m).sum())
            for r in p['normal_train']:
                m=exp.gray(r['hard_mask'])>0;hard+=int(m.sum());hfound+=int(((scores[r['id']]>=t)&m).sum())
            for r in p['guard_train']:
                m=exp.gray(r['guard'])>0;guard+=int(m.sum());gfound+=int(((scores[r['id']]>=t)&m).sum())
            results[arm][key]={'threshold':t,'original_core':core,'original_core_selected':found,'added_dark_core':dark,'added_dark_selected':dfound,
                              'hard_normals':hard,'hard_normals_selected':hfound,'new_guard':guard,'new_guard_selected':gfound}
        del model;gc.collect();torch.cuda.empty_cache()
    exp.write(exp.OUT/'training_diagnostic.json',{'arms':results,'only_training_fit':True,'used_for_selection':False})
    print(results,flush=True)


if __name__=='__main__':main()
