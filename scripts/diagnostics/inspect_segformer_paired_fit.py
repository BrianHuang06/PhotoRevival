"""Post-training fitting diagnostics only; never selects checkpoints or thresholds."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.training import refine_segformer_paired_dark as exp


def main():
    import torch
    exp.configure();p=exp.check();assert (exp.OUT/'frozen_selections.json').exists()
    results={}
    for arm in exp.ARMS:
        model=exp.load(arm).requires_grad_(False);cache={};normal=[];positive=[]
        def score_image(path):
            image=exp.rgb(path);key=exp.previous.base.digest(image)
            if key not in cache:
                with torch.inference_mode():cache[key]=model(exp.models.tensor(image,'cuda')).sigmoid()[0,0].cpu().numpy()
            return cache[key]
        for row in p['normal_train']:
            score=score_image(row['image']);known=exp.gray(row['label'])==0;hard=exp.gray(row['hard_mask'])>0
            normal.append({'id':row['id'],'normal_pixels':int(known.sum()),'selected_normal':int(((score>=.02)&known).sum()),
                           'initial_hard_pixels':int(hard.sum()),'remaining_initial_hard':int(((score>=.02)&hard).sum())})
        for row in p['real_train']:
            label=exp.gray(row['label']);positive_mask=label==1
            if not positive_mask.any():continue
            score=score_image(row['image']);positive.append({'id':row['id'],'positive_pixels':int(positive_mask.sum()),'selected_cores':int(((score>=.02)&positive_mask).sum())})
        added=[]
        for row in p['paired_train']:
            score=score_image(row['image']);mask=exp.gray(row['added_positive'])>0
            added.append({'id':row['id'],'added_pixels':int(mask.sum()),'detected':int(((score>=.02)&mask).sum())})
        results[arm]={'added_dark_sources':added,'added_dark_pixel_recall':sum(r['detected'] for r in added)/sum(r['added_pixels'] for r in added),'normal_sources':normal,'positive_sources':positive,'total_remaining_initial_hard':sum(r['remaining_initial_hard'] for r in normal),
                      'core_pixel_recall':sum(r['selected_cores'] for r in positive)/sum(r['positive_pixels'] for r in positive)}
        print('Training diagnostic',arm,'initial hard still selected',results[arm]['total_remaining_initial_hard'],'/201','original coreR',results[arm]['core_pixel_recall'],'new darkR',results[arm]['added_dark_pixel_recall'],flush=True)
        del model;torch.cuda.empty_cache()
    exp.write(exp.OUT/'training_diagnostic.json',{'arms':results,'scope':'Training-source fitting only, after fixed endpoint and threshold freeze; not generalization or checkpoint selection','script_sha256':exp.sha(__file__)})


if __name__=='__main__':main()
