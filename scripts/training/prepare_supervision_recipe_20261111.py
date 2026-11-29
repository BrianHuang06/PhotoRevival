"""Freeze a paired, same-budget conditioning comparison before either arm trains."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig
from photo_revival.training.supervision_dataset import SupervisionDataset
from photo_revival.training.supervision_lora_trainer import read,write,sha,latent_role_weights

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_supervision_recipe_20261111'
RELEASE=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_v2_20261110')
WEIGHTS=Path('D:/PhotoRevivalData/experiments/sdxl_supervision_recipe_20261111')


def main():
    if (OUT/'protocol.json').exists(): raise FileExistsError('Protocol already frozen')
    ds=SupervisionDataset(RELEASE,verify_hashes=True)
    sources=defaultdict(lambda:defaultdict(list))
    # Screen only training role availability; do not inspect validation outcomes.
    for i,e in enumerate(ds.entries):
        if e['condition']!='automatic': continue
        sample=ds[i]
        weights=latent_role_weights(*[torch.from_numpy(sample[k])[None] for k in
            ('repair_mask','protect_mask','trusted_reference')],(64,64))
        if weights.sum()>0:
            sources[e['source']]['identity' if e['role']=='normal_only' else 'degraded'].append(e)
    rng=np.random.default_rng(20261111);names=sorted(sources);rng.shuffle(names)
    assert len(names)==568 and all(sources[s]['degraded'] for s in names)
    # Move a missing-identity source off identity slots; preserve all sources once.
    for i,name in enumerate(names):
        if i%4==0 and not sources[name]['identity']:
            j=next(j for j in range(len(names)) if j%4!=0 and sources[names[j]]['identity'])
            names[i],names[j]=names[j],names[i]
    entries={e['id']:e for e in ds.entries};schedule=[]
    for i,name in enumerate(names):
        kind='identity' if i%4==0 else 'degraded'
        candidates=sorted(sources[name][kind],key=lambda e:e['id'])
        chosen=candidates[int(rng.integers(len(candidates)))];auto=chosen['id']
        mixed=chosen['row_id']+'__full_coverage' if i%4 in (2,3) else auto
        assert mixed in entries
        schedule.append(dict(index=i,source=name,row_id=chosen['row_id'],automatic=auto,mixed=mixed,
                             sample_seed=420000+i,flip=bool(rng.integers(2))))
    OUT.mkdir(parents=True,exist_ok=True);write(OUT/'schedule.json',schedule)
    configs={}
    for arm in ('automatic','mixed'):
        config=DiffusionLoRAConfig(base_model='D:/PhotoRevivalData/models/sdxl-inpainting-0.1',
            manifest=str(RELEASE/'train.json'),output_dir=str(WEIGHTS/arm),mask_mode='external',
            lora_r=8,lora_alpha=8,lora_targets='qkv_out',learning_rate=2e-5,
            gradient_accumulation=4,epochs=1,max_train_steps=142,warmup_steps=10,
            use_ema=False,allow_assistant_visual=True,mask_normalized_loss=True,
            mask_context_weight=0,noise_offset=.1,seed=42,eval_every=100,save_every=100)
        config.validate();config.save(OUT/f'{arm}_config.json');configs[arm]=str(OUT/f'{arm}_config.json')
    # Fixed full validation, plus 8 historical real crops (regression only).
    validation=read(RELEASE/'validation.json')
    real=read(ROOT/'artifacts/evaluations/sdxl_r8_full_20261109/real_cases.json')
    focus=['D070','D071','D021','D038','N134','N081','P039','D005']
    real=[next(r for r in real if r['id']==id_) for id_ in focus]
    write(OUT/'real_cases.json',real)
    data_paths=[RELEASE/'train.json',RELEASE/'validation.json',RELEASE/'training_conditions.json',
        RELEASE/'protocol.json',RELEASE/'verification.json',OUT/'schedule.json',OUT/'real_cases.json',
        *map(Path,configs.values())]
    impl=[ROOT/'scripts/training/train_diffusion_lora.py',Path(__file__),
          ROOT/'src/photo_revival/training/supervision_lora_trainer.py',
          ROOT/'src/photo_revival/training/supervision_dataset.py',
          ROOT/'src/photo_revival/training/diffusion_lora_trainer.py',
          ROOT/'src/photo_revival/training/precision.py',ROOT/'src/photo_revival/training/method_lock.py',
          ROOT/'scripts/evaluation/evaluate_supervision_recipe_20261111.py']
    protocol=dict(date='2026-11-11',authorization='User explicitly requested training-recipe verification',
        arms=['automatic','mixed'],release=str(RELEASE),schedule=str(OUT/'schedule.json'),configs=configs,
        method='fixed hard010 -> original SDXL Inpainting + standard attention LoRA',
        comparison='Same source, input, target, initialization, random seeds, budget and role loss; only conditioning changes.',
        budget=dict(sources=568,samples_per_arm=568,optimizer_updates_per_arm=142,
                    scope='Short screening run, one selected case per source; not a full pass through all2272 pairs or convergence claim'),
        pool_counts={arm:dict(Counter(entries[r[arm]]['condition']+':'+entries[r[arm]]['role'] for r in schedule)) for arm in ('automatic','mixed')},
        protect_weight=1.0,loss='Separate area-normalized repair/protect epsilon MSE with min-SNR5; conservative trusted latent blocks; no RGB/perceptual loss or context-ring loss',
        precision='BF16 autocast; FP32 LoRA masters, AdamW states, reductions and VAE; no GradScaler',
        evaluation=dict(validation_cases=116,validation_sources=29,real_regression_cases=8,
            strength=.4,planned_steps=30,actual_steps=12,guidance=7.5,seed=42,
            geometry='Whole512 for prepared validation; deterministic most-selected512 crop for real regression, not full-photo outputs',
            masks='Only byte-identical automatic masks, no oracle evaluation or detector changes',
            endpoints='base SDXL, automatic final, mixed final; no checkpoint selection'),
        acceptance=dict(primary='mixed vs automatic: source-macro selected-normal MAE and selected-damage MSE both lower',
            all_damage_mse='must not worsen',base_guard='both primary metrics no worse than untrained base',
            uncertainty='paired source bootstrap95%; if intervals include0, report suggestive not established',
            visual_guard='Check real crops and validation worst cases for new severe artifacts; no automatic deployment',
            limitations='One training seed; validation reused as development, real crops historically viewed; no blind-test claim'),
        data_hashes={str(path):sha(path) for path in data_paths},
        implementation_hashes={str(path):sha(path) for path in impl},production_changed=False)
    write(OUT/'protocol.json',protocol)
    print(protocol['pool_counts'],flush=True)


if __name__=='__main__':main()
