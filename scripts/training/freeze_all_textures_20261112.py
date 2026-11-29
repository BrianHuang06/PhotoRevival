"""Freeze the newly authorized all-donor two-pass experiment before updates."""
from pathlib import Path
from collections import Counter,defaultdict
import math,json
import numpy as np
import torch
from photo_revival.training.supervision_lora_trainer import read,write,sha,latent_role_weights,verify_protocol
from photo_revival.training.supervision_dataset import SupervisionDataset
from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig
from photo_revival.training.method_lock import check_method_lock
from photo_revival.training.precision import validate_precision
from scripts.training.train_all_textures_20261112 import ROOT,OUT,DATA,WEIGHTS

def main():
    if (OUT/'evaluation_protocol.json').exists():verify_protocol(OUT/'protocol.json');verify_protocol(OUT/'evaluation_protocol.json');print('Frozen protocols verified');return
    assert not (OUT/'protocol.json').exists(),'Incomplete freeze requires explicit amendment'
    assert read(DATA/'verification.json')['passed'];assert (OUT/'evaluation_cases.json').exists()
    validate_precision('bf16');torch.set_num_threads(4)
    ds=SupervisionDataset(DATA,verify_hashes=True);base=[];skipped=[]
    for i,e in enumerate(ds.entries):
        sample=ds.load(i);r=ds.rows[e['row_id']]
        w=latent_role_weights(*[torch.from_numpy(sample[k])[None] for k in ('repair_mask','protect_mask','trusted_reference')],(128,128))
        latent_mask=torch.nn.functional.interpolate(torch.from_numpy(sample['condition_mask'])[None],size=(128,128),mode='nearest')
        if not w.any() or not latent_mask.any():
            skipped.append(dict(id=e['id'],reason='empty conservative latent supervision' if not w.any() else 'condition disappears at128x128'));continue
        if e['condition']=='full_coverage':assert w[:,0].sum()>0
        base.append(dict(source=r['source'],row_id=e['row_id'],entry_id=e['id'],condition=e['condition'],role=e['role'],texture=r['texture'],
            flip=False,cache_index=len(base),vae_seed=1210000+len(base),loss_weight=1.0))
    full_counts=Counter(s['texture'] for s in base if s['condition']=='full_coverage')
    assert len(full_counts)==250,'Every donor must retain real, nonempty repair conditions'
    donor_mass=sum(full_counts.values())/250
    for s in base:
        if s['condition']=='full_coverage':s['loss_weight']=donor_mass/full_counts[s['texture']]
    counts=defaultdict(float)
    for s in base:
        if s['condition']=='full_coverage':counts[s['texture']]+=s['loss_weight']
    assert len(counts)==250 and max(counts.values())-min(counts.values())<1e-6
    rng=np.random.default_rng(20261112);schedule=[]
    for epoch in range(2):
        for index in rng.permutation(len(base)):
            schedule.append(dict(base[int(index)],epoch=epoch+1,index=len(schedule),training_seed=2210000+len(schedule)))
    write(OUT/'schedule.json',schedule)
    cfg=DiffusionLoRAConfig.from_json(ROOT/'artifacts/evaluations/sdxl_train1024_20261111/config.json')
    cfg.manifest=str(DATA/'train.json');cfg.output_dir=str(WEIGHTS/'mixed');cfg.epochs=2;cfg.max_train_steps=math.ceil(len(schedule)/cfg.gradient_accumulation)
    cfg.validate();method=check_method_lock(cfg);cfg.save(OUT/'config.json')
    prior=verify_protocol(ROOT/'artifacts/evaluations/visible_damage1024_20261111/protocol.json')
    current=Path('D:/PhotoRevivalData/experiments/sdxl_train1024_20261111/mixed/final')
    current_cfg=read(Path(prior['config']));assert all(getattr(cfg,k)==current_cfg[k] for k in ['prompt','base_model','precision','weight_variant','resolution'])
    assert sha(current/'adapter_model.safetensors')==read(current.parent/'training_summary.json')['adapter_sha256']
    historical=read(ROOT/'artifacts/evaluations/sdxl_train1024_20261111/protocol_v2.json')
    impl={p:sha(p) for p in historical['implementation_hashes']}
    for rel in ['scripts/diagnostics/audit_texture_learning_20261112.py','scripts/data/prepare_all_textures_20261112.py','scripts/training/train_all_textures_20261112.py','scripts/training/freeze_all_textures_20261112.py','scripts/training/run_all_textures_20261112.py','scripts/evaluation/evaluate_all_textures_20261112.py','scripts/evaluation/evaluate_sdxl_1024_20261111_v3.py','scripts/evaluation/restore_visible_damage_20261111.py']:
        p=ROOT/rel;impl[str(p)]=sha(p)
    amended_builder=ROOT/'scripts/data/prepare_all_textures_20261112_v2.py'
    impl[str(amended_builder)]=sha(amended_builder)
    detail_builder=ROOT/'scripts/data/add_native_texture_details_20261112.py'
    impl[str(detail_builder)]=sha(detail_builder)
    paths=[DATA/(n+'.json') for n in ['train','validation','training_conditions','donors','protocol','build_protocol','verification']]
    ancestor=Path('D:/PhotoRevivalData/datasets/all_textures1024_20261112')
    paths += [ancestor/'build_protocol.json',ancestor/'build_protocol_v2.json',ancestor/'verification.json',DATA/'native_detail_plan.json',OUT/'data_preparation_amendment.json',OUT/'mask_scale_preflight.json',OUT/'environment.json',OUT/'preflight_code_checks.json']
    assert read(OUT/'data_visual_review.json')['status']=='reviewed_samples'
    paths += [OUT/'schedule.json',OUT/'config.json',OUT/'evaluation_cases.json',OUT/'data_visual_review.json',ROOT/'artifacts/data/texture_learning_20261112/coverage_plan.json',current/'adapter_model.safetensors',current/'adapter_config.json']
    p=dict(date='2026-11-12',authorization='User: 整理全部素材后重新训练并推理评测',config=str(OUT/'config.json'),release=str(DATA),schedule=str(OUT/'schedule.json'),method_check=method,
        budget=dict(materials=250,sources=568,prepared_pairs=read(DATA/'verification.json')['train_pairs'],damaged_pairs=read(DATA/'verification.json')['damaged_train_pairs'],native_detail_pairs=500,unique_conditions=len(base),scheduled_samples=len(schedule),optimizer_updates=cfg.max_train_steps,epochs=2,endpoint='final only; no automatic extension'),
        precision='CUDA BF16 UNet autocast; FP32 VAE/master parameters/AdamW/loss; no GradScaler',working_resolution=1024,time_ids=[1024,1024,0,0,1024,1024],protect_weight=1.0,
        initialization='Fresh original SDXL rank8/alpha8 LoRA seed42; not continuation of previous failed endpoint',
        loss='Same area-normalized repair/protect epsilon MSE minSNR5; primary known-visible samples weighted so every donor has equal total weight per epoch',
        sampling=dict(primary_equal_donor_weight=counts,condition_counts=dict(Counter(s['condition']+':'+s['role'] for s in base)),skipped_empty_latent_conditions=skipped),
        cache='Memoize deterministic FP32 clean-photo posterior parameters by target hash/flip; verify reloaded seeded sample is exactly equal. Independent seeded posterior sample per unique condition; sampled entry latents reused in two epochs with distinct diffusion noise/timestep seeds.',
        acceptance='Every donor must improve visible-region MSE vs input and be no worse than current; report exact pass count rather than asserting learned all. Visual checks for structural artifacts and8 real fixed-detector cases required. No automatic promotion.',
        limitations='Known-material new-photo development; one full-view tone per donor does not cover every shape/background/scale. Geometry coverage is not every original pixel supervised. Two passes are a bounded test, not proof of convergence.',
        implementation_hashes=impl,data_hashes={str(x):sha(x) for x in paths},production_changed=False)
    write(OUT/'protocol.json',p)
    hashes=dict(p['data_hashes']);reused=0
    previous_metrics=ROOT/'artifacts/evaluations/visible_damage1024_20261111/metrics_summary.json'
    hashes[str(previous_metrics)]=sha(previous_metrics)
    for r in read(OUT/'evaluation_cases.json'):
        for key in ['input','target','mask','trusted_reference','effective_damage','alpha_support','current_reuse','current_record','current_protocol']:
            if key in r:hashes[r[key]]=sha(r[key])
        reused+=int('current_reuse' in r)
    assert reused==116
    ep=dict(config=p['config'],release=p['release'],budget=p['budget'],method_check=method,training_protocol_sha256=sha(OUT/'protocol.json'),old_adapter=str(current),old_adapter_training_resolution=1024,
        evaluation=dict(arms=['current','new'],materials=250,regression=116,real=8,strength=.95,planned_steps=30,actual_steps=28,guidance=7.5,seed=42,working_resolution=1024,
            masks='Known actual-change>=24 for synthetic; fresh fixed hard010 for8 real whole photos; no expansion',current_reuse='116 eligible hash-pinned prior outputs:115 reused,1 fixed girl fine-texture case freshly reproduced with exact pixel equality required; settings/checkpoint matched',endpoint='final only'),
        implementation_hashes=impl,data_hashes=hashes,production_changed=False)
    write(OUT/'evaluation_protocol.json',ep)
    write(OUT/'freeze_verification.json',dict(passed=True,all_materials_nonempty_latent_repair=True,primary_donor_loss_mass_equal=True,evaluation_frozen_before_training=True,current_reuse_settings_matched=True,training_protocol_sha256=sha(OUT/'protocol.json')))
    print(json.dumps(p['budget']),flush=True)

if __name__=='__main__':main()
