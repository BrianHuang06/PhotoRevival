"""Matched paired-dark runs differing only in reviewed local background loss."""
from __future__ import annotations
import argparse, gc, math, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.training import refine_segformer_paired_dark as reference
from scripts.diagnostics import prepare_segformer_boundary_guard as review
previous=reference.previous
read,write,sha,rgb,gray=reference.read,reference.write,reference.sha,reference.rgb,reference.gray
models,configure=reference.models,reference.configure
OUT,DATA=review.OUT,review.DATA
ARMS=reference.ARMS
SEED,EPOCHS,PRIMARY=reference.SEED,4,.02
GUARD_WEIGHT=.10
schedule,augment=reference.schedule,reference.augment


def chosen_real(job,arm): return reference.chosen_real(job,'structure')


def pair(row,job,arm,synthetics,ignores,reals,negatives,paired,guards):
    image,label,hard,rid=reference.pair(row,job,'structure',synthetics,ignores,reals,negatives,paired)
    guard=augment(guards[rid],job) if rid in guards else np.zeros((512,512),bool)
    assert not (guard&(label!=255)).any()
    return image,label,hard,guard,rid


def loss_value(logits,label,hard,guard,control,arm):
    import torch.nn.functional as F
    old,base,aux=reference.loss_value(logits,label,hard,control,'structure')
    local=F.softplus(logits.float()[guard]).mean() if guard.any() else logits.float().sum()*0
    return (old+GUARD_WEIGHT*local if arm=='structure' else old),base,aux,local


def prepare():
    import torch
    configure();assert not (OUT/'protocol.json').exists();old=reference.check()
    assert read(reference.OUT/'verification.json')['status']=='passed'
    dataset=read(OUT/'dataset.json');visual=read(OUT/'review/visual_check.json')
    assert dataset['script_sha256']==sha(review.__file__) and visual['dataset_sha256']==sha(OUT/'dataset.json')
    assert visual['final_native_details_reviewed'] and visual['R13_no_new_negatives_due_to_ambiguity']
    for row in dataset['items']:
        assert sha(row['image'])==row['image_sha256'] and sha(row['label'])==row['label_sha256']
        assert sha(row['guard'])==row['guard_sha256'] and np.array_equal(gray(row['guard'])>0,review.make_guard(row))
    z=torch.zeros((1,1,2,2),requires_grad=True); y=torch.tensor([[[[1,0],[255,255]]]])
    hard=torch.zeros_like(y,dtype=torch.bool);guard=torch.tensor([[[[False,False],[True,False]]]])
    value,base,aux,local=loss_value(z,y,hard,guard,False,'structure')
    g=torch.autograd.grad(value,z)[0]
    assert g[0,0,0,0]<0 and g[0,0,0,1]>0 and g[0,0,1,0]>0 and g[0,0,1,1]==0
    write(OUT/'loss_check.json',{'status':'passed','positive_attraction_and_base_normal_rejection_preserved':True,
          'only_reviewed_guard_gets_extra_gradient':True,'unmarked_unknown_gradient_zero':True,'guard_weight':GUARD_WEIGHT})
    p={k:old[k] for k in ('initialization','model_implementation_sha256','line_models_sha256','train','real_train','normal_train','paired_train','evaluation','synthetic_confirmation','real7','retention_plan')}
    p.update(schema='segformer_boundary_guard_v1',date='2026-10-25',seed=SEED,epochs=EPOCHS,arms=list(ARMS),
       script_sha256=sha(__file__),review_script_sha256=sha(review.__file__),reference_training_sha256=sha(reference.__file__),
       reference_protocol_sha256=sha(reference.OUT/'protocol.json'),dataset_sha256=sha(OUT/'dataset.json'),visual_check_sha256=sha(OUT/'review/visual_check.json'),
       guard_train=dataset['items'],training={**old['training'],'guard_weight':GUARD_WEIGHT,'guard_pixels':dataset['guard_pixels'],
       'contrast':'A retained high-recall frozen. B exact paired-dark recipe rerun. C identical inputs, base labels, hard normals, seed, order, LR and2284updates; adds0.1mean BCE on860image-reviewed background pixels in R04. No negative ring, no expansion of positive cores.',
       'replacement_counts':{a:old['training']['replacement_counts']['structure'] for a in ARMS[1:]},
       'positive_core_count_each':1080,'controls_each':571,'historical_parameter_parity':'recorded, not assumed exact; deterministic cuDNN flags do not establish whole-training bitwise reproducibility','preconfirmation_technical_repair':'preconfirmation_parity_attempt/technical_repair.json'},
       evaluation_plan={**old['evaluation_plan'],'complete_pipeline_points':'fixed0.02 and original calibration-only selected point; freeze both before confirmation; same702synthetic,6sparse real crops,7raw real originals'},
       limitations=old['limitations']+['Only one source contributes860new background pixels; R13 local negatives withheld due to ambiguous texture.',
          'Guard patches constrain selected flanks only, not full true boundaries; no full-image real precision estimate.',
          'These are repeatedly viewed historical confirmation sources, not a fresh blind test.'],product_default_changed=False)
    write(OUT/'protocol.json',p);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='utf-8')
    write(OUT/'status.json',{'status':'prepared','confirmation_opened':False})
    print('Frozen boundary-guard experiment',dataset['guard_pixels'],'normal guards; weight',GUARD_WEIGHT,flush=True)


def check():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip() and sha(__file__)==p['script_sha256']
    assert sha(review.__file__)==p['review_script_sha256'] and sha(reference.__file__)==p['reference_training_sha256']
    assert sha(reference.OUT/'protocol.json')==p['reference_protocol_sha256'] and sha(OUT/'dataset.json')==p['dataset_sha256']
    assert sha(OUT/'review/visual_check.json')==p['visual_check_sha256']
    reference.check();return p


def load(arm):
    p=check();return previous.base.previous.load_model(p['initialization']['path'] if arm=='frozen' else OUT/arm/'endpoint.pt')


def train():
    import torch
    configure();p=check()
    synthetics={r['source_id']:rgb(r['clean_path']) for r in p['train']};ignores={r['source_id']:gray(r['ignore_path'])>0 for r in p['train']}
    reals={r['id']:(rgb(r['image']),gray(r['label'])) for r in p['real_train']}
    negatives={r['id']:(rgb(r['image']),gray(r['label']),gray(r['hard_mask'])>0) for r in p['normal_train']}
    paired={r['id']:(rgb(r['image']),gray(r['label'])) for r in p['paired_train']};guards={r['id']:gray(r['guard'])>0 for r in p['guard_train']}
    for arm in ARMS[1:]:
        folder=OUT/arm;folder.mkdir(exist_ok=True)
        if (folder/'runtime.json').exists():continue
        assert not (folder/'training_log.json').exists();torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        model=models.training_mode(load('frozen'))
        initial_encoder=next(v.detach().clone() for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad)
        opt=torch.optim.AdamW([{'params':[v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad],'lr':5e-6},
                              {'params':[v for n,v in model.named_parameters() if not n.startswith('encoder.') and v.requires_grad],'lr':5e-5}],weight_decay=1e-4)
        scaler=torch.amp.GradScaler('cuda',init_scale=256.);frozen_bn=previous.base.parent.base.frozen_digest(model)
        logs=[];started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for e in range(1,5):
            factor=.1+.9*(1+math.cos(math.pi*(e-1)/3))/2
            for g,lr in zip(opt.param_groups,(5e-6,5e-5)):g['lr']=lr*factor
            for index,(row,job) in enumerate(schedule(e,p['train']),1):
                image,label,hard,guard,rid=pair(row,job,arm,synthetics,ignores,reals,negatives,paired,guards)
                x=models.tensor(image,'cuda');y=torch.from_numpy(label.astype(np.int64))[None,None].cuda()
                h=torch.from_numpy(hard)[None,None].cuda();b=torch.from_numpy(guard)[None,None].cuda()
                models.training_mode(model);opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):logits=model(x)
                loss,base,aux,local=loss_value(logits,y,h,b,job['control'],arm);assert torch.isfinite(loss)
                scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                scale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=scale
                logs.append({**job,'index':index,'real_id':rid,'loss':float(loss.detach()),'base_loss':float(base.detach()),'aux_loss':float(aux.detach()),'guard_loss':float(local.detach()),'grad_norm':float(norm),
                 'image_digest':previous.base.digest(image),'label_digest':previous.base.digest(label),'hard_digest':previous.base.digest(hard),'guard_digest':previous.base.digest(guard),
                 'positive_pixels':int((label==1).sum()),'normal_pixels':int((label==0).sum()),'ignored_pixels':int((label==255).sum()),'hard_pixels':int(hard.sum()),'guard_pixels':int(guard.sum())})
                if index==1 or index%200==0:
                    write(OUT/'status.json',{'status':'training','arm':arm,'epoch':e,'index':index,'epochs':4,'per_epoch':571,'confirmation_opened':False})
                    print(arm,e,index,'loss',round(float(loss.detach()),6),flush=True)
            write(folder/'training_log.json',logs)
        assert len(logs)==2284 and previous.base.parent.base.frozen_digest(model)==frozen_bn
        final_first=next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad)
        assert not torch.equal(initial_encoder,final_first)
        parity=None
        if arm=='continued':
            old=torch.load(reference.OUT/'structure/endpoint.pt',map_location='cpu',weights_only=False)['state_dict']
            parity=max(float((v.detach().cpu()-old[k]).abs().max()) for k,v in model.state_dict().items())
            assert math.isfinite(parity), 'Nonfinite historical-control drift'
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'arm':'segformer_b0','boundary_guard_arm':arm,'epoch':4,'protocol_sha256':sha(OUT/'protocol.json')},folder/'endpoint.pt')
        write(folder/'runtime.json',{'updates':2284,'seconds':time.perf_counter()-started,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
              'checkpoint_sha256':sha(folder/'endpoint.pt'),'skipped_updates':0,'BN_unchanged':True,'encoder_updated':True,'paired_control_state_max_abs_difference':parity})
        del model,opt,scaler,x,y,h,b,logits,loss,base,aux,local,initial_encoder,final_first;gc.collect();torch.cuda.empty_cache()
    selections={}
    for arm in ARMS:
        model=load(arm).requires_grad_(False)
        records=previous.evaluate_real(model,p['evaluation']['calibration'],OUT/arm/'calibration/scores',previous.base.parent.THRESHOLDS)
        choice=previous.select(records);write(OUT/arm/'calibration/records.json',records);write(OUT/arm/'selection.json',choice)
        path=p['initialization']['path'] if arm=='frozen' else str(OUT/arm/'endpoint.pt')
        selections[arm]={'checkpoint':path,'checkpoint_sha256':sha(path),'threshold':PRIMARY,'calibrated_supplement_threshold':choice['threshold'],
                         'calibration_eligible':choice['eligible'],'selection_sha256':sha(OUT/arm/'selection.json')}
        print('Frozen',arm,'primary',PRIMARY,'calibration',choice['threshold'],flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    write(OUT/'frozen_selections.json',selections);write(OUT/'status.json',{'status':'selected','confirmation_opened':False})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('prepare','train'));a=ap.parse_args();{'prepare':prepare,'train':train}[a.stage]()
