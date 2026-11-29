"""Retained high-recall checkpoint: weaker negatives versus paired dark positives."""
from __future__ import annotations
import argparse,gc,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.training import refine_segformer_structures as reference
from scripts.diagnostics import prepare_paired_dark_scratches as review

previous=reference.previous
read,write,sha,rgb,gray=reference.read,reference.write,reference.sha,reference.rgb,reference.gray
models,configure=reference.models,reference.configure
OUT,DATA=review.OUT,review.DATA
ARMS=reference.ARMS
SEED,EPOCHS,PRIMARY=reference.SEED,4,.02
AUX_WEIGHT=.05
schedule,augment=reference.schedule,reference.augment


def chosen_real(job,arm):
    rid=reference.chosen_real(job,'structure')
    if arm=='structure' and rid is None and not job['control'] and previous.seed_for(f'paired-dark:{job["epoch"]}:{job["source_id"]}')%16==0:
        rid='R13'
    return rid


def pair(row,job,arm,synthetics,ignores,reals,negatives,paired):
    image,label,hard,rid=reference.pair(row,job,'structure',synthetics,ignores,reals,negatives)
    final_id=chosen_real(job,arm)
    if arm=='structure' and final_id=='R13':
        image,label=augment(paired['R13'][0],job),augment(paired['R13'][1],job);hard=np.zeros((512,512),bool);rid='R13'
    elif arm=='structure' and rid=='R04':
        label=augment(paired['R04'][1],job)
    assert rid==final_id and not (hard&(label==1)).any()
    return image,label,hard,rid


def loss_value(logits,label,hard,control,arm):
    import torch.nn.functional as F
    base=previous.base.parent.loss_value(logits,(label==1).float(),(label!=255).float(),control)
    aux=F.softplus(logits.float()[hard]).mean() if hard.any() else logits.float().sum()*0
    return base+AUX_WEIGHT*aux,base,aux


def prepare():
    import torch
    configure();assert not (OUT/'protocol.json').exists();old=reference.check()
    assert read(reference.OUT/'verification.json')['status']=='passed'
    dataset=read(OUT/'dataset.json');visual=read(OUT/'review/visual_check.json')
    assert dataset['script_sha256']==sha(review.__file__) and visual['dataset_sha256']==sha(OUT/'dataset.json')
    assert visual['all_two_final_native_label_overlays_reviewed'] and visual['all_two_final_3x_nearest_details_reviewed']
    for row in dataset['items']:
        assert sha(row['image'])==row['image_sha256'] and sha(row['label'])==row['label_sha256']
        assert sha(row['added_positive'])==row['added_positive_sha256']
        assert np.array_equal(gray(row['added_positive'])>0,review.make_positive(rgb(row['image']),row['definition']))
    sources=old['real_train']+[r for r in old['normal_train'] if r['id'] in ('R11','R21')]+[r for r in dataset['items'] if r['id']=='R13']
    for key in ('source_id','content_group','source_sha256'):
        a={r[key] for r in sources};b={r[key] for rows in old['evaluation'].values() for r in rows};assert not a&b
    assert not {r['source_id'] for r in sources}&{r['source_id'] for r in old['train']+old['synthetic_confirmation']+old['real7']}
    jobs=[j for e in range(1,5) for _,j in schedule(e,old['train'])]
    ids=('R04','R09','R16','R19','R11','R21','R13')
    counts={a:{sid:sum(chosen_real(j,a)==sid for j in jobs) for sid in ids} for a in ARMS[1:]}
    # Direct gradient check: original unknowns stay unknown; only extra reviewed normals get the auxiliary gradient.
    logits=torch.zeros((1,1,2,2),requires_grad=True);label=torch.tensor([[[[1,0],[255,255]]]]);hard=torch.tensor([[[[False,False],[True,False]]]])
    value,base,aux=loss_value(logits,label,hard,False,'structure')
    bg=torch.autograd.grad(base,logits,retain_graph=True)[0];ag=torch.autograd.grad(aux,logits)[0]
    assert bg[0,0,0,0]<0 and bg[0,0,0,1]>0 and torch.count_nonzero(bg[0,0,1])==0 and torch.count_nonzero(ag)==1 and ag[0,0,1,0]>0
    write(OUT/'loss_check.json',{'status':'passed','base_unknown_direct_gradient_zero':True,'aux_only_fixed_reviewed_normal':True,'aux_weight':AUX_WEIGHT})
    p={'schema':'segformer_paired_dark_v1','date':'2026-10-24','seed':SEED,'epochs':EPOCHS,'arms':list(ARMS),'initialization':old['initialization'],
       'reference_experiment':str(reference.OUT),'reference_protocol_sha256':sha(reference.OUT/'protocol.json'),'reference_training_sha256':sha(reference.__file__),
       'script_sha256':sha(__file__),'review_script_sha256':sha(review.__file__),'dataset_sha256':sha(OUT/'dataset.json'),'visual_check_sha256':sha(OUT/'review/visual_check.json'),
       'model_implementation_sha256':old['model_implementation_sha256'],'line_models_sha256':old['line_models_sha256'],
       'train':old['train'],'real_train':old['real_train'],'normal_train':old['normal_train'],'paired_train':dataset['items'],'evaluation':old['evaluation'],'synthetic_confirmation':old['synthetic_confirmation'],'real7':old['real7'],
       'training':{'updates_each':2284,'controls_each':571,'source_epochs':[25,26,27,28],'replacement_counts':counts,'encoder_lr':5e-6,'head_lr':5e-5,'auxiliary_weight':AUX_WEIGHT,
                   'optimizer':'same AdamW, frozenBN and4epoch cosine as previous normal-only comparison','loss':'common original pos3BCE+0.5Dice (controls BCEonly) plus0.05 fixed hard-normal BCE; no balanced BCE; unknown ignored',
                   'contrast':'B same normal-structure data/seed/order as preceding C but auxiliary weight0.05 instead0.25; C adds805reviewed dark-core pixels, expands R04 labels and replaces deterministic1/16 eligible synthetic positive slots with R13; total updates and normal roles preserved',
                   'positive_core_count_control':275,'positive_core_count_paired':275+sum(r['new_positive_pixels'] for r in dataset['items']),
                   'input':'native512RGB, same rotation/flip, noresize','checkpoint':'fixed epoch4, no checkpoint selection','precision':'AMPforward/FP32loss GradScaler256 clip1; strictFP32eval TF32off'},
       'evaluation_plan':old['evaluation_plan'],'retention_plan':old['retention_plan'],
       'limitations':['7real training sources and1080positivecorepixels; assistant/image-contrast-assisted sparse judgments, not independent human gold',
                      'Two positive calibration and3positive confirmation sources; all historically viewed, no new blind test',
                      'CvsB tests this positive-data/label/exposure addition, not a pure loss ablation; Bvsprior C changes only normal auxiliary weight with matched schedule and initialization',
                      'Selected dark cores do not define complete damage boundaries; unknown remains ignored','Single seed fixed4epochs; no convergence claim','Real7 qualitative only, synthetic non-injected reference may contain native damage'],
       'product_default_changed':False}
    write(OUT/'protocol.json',p);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='utf-8');write(OUT/'status.json',{'status':'prepared','confirmation_opened':False})
    print('Frozen paired-dark protocol',counts,'core labels',p['training']['positive_core_count_paired'],flush=True)


def check():
    p=read(OUT/'protocol.json');assert sha(__file__)==p['script_sha256'] and sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    assert sha(review.__file__)==p['review_script_sha256'] and sha(reference.__file__)==p['reference_training_sha256']
    assert sha(OUT/'dataset.json')==p['dataset_sha256'] and sha(OUT/'review/visual_check.json')==p['visual_check_sha256']
    assert sha(p['initialization']['path'])==p['initialization']['sha256'];reference.check();return p


def load(arm):
    p=check();return previous.base.previous.load_model(p['initialization']['path'] if arm=='frozen' else OUT/arm/'endpoint.pt')


def train():
    import torch
    configure();p=check();synthetics={r['source_id']:rgb(r['clean_path']) for r in p['train']};ignores={r['source_id']:gray(r['ignore_path'])>0 for r in p['train']}
    reals={r['id']:(rgb(r['image']),gray(r['label'])) for r in p['real_train']};negatives={r['id']:(rgb(r['image']),gray(r['label']),gray(r['hard_mask'])>0) for r in p['normal_train']}
    paired={r['id']:(rgb(r['image']),gray(r['label'])) for r in p['paired_train']}
    for arm in ARMS[1:]:
        folder=OUT/arm;folder.mkdir(exist_ok=True)
        if (folder/'runtime.json').exists():continue
        assert not (folder/'training_log.json').exists();torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        model=models.training_mode(load('frozen'));initial_encoder=next(v.detach().clone() for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad)
        opt=torch.optim.AdamW([{'params':[v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad],'lr':5e-6},
                             {'params':[v for n,v in model.named_parameters() if not n.startswith('encoder.') and v.requires_grad],'lr':5e-5}],weight_decay=1e-4)
        scaler=torch.amp.GradScaler('cuda',init_scale=256.);frozen_bn=previous.base.parent.base.frozen_digest(model);logs=[];started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for e in range(1,5):
            factor=.1+.9*(1+math.cos(math.pi*(e-1)/3))/2
            for g,lr in zip(opt.param_groups,(5e-6,5e-5)):g['lr']=lr*factor
            for index,(row,job) in enumerate(schedule(e,p['train']),1):
                image,label,hard,rid=pair(row,job,arm,synthetics,ignores,reals,negatives,paired)
                x=models.tensor(image,'cuda');y=torch.from_numpy(label.astype(np.int64))[None,None].cuda();h=torch.from_numpy(hard)[None,None].cuda()
                models.training_mode(model);opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):logits=model(x)
                loss,base,aux=loss_value(logits,y,h,job['control'],arm);assert torch.isfinite(loss)
                scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                scale=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=scale
                logs.append({**job,'index':index,'real_id':rid,'loss':float(loss.detach()),'base_loss':float(base.detach()),'aux_loss':float(aux.detach()),'grad_norm':float(norm),
                             'image_digest':previous.base.digest(image),'label_digest':previous.base.digest(label),'hard_digest':previous.base.digest(hard),
                             'positive_pixels':int((label==1).sum()),'normal_pixels':int((label==0).sum()),'ignored_pixels':int((label==255).sum()),'hard_pixels':int(hard.sum())})
                if index==1 or index%200==0:write(OUT/'status.json',{'status':'training','arm':arm,'epoch':e,'index':index,'epochs':4,'per_epoch':571,'confirmation_opened':False});print(arm,e,index,'loss',round(float(loss.detach()),6),flush=True)
            write(folder/'training_log.json',logs)
        assert len(logs)==2284 and previous.base.parent.base.frozen_digest(model)==frozen_bn
        final_first=next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad);assert not torch.equal(initial_encoder,final_first)
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'arm':'segformer_b0','paired_dark_arm':arm,'epoch':4,'protocol_sha256':sha(OUT/'protocol.json')},folder/'endpoint.pt')
        write(folder/'runtime.json',{'updates':2284,'seconds':time.perf_counter()-started,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'checkpoint_sha256':sha(folder/'endpoint.pt'),'skipped_updates':0,'BN_unchanged':True,'encoder_updated':True})
        del model,opt,scaler,x,y,h,logits,loss,base,aux,initial_encoder,final_first;gc.collect();torch.cuda.empty_cache()
    selections={}
    for arm in ARMS:
        model=load(arm).requires_grad_(False);records=previous.evaluate_real(model,p['evaluation']['calibration'],OUT/arm/'calibration/scores',previous.base.parent.THRESHOLDS);choice=previous.select(records)
        write(OUT/arm/'calibration/records.json',records);write(OUT/arm/'selection.json',choice)
        path=p['initialization']['path'] if arm=='frozen' else str(OUT/arm/'endpoint.pt')
        selections[arm]={'checkpoint':path,'checkpoint_sha256':sha(path),'threshold':PRIMARY,'calibrated_supplement_threshold':choice['threshold'],'calibration_eligible':choice['eligible'],'selection_sha256':sha(OUT/arm/'selection.json')}
        print('Frozen',arm,'primary',PRIMARY,'supplement',choice['threshold'],flush=True);del model;gc.collect();torch.cuda.empty_cache()
    write(OUT/'frozen_selections.json',selections);write(OUT/'status.json',{'status':'selected','confirmation_opened':False})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('prepare','train'));args=ap.parse_args();{'prepare':prepare,'train':train}[args.stage]()
