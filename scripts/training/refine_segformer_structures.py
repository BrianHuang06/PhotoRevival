"""Continue the retained real-supervision model with reviewed structure negatives."""
from __future__ import annotations
import argparse
import gc
import hashlib
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from PIL import Image
from scripts.training import compare_real_segformer_original_loss as previous
from scripts.diagnostics import prepare_segformer_structure_negatives as review

read, write, sha, rgb, gray = previous.read, previous.write, previous.sha, previous.rgb, previous.gray
models, configure = previous.models, previous.configure
OUT, DATA = review.OUT, review.DATA
ARMS = ('frozen', 'continued', 'structure')
SEED, EPOCHS, PRIMARY = 2026102406, 4, .02
AUX_WEIGHT = .25


def schedule(epoch, sources):
    for row, job in previous.schedule(epoch + 4, sources):
        yield row, job | {'trial_epoch': epoch}


def chosen_real(job, arm):
    rid = previous.real_id(job)
    if arm == 'structure' and rid == 'R19':
        rid = ('R19', 'R11', 'R21')[previous.seed_for(f'structure-control:{job["epoch"]}:{job["source_id"]}') % 3]
    return rid


def augment(array, job):
    value = np.rot90(array, job['rotate'])
    return (np.fliplr(value) if job['flip'] else value).copy()


def pair(row, job, arm, synthetics, ignores, reals, negatives):
    rid = chosen_real(job, arm)
    hard = np.zeros((512, 512), bool)
    if rid:
        if rid in reals:
            image, label = reals[rid]
        else:
            image, label, _ = negatives[rid]
        image, label = augment(image, job), augment(label, job)
        if arm == 'structure' and rid in negatives:
            hard = augment(negatives[rid][2], job)
        assert not (hard & (label == 1)).any()
        return image, label, hard, rid
    image, truth, ignore = previous.base.pair(synthetics[row['source_id']], job, ignores[row['source_id']])
    label = truth.astype(np.uint8); label[ignore] = 255
    return image, label, hard, None


def loss_value(logits, label, hard, control, arm):
    import torch.nn.functional as F
    base = previous.base.parent.loss_value(logits, (label == 1).float(), (label != 255).float(), control)
    aux = F.softplus(logits.float()[hard]).mean() if arm == 'structure' and hard.any() else logits.float().sum() * 0
    return base + AUX_WEIGHT * aux, base, aux


def prepare():
    import torch
    configure()
    assert not (OUT / 'protocol.json').exists()
    prior = previous.check()
    assert read(previous.OUT / 'verification.json')['status'] == 'passed'
    retention = read(ROOT / 'docs/scratch_detector_iteration.json')['current_iteration_candidate']
    mined = read(OUT / 'mined_training_normals.json')
    assert sha(OUT / 'dataset.json') == mined['dataset_sha256']
    assert sha(ROOT / retention['checkpoint']) == mined['checkpoint_sha256'] == retention['checkpoint_sha256']
    for row in mined['items']:
        assert sha(row['image']) == row['image_sha256'] and sha(row['label']) == row['label_sha256']
        assert sha(row['hard_mask']) == row['hard_mask_sha256']
        assert np.array_equal(gray(row['hard_mask']) > 0, (gray(row['label']) == 0) & (np.load(row['score'])['score'] >= PRIMARY))
    # Isolate auxiliary supervision: only its selected normal gets a direct gradient.
    logits = torch.zeros((1, 1, 2, 2), requires_grad=True)
    label = torch.tensor([[[[1, 0], [255, 255]]]])
    hard = torch.tensor([[[[False, False], [True, False]]]])
    value, base, aux = loss_value(logits, label, hard, False, 'structure')
    gradient = torch.autograd.grad(aux, logits, retain_graph=True)[0]
    assert gradient[0,0,1,0] > 0 and torch.count_nonzero(gradient) == 1
    base_grad = torch.autograd.grad(base, logits)[0]
    assert base_grad[0,0,0,0] < 0 and base_grad[0,0,0,1] > 0 and torch.count_nonzero(base_grad[0,0,1]) == 0
    write(OUT / 'loss_check.json', {'status': 'passed', 'base_ignores_unknown': True, 'aux_only_reviewed_fixed_normal': True})
    jobs = [job for epoch in range(1, EPOCHS+1) for _, job in schedule(epoch, prior['train'])]
    counts = {arm: {sid: sum(chosen_real(job, arm) == sid for job in jobs) for sid in ('R04','R09','R16','R19','R11','R21')} for arm in ARMS[1:]}
    # All real-source roles remain isolated from the old 6/6 evaluation and real7.
    real_train = prior['real_train'] + [r for r in mined['items'] if r['id'] in ('R11','R21')]
    for key in ('source_id', 'content_group', 'source_sha256'):
        a = {r[key] for r in real_train}
        b = {r[key] for rows in prior['evaluation'].values() for r in rows}
        assert not a & b
    assert not {r['source_id'] for r in real_train} & {r['source_id'] for r in prior['real7'] + prior['synthetic_confirmation'] + prior['train']}
    protocol = {'schema': 'segformer_structure_negatives_v1', 'date': '2026-10-24', 'seed': SEED, 'epochs': EPOCHS, 'arms': list(ARMS),
        'initialization': {'path': str(ROOT / retention['checkpoint']), 'sha256': retention['checkpoint_sha256'], 'source_protocol': str(previous.OUT/'protocol.json'), 'source_protocol_sha256': sha(previous.OUT/'protocol.json')},
        'prior_experiment': str(previous.OUT), 'prior_verification_sha256': sha(previous.OUT/'verification.json'), 'previous_training_sha256': sha(previous.__file__),
        'script_sha256': sha(__file__), 'review_script_sha256': sha(review.__file__), 'dataset_sha256': sha(OUT/'dataset.json'), 'mining_sha256': sha(OUT/'mined_training_normals.json'),
        'model_implementation_sha256': sha(models.__file__), 'line_models_sha256': sha(models.lines.__file__),
        'train': prior['train'], 'real_train': prior['real_train'], 'normal_train': mined['items'], 'evaluation': prior['evaluation'], 'synthetic_confirmation': prior['synthetic_confirmation'], 'real7': prior['real7'],
        'training': {'updates_each': len(jobs), 'source_epochs': [25,26,27,28], 'replacement_counts': counts, 'controls_each': sum(j['control'] for j in jobs),
                     'optimizer': 'AdamW encoder5e-6 head5e-5 wd1e-4; 4epoch cosine1->0.1, frozenBN', 'encoder_lr': 5e-6, 'head_lr': 5e-5,
                     'loss': 'same original pos3BCE+0.5Dice on unchanged original sparse labels; control BCE only. Structure arm adds0.25 meanBCE only on frozen reviewed hard-normal pixels, and replaces real-control R19 with R19/R11/R21 pool',
                     'auxiliary_weight': AUX_WEIGHT, 'primary_positive_core_labels_changed': False, 'synthetic_jobs_same': True, 'image': 'native512RGB, same rotation/flip; no resizing',
                     'checkpoint': 'fixed4epoch endpoint, no selection', 'precision': 'AMPforward/FP32loss, GradScaler256 clip1; strictFP32evaluation, TF32off'},
        'evaluation_plan': {'primary_threshold': PRIMARY, 'same_fixed_supplement': .5, 'calibrated_supplement': prior['selection'], 'all_repairs': 'primary0.02 predicted mask only, Telea radius3; no labels enter detector or repair',
                            'freeze_before_confirmation': True, 'confirmation_sources_previously_seen': True, 'real_confirmation_positive_sources': 3, 'new_independent_test': False},
        'retention_plan': {'retain_observed_partial_improvements': True, 'reference': 'frozen retained checkpoint and matched continued control', 'fpr_reduction_priority': True,
                           'core_recall_loss_budget_for_main_start': .03, 'synthetic_fragment_recall_loss_budget': .02, 'historical_normal_fpr_goal': .005,
                           'interpretation': 'Keep partial improvements and record tradeoffs; not a claim that all original deployment criteria pass'},
        'limitations': ['6real training sources, only275positivecorepixels; assistantjudgments not gold', 'Same historical2positivecalibration/3positiveconfirmation sources, not a blindtest',
                       'Hard-negative labels and content/exposure both change; estimates this specific intervention', 'Sparse metrics do not describe full scratch boundaries, true full-image precision or complete repair',
                       'Single seed and4epochs, no convergence claim; synthetic non-injected reference may contain real damage'], 'product_default_changed': False}
    write(OUT/'protocol.json', protocol); (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'), encoding='utf-8')
    write(OUT/'status.json', {'status': 'prepared', 'confirmation_opened': False})
    print('Frozen structure-refinement protocol', counts, flush=True)


def check():
    p = read(OUT/'protocol.json')
    assert sha(__file__) == p['script_sha256'] and sha(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    assert sha(review.__file__) == p['review_script_sha256'] and sha(previous.__file__) == p['previous_training_sha256']
    assert sha(OUT/'dataset.json') == p['dataset_sha256'] and sha(OUT/'mined_training_normals.json') == p['mining_sha256']
    assert sha(p['initialization']['path']) == p['initialization']['sha256']
    previous.check()
    return p


def load(arm):
    p = check()
    return previous.base.previous.load_model(p['initialization']['path'] if arm == 'frozen' else OUT/arm/'endpoint.pt')


def train():
    import torch
    configure(); p = check()
    synthetics = {r['source_id']: rgb(r['clean_path']) for r in p['train']}
    ignores = {r['source_id']: gray(r['ignore_path']) > 0 for r in p['train']}
    reals = {r['id']: (rgb(r['image']), gray(r['label'])) for r in p['real_train']}
    negatives = {r['id']: (rgb(r['image']), gray(r['label']), gray(r['hard_mask']) > 0) for r in p['normal_train']}
    for arm in ARMS[1:]:
        folder = OUT/arm; folder.mkdir(exist_ok=True)
        if (folder/'runtime.json').exists(): continue
        assert not (folder/'training_log.json').exists()
        torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        model = models.training_mode(load('frozen'))
        initial_encoder = next(v.detach().clone() for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad)
        optimizer = torch.optim.AdamW([{'params': [v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad], 'lr': 5e-6},
                                      {'params': [v for n,v in model.named_parameters() if not n.startswith('encoder.') and v.requires_grad], 'lr': 5e-5}], weight_decay=1e-4)
        scaler = torch.amp.GradScaler('cuda', init_scale=256.); frozen_bn = previous.base.parent.base.frozen_digest(model)
        logs = []; started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,EPOCHS+1):
            factor = .1 + .9*(1+math.cos(math.pi*(epoch-1)/(EPOCHS-1)))/2
            for group, lr in zip(optimizer.param_groups,(5e-6,5e-5)): group['lr'] = lr*factor
            for index,(row,job) in enumerate(schedule(epoch,p['train']),1):
                image,label,hard,rid = pair(row,job,arm,synthetics,ignores,reals,negatives)
                x = models.tensor(image,'cuda'); y = torch.from_numpy(label.astype(np.int64))[None,None].cuda(); h = torch.from_numpy(hard)[None,None].cuda()
                models.training_mode(model); optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16): logits = model(x)
                loss,base,aux = loss_value(logits,y,h,job['control'],arm)
                assert torch.isfinite(loss)
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                before = scaler.get_scale(); scaler.step(optimizer); scaler.update(); assert scaler.get_scale() >= before
                logs.append({**job,'index':index,'real_id':rid,'loss':float(loss.detach()),'base_loss':float(base.detach()),'aux_loss':float(aux.detach()),
                             'grad_norm':float(norm),'image_digest':previous.base.digest(image),'label_digest':previous.base.digest(label),'hard_digest':previous.base.digest(hard),
                             'positive_pixels':int((label==1).sum()),'normal_pixels':int((label==0).sum()),'ignored_pixels':int((label==255).sum()),'hard_pixels':int(hard.sum())})
                if index==1 or index%200==0:
                    write(OUT/'status.json',{'status':'training','arm':arm,'epoch':epoch,'index':index,'epochs':EPOCHS,'per_epoch':571,'confirmation_opened':False})
                    print(arm,epoch,index,'loss',round(float(loss.detach()),6),flush=True)
            write(folder/'training_log.json',logs)
        assert len(logs)==p['training']['updates_each'] and previous.base.parent.base.frozen_digest(model)==frozen_bn
        encoder_updated = any(not torch.equal(v, initial_encoder) for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad and v.shape==initial_encoder.shape)
        assert encoder_updated
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'arm':'segformer_b0','refinement_arm':arm,'epoch':EPOCHS,'protocol_sha256':sha(OUT/'protocol.json')},folder/'endpoint.pt')
        write(folder/'runtime.json',{'updates':len(logs),'seconds':time.perf_counter()-started,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
                                    'checkpoint_sha256':sha(folder/'endpoint.pt'),'skipped_updates':0,'BN_unchanged':True,'encoder_updated':True})
        del model,optimizer,scaler,x,y,h,logits,loss,base,aux,initial_encoder; gc.collect(); torch.cuda.empty_cache()
    frozen = {}
    for arm in ARMS:
        model = load(arm).requires_grad_(False)
        records = previous.evaluate_real(model,p['evaluation']['calibration'],OUT/arm/'calibration/scores',previous.base.parent.THRESHOLDS)
        choice = previous.select(records)
        write(OUT/arm/'calibration/records.json',records); write(OUT/arm/'selection.json',choice)
        checkpoint = p['initialization']['path'] if arm=='frozen' else str(OUT/arm/'endpoint.pt')
        frozen[arm] = {'checkpoint':checkpoint,'checkpoint_sha256':sha(checkpoint),'threshold':PRIMARY,'calibrated_supplement_threshold':choice['threshold'],
                       'calibration_eligible':choice['eligible'],'selection_sha256':sha(OUT/arm/'selection.json')}
        print('Frozen',arm,'primary',PRIMARY,'supplement',choice['threshold'],flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    write(OUT/'frozen_selections.json',frozen); write(OUT/'status.json',{'status':'selected','confirmation_opened':False})


if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=('prepare','train')); args=ap.parse_args()
    {'prepare':prepare,'train':train}[args.stage]()
