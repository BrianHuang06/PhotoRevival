"""Matched native512 fine-tuning with paired-reference structure negatives.

Existing train pairs only. Select on the original12 development sources;
freeze the choice before revisiting the54 historical confirmation sources.
"""
from __future__ import annotations
import argparse
import copy
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
_caller_cuda_visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
from scripts.evaluation import develop_scratch_detector as prior
# The historical scoring helper hides CUDA at import; training owns its device.
if _caller_cuda_visibility is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _caller_cuda_visibility
read, write, sha, relative, local, require = prior.read, prior.write, prior.sha, prior.relative, prior.local, prior.require
OUT = ROOT/'artifacts/evaluations/native512_finetune_20261019'
TRAIN = ROOT/'data/work/combined_damage_v1/paired_train.csv'
SEED = 2026101907
STEPS = 900
ARMS = ('damage_only', 'paired_structure')
PREFIXES = ('up_path.2.', 'up_path.3.', 'last.')
THRESHOLDS = (.1, .2, .3, .4, .5, .6, .7, .8, .9, .95)
LEVELS = ('light', 'medium', 'heavy')


def native(path, rgb=False):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        require(im.size == (512, 512), 'Only native512 inputs are permitted')
        return np.array(im.convert('RGB' if rgb else 'L'))


def structure_mask(gray):
    import cv2
    import numpy as np
    return cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8)) > 0


def prepare():
    import numpy as np
    from PIL import Image
    from photo_revival.learned_scratch_detection import CHECKPOINT, MODEL_DIR
    require(not OUT.exists(), 'Preserve existing run')
    previous = prior.check(inputs=True)
    previous_selection = read(prior.OUT/'selection.json')
    require(previous_selection['selected'] == 'base512_t0.60', 'Unexpected frozen baseline')
    require(read(prior.OUT/'confirmation/verification.json')['summary_sha256'] == sha(prior.OUT/'summary.json'), 'Previous verification binding')
    with TRAIN.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['source_dataset'] == 'markedimages_texture_v3_512']
    require(len(rows) == 1713 and all(r['split'] == 'train' for r in rows), 'Unexpected training data')
    sources = sorted({r['source_id'] for r in rows})
    require(len(sources) == 571, 'Unexpected source count')
    evaluation = previous['dev'] + previous['confirmation']
    require(not set(sources) & {r['source_id'] for r in evaluation}, 'Source overlap')
    require(not {r['content_group'] for r in rows} & {r['content_group'] for r in evaluation}, 'Content-group overlap')
    eval_encoded = {r['clean_sha256'] for r in evaluation}
    eval_decoded = {r['clean_decoded_sha256'] for r in evaluation}
    OUT.mkdir(parents=True)
    hashes, seen, stats = {}, {}, []
    for i, r in enumerate(rows, 1):
        arrays = {}
        for role in ('clean', 'degraded', 'mask'):
            path = r[role+'_path']
            if path not in hashes:
                hashes[path] = sha(local(path))
            arrays[role] = native(local(path), rgb=role != 'mask')
        clean, damaged, mask = arrays['clean'], arrays['degraded'], arrays['mask']
        require(np.isin(mask, [0, 255]).all() and np.any(mask), 'Invalid saved support label')
        require(np.array_equal(clean[mask == 0], damaged[mask == 0]), 'Saved mask does not contain all changed pixels')
        if r['source_id'] not in seen:
            decoded = hashlib.sha256(clean.tobytes()).hexdigest()
            require(hashes[r['clean_path']] not in eval_encoded and decoded not in eval_decoded, 'Exact reference overlap')
            gray = native(local(r['clean_path']))
            structure = structure_mask(gray)
            path = OUT/'structure_masks'/(hashlib.sha256(r['source_id'].encode()).hexdigest()[:16]+'.png')
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(structure.astype(np.uint8)*255).save(path)
            seen[r['source_id']] = dict(path=relative(path), sha256=sha(path), coverage=float(structure.mean()), decoded_sha256=decoded)
        stats.append(dict(id=r['record_id'], source_id=r['source_id'], level=r['level'], coverage=float((mask > 0).mean())))
        if i % 300 == 0:
            print(json.dumps(dict(phase='train_data_audit', done=i, total=len(rows))), flush=True)
    rng = random.Random(SEED)
    order = []
    while len(order) < STEPS:
        block = sources.copy(); rng.shuffle(block); order.extend(block)
    lookup = {(r['source_id'], r['level']): r for r in rows}
    jobs = []
    for i, source in enumerate(order[:STEPS]):
        r = lookup[(source, LEVELS[i % 3])]
        jobs.append(dict(step=i+1, record_id=r['record_id'], rotate=rng.randrange(4), flip=bool(rng.randrange(2))))
    dependencies = [Path(__file__), ROOT/'scripts/evaluation/verify_native512_finetune.py',
        Path(prior.__file__), ROOT/'scripts/evaluation/confirm_telea_residual_a.py',
        ROOT/'src/photo_revival/learned_scratch_detection.py', ROOT/'src/photo_revival/scratch_detection.py',
        ROOT/'src/photo_revival/paths.py', CHECKPOINT, TRAIN,
        *sorted((MODEL_DIR/'detection_models').rglob('*.py')),
        *(prior.OUT/f for f in ('protocol.json', 'selection.json', 'summary.json', 'confirmation/verification.json'))]
    p = dict(name=OUT.name, at=prior.base.stamp(), seed=SEED, train=rows, schedule=jobs,
        structure_masks=seen, train_input_sha256=hashes, eval_input_sha256=previous['input_files_sha256'],
        dev=previous['dev'], confirmation=previous['confirmation'],
        dependencies={relative(p): sha(p) for p in dependencies}, runtime=prior.base.versions(),
        training=dict(arms=list(ARMS), steps=STEPS, native_size=512, resize=False, batch_size=1,
            positive_updates_per_arm=STEPS, paired_negative_updates=STEPS, lr=3e-5, weight_decay=.0001,
            trainable_prefixes=list(PREFIXES), frozen_batchnorm_parameters_and_statistics=True,
            positive_loss='BCEWithLogits(pos_weight=3) + 0.5 soft Dice on the saved binary support mask',
            paired_structure_loss='same damaged loss + 0.25*(0.75 weighted clean BCE + 0.25 mean top1% clean BCE among structure pixels)',
            structure_weights='1+3*dilate(Canny(reference,50,150),3x3); all reference pixels have zero target',
            negative_semantics='weak preserve-reference-content controls, not manually verified pristine negatives',
            augmentation='shared rotation by multiples of90 and horizontal flip only; no new degradation or inversion',
            checkpoint='final900 only, no checkpoint search', precision='float32', device='cuda',
            resource_guards=dict(start_free_ram_GiB=6, during_free_ram_GiB=4, max_reserved_vram_GiB=6.5)),
        thresholds=list(THRESHOLDS), baseline=dict(preset='base512', threshold=.6),
        selection=dict(primary_arm='paired_structure', data='36 damaged +12 reference controls only',
            gates='recall >=1.25*baseline, pixel precision >=baseline, normalMSE <=baseline, reference-controlMSE <=baseline, wholeMSE <baseline and input, damagedMSE <baseline, >=8/12 source wholeMSE wins',
            objective='maximum source-macro recall among eligible; ties lower wholeMSE then higher threshold',
            ablation='damage_only selected independently by same gate and objective; if ineligible, highest macroF1 diagnostic threshold',
            no_primary_eligible='stop before54; preserve baseline and failure evidence; no posthoc relaxation'),
        confirmation_gate='same metric inequalities and >=36/54 source wholeMSE wins; no retuning',
        audit=dict(train_pairs=1713, train_sources=571, actual_scheduled_sources=len(set(order[:STEPS])),
            dev_sources=12, confirmation_sources=54, exact_source_content_encoded_decoded_overlap=0,
            all_train_pairs_equal_outside_saved_mask=True),
        visual_sources=previous['visual_sources'],
        limitations=['The66 validation sources were historically observed;54 are a fixed current-stage confirmation, not a new blind test.',
            'Reference photos may retain old defects; negative labels preserve the current paired reference, not all real damage.',
            'Saved supports contain texture wear and speckles as well as scratches; no real-photo accuracy claim.',
            'Texture assets can be shared across splits. Base-pretraining source overlap is unknown.',
            'One training seed and900 positive updates per arm; no multi-seed stability claim.',
            'No sealed test images, external data, new degradation, or production-default changes.'])
    write(OUT/'training_data_audit.json', dict(status='passed', rows=stats, **p['audit']))
    write(OUT/'protocol.json', p)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n', encoding='ascii')
    write(OUT/'status.json', dict(status='prepared'))
    print(json.dumps(dict(status='prepared', protocol_sha256=sha(OUT/'protocol.json'), audit=p['audit'])), flush=True)


def check(inputs=False):
    p = read(OUT/'protocol.json')
    require(sha(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip(), 'Protocol changed')
    require(prior.base.versions() == p['runtime'], 'Runtime changed')
    hashes = dict(p['dependencies'])
    if inputs:
        hashes.update(p['train_input_sha256']); hashes.update(p['eval_input_sha256'])
        hashes.update({v['path']: v['sha256'] for v in p['structure_masks'].values()})
    for path, digest in hashes.items():
        require(sha(local(path)) == digest, 'Frozen file changed: '+path)
    return p


def setup(cuda=False):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    # Upstream reflection padding lacks a deterministic CUDA backward kernel.
    # Keep deterministic kernels where available and disclose this exception.
    torch.use_deterministic_algorithms(True, warn_only=cuda)
    if cuda:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def load(arm=None):
    import torch
    from photo_revival.learned_scratch_detection import _load_model
    base, provenance = _load_model()
    model = copy.deepcopy(base).float().eval().requires_grad_(False)
    if arm:
        path = OUT/arm/'final.pt'
        runtime = read(OUT/arm/'runtime.json')
        require(sha(path) == runtime['checkpoint_sha256'], 'Checkpoint changed')
        ck = torch.load(path, map_location='cpu', weights_only=True)
        require(ck['base_sha256'] == provenance['weights_sha256'], 'Wrong base')
        require(ck['protocol_sha256'] == sha(OUT/'protocol.json'), 'Wrong training protocol')
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in ck['trainable_state'].items():
                params[name].copy_(value)
    return model, provenance


def transform(array, job):
    import numpy as np
    value = np.rot90(array, job['rotate'])
    if job['flip']:
        value = np.fliplr(value)
    return value.copy()


def frozen_digest(model, trainable):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name not in trainable:
            h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train():
    import numpy as np
    import psutil
    import torch
    import torch.nn.functional as F
    p = check(inputs=True); setup(cuda=True)
    require(torch.cuda.is_available(), 'CUDA required for this bounded training run')
    rows = {r['record_id']: r for r in p['train']}
    for arm in ARMS:
        folder = OUT/arm
        if (folder/'runtime.json').exists():
            runtime = read(folder/'runtime.json')
            require(sha(folder/'final.pt') == runtime['checkpoint_sha256'], 'Completed checkpoint changed')
            continue
        require(not folder.exists(), 'Partial arm preserved; resume requires an explicit recovery implementation')
        require(psutil.virtual_memory().available >= 6*2**30 and torch.cuda.mem_get_info()[0] >= 4*2**30, 'Insufficient free memory')
        folder.mkdir(); setup(cuda=True)
        model, provenance = load()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(PREFIXES))
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.requires_grad_(False)
        names = {name for name, v in model.named_parameters() if v.requires_grad}
        initial = {name: v.detach().clone() for name, v in model.named_parameters() if name in names}
        before = frozen_digest(model, names)
        model.to('cuda').eval()
        parameters = [v for v in model.parameters() if v.requires_grad]
        opt = torch.optim.AdamW(parameters, lr=3e-5, weight_decay=.0001)
        logs=[]; started=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        peak_rss=0; min_ram=psutil.virtual_memory().available
        for job in p['schedule']:
            row = rows[job['record_id']]
            x = transform(native(local(row['degraded_path'])), job)
            y = transform(native(local(row['mask_path'])) > 0, job)
            xt = torch.from_numpy(x).float()[None, None].to('cuda')/127.5-1
            yt = torch.from_numpy(y).float()[None, None].to('cuda')
            opt.zero_grad(set_to_none=True)
            logits = model(xt)
            prob = logits.sigmoid()
            bce = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=logits.new_tensor(3.))
            dice = 1-(2*(prob*yt).sum()+1)/(prob.sum()+yt.sum()+1)
            positive = bce+.5*dice
            require(bool(torch.isfinite(positive)), 'Nonfinite positive loss')
            positive.backward()
            positive_value = float(positive.detach())
            del xt, yt, logits, prob, bce, dice, positive
            negative_value = weighted_value = hard_value = 0.; structure_fraction=0.
            if arm == 'paired_structure':
                clean = transform(native(local(row['clean_path'])), job)
                structure = transform(native(local(p['structure_masks'][row['source_id']]['path'])) > 0, job)
                ct = torch.from_numpy(clean).float()[None, None].to('cuda')/127.5-1
                st = torch.from_numpy(structure).to('cuda')[None, None]
                cl = model(ct)
                losses = F.softplus(cl)
                weights = 1+3*st.float()
                weighted = (losses*weights).sum()/weights.sum()
                candidates = losses[st] if bool(st.any()) else losses.flatten()
                hard = candidates.topk(max(1, round(candidates.numel()*.01))).values.mean()
                negative = .25*(.75*weighted+.25*hard)
                require(bool(torch.isfinite(negative)), 'Nonfinite negative loss')
                negative.backward()
                negative_value=float(negative.detach()); weighted_value=float(weighted.detach()); hard_value=float(hard.detach())
                structure_fraction=float(st.float().mean())
                del ct, st, cl, losses, weights, weighted, candidates, hard, negative
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            opt.step()
            require(all(bool(torch.isfinite(v).all()) for v in parameters), 'Nonfinite parameters')
            peak_rss=max(peak_rss, psutil.Process().memory_info().rss)
            min_ram=min(min_ram, psutil.virtual_memory().available)
            logs.append(dict(step=job['step'], id=job['record_id'], source_id=row['source_id'], level=row['level'],
                positive_loss=positive_value, negative_loss=negative_value, clean_weighted_bce=weighted_value,
                structure_hard_bce=hard_value, structure_fraction=structure_fraction, grad_norm=float(norm), seconds=time.perf_counter()-started))
            if job['step'] == 1 or job['step'] % 50 == 0:
                write(folder/'training_log.json', logs)
                write(OUT/'status.json', dict(status='training', arm=arm, step=job['step']))
                print(json.dumps(dict(arm=arm, step=job['step'], positive=positive_value, negative=negative_value,
                    seconds=round(time.perf_counter()-started, 1), reserved_GiB=round(torch.cuda.max_memory_reserved()/2**30, 2))), flush=True)
            require(min_ram >= 4*2**30 and torch.cuda.max_memory_reserved() <= 6.5*2**30, 'Resource guard reached')
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        allocated=torch.cuda.max_memory_allocated(); reserved=torch.cuda.max_memory_reserved()
        model.cpu(); after=frozen_digest(model, names)
        require(before == after, 'Frozen encoder/normalization changed')
        state={name: value.detach().clone() for name, value in model.named_parameters() if name in names}
        delta=sum(float((state[n]-initial[n]).square().sum()) for n in names)**.5
        require(delta > 0, 'No trained parameter change')
        torch.save(dict(trainable_state=state, base_sha256=provenance['weights_sha256'],
            protocol_sha256=sha(OUT/'protocol.json'), arm=arm, steps=STEPS, native_size=512), folder/'final.pt')
        write(folder/'training_log.json', logs)
        write(folder/'runtime.json', dict(status='trained', seconds=elapsed, steps=STEPS,
            positive_updates=STEPS, negative_updates=STEPS if arm=='paired_structure' else 0,
            frozen_state_before=before, frozen_state_after=after, parameter_delta_l2=delta,
            checkpoint_sha256=sha(folder/'final.pt'), training_log_sha256=sha(folder/'training_log.json'),
            trainable_names=sorted(names), trainable_parameters=sum(v.numel() for v in state.values()),
            peak_gpu_allocated_GiB=allocated/2**30, peak_gpu_reserved_GiB=reserved/2**30,
            peak_rss_GiB=peak_rss/2**30, min_available_ram_GiB=min_ram/2**30, downloads=0))
        del model, opt, parameters, state, initial
        gc.collect(); torch.cuda.empty_cache()
    write(OUT/'status.json', dict(status='trained'))


def predict(model, rgb):
    import numpy as np
    import torch
    from PIL import Image
    require(rgb.shape == (512, 512, 3), 'Expected native RGB512')
    gray=np.array(Image.fromarray(rgb).convert('L'))
    tensor=torch.from_numpy(gray).float()[None,None]/127.5-1
    with torch.inference_mode():
        result=model(tensor).sigmoid()[0,0].numpy().copy()
    require(np.isfinite(result).all(), 'Nonfinite prediction')
    return result


def input_rows(p, phase):
    rows=p['dev' if phase=='development' else 'confirmation']
    controls=list({r['source_id']: r for r in rows}.values())
    return [(r, False) for r in rows]+[(r, True) for r in controls]


def response(row, control, arm, phase, model=None):
    import numpy as np
    sid=row['source_id']+'_control' if control else row['id']
    if arm == 'baseline':
        path=prior.OUT/phase/'responses/base512'/(sid+'.npy')
        manifest=read(prior.OUT/('development/response_manifest.json' if phase=='development' else 'confirmation/assets.json'))
        require(sha(path) == manifest[relative(path)], 'Historical response changed')
    else:
        path=OUT/phase/'responses'/arm/(sid+'.npy')
        if not path.exists():
            rgb=native(local(row['clean_path'] if control else row['degraded_path']), rgb=True)
            score=predict(model, rgb)
            path.parent.mkdir(parents=True, exist_ok=True); np.save(path, score, allow_pickle=False)
    return np.load(path, allow_pickle=False), path


def gates(candidate, baseline, inp, required_wins):
    c, b, i = (v['damaged']['means'] for v in (candidate, baseline, inp))
    source={r['source_id']: r for r in candidate['damaged']['source_metrics']}
    wins=sum(source[r['source_id']]['full_mse'] < r['full_mse'] for r in baseline['damaged']['source_metrics'])
    clauses=dict(recall_gain_at_least25pct=c['recall'] >= 1.25*b['recall'],
        pixel_precision_no_worse=candidate['damaged']['pixel_precision'] >= baseline['damaged']['pixel_precision'],
        normal_mse_no_worse=c['normal_mse'] <= b['normal_mse'],
        clean_control_mse_no_worse=candidate['controls']['means']['full_mse'] <= baseline['controls']['means']['full_mse'],
        full_mse_below_baseline=c['full_mse'] < b['full_mse'], full_mse_below_input=c['full_mse'] < i['full_mse'],
        masked_mse_below_baseline=c['masked_mse'] < b['masked_mse'], source_wins=wins >= required_wins)
    return dict(eligible=all(clauses.values()), clauses=clauses, source_wins_vs_baseline=wins)


def groups(records):
    return {method: dict(damaged=prior.aggregate([r for r in records if r['method']==method and not r['control']]),
        controls=prior.aggregate([r for r in records if r['method']==method and r['control']])) for method in sorted({r['method'] for r in records})}


def score_row(row, control, method, score=None, threshold=None, response_path=None):
    import numpy as np
    clean=native(local(row['clean_path']), rgb=True)
    damaged=clean if control else native(local(row['degraded_path']), rgb=True)
    truth=np.zeros((512,512), bool) if control else native(local(row['mask_path'])) > 0
    predicted=np.zeros_like(truth) if score is None else score >= threshold
    repaired=prior.telea(damaged, predicted)
    return dict(id=row['source_id']+'_control' if control else row['id'], source_id=row['source_id'],
        level='control' if control else row['level'], control=control, method=method,
        threshold=threshold, response_path=relative(response_path) if response_path else None,
        **prior.metrics(clean, damaged, repaired, truth, predicted)), predicted, repaired


def develop():
    p=check(inputs=True); setup()
    require(not (OUT/'selection.json').exists(), 'Selection already frozen')
    records=[]; assets={}
    rows=input_rows(p, 'development')
    for row, control in rows:
        records.append(score_row(row, control, 'input')[0])
        prob,path=response(row,control,'baseline','development')
        assets[relative(path)]=sha(path)
        records.append(score_row(row,control,'baseline',prob,.6,path)[0])
    for arm in ARMS:
        model,_=load(arm)
        for index,(row,control) in enumerate(rows,1):
            prob,path=response(row,control,arm,'development',model)
            assets[relative(path)]=sha(path)
            for t in THRESHOLDS:
                records.append(score_row(row,control,f'{arm}_t{t:.2f}',prob,t,path)[0])
            if index % 6 == 0:
                print(json.dumps(dict(phase='development',arm=arm,done=index,total=len(rows))),flush=True)
        del model
    write(OUT/'development/records.json',records); write(OUT/'development/assets.json',assets)
    aggregated=groups(records)
    candidates={}
    selections={}
    for arm in ARMS:
        for t in THRESHOLDS:
            name=f'{arm}_t{t:.2f}'
            item=dict(arm=arm,threshold=t,**aggregated[name])
            item.update(gates(item,aggregated['baseline'],aggregated['input'],8)); candidates[name]=item
        eligible=[k for k,v in candidates.items() if v['arm']==arm and v['eligible']]
        if eligible:
            chosen=min(eligible,key=lambda k:(-candidates[k]['damaged']['means']['recall'],candidates[k]['damaged']['means']['full_mse'],-candidates[k]['threshold']))
            selections[arm]=dict(candidate=chosen,eligible=True,threshold=candidates[chosen]['threshold'])
        else:
            pool=[k for k,v in candidates.items() if v['arm']==arm]
            chosen=min(pool,key=lambda k:(-candidates[k]['damaged']['means']['f1'],candidates[k]['damaged']['means']['full_mse'],-candidates[k]['threshold']))
            selections[arm]=dict(candidate=chosen,eligible=False,threshold=candidates[chosen]['threshold'],diagnostic_only=True)
    selected=selections['paired_structure']
    s=dict(status='selected' if selected['eligible'] else 'no_eligible_candidate',at=prior.base.stamp(),
        selected=selected['candidate'] if selected['eligible'] else None,arms=selections,candidates=candidates,
        baseline=aggregated['baseline'],input=aggregated['input'],protocol_sha256=sha(OUT/'protocol.json'),
        records_sha256=sha(OUT/'development/records.json'),assets_sha256=sha(OUT/'development/assets.json'),
        checkpoint_sha256={arm:sha(OUT/arm/'final.pt') for arm in ARMS},confirmation_predictions_started=False)
    write(OUT/'selection.json',s); (OUT/'selection.sha256').write_text(sha(OUT/'selection.json')+'\n',encoding='ascii')
    write(OUT/'status.json',dict(status=s['status']))
    print(json.dumps(dict(status=s['status'],arms=selections,baseline=s['baseline']['damaged']['means'],
        candidates={k:dict(means=v['damaged']['means'],precision=v['damaged']['pixel_precision'],control_mse=v['controls']['means']['full_mse'],eligible=v['eligible'],failed=[n for n,x in v['clauses'].items() if not x]) for k,v in candidates.items()})),flush=True)


def confirm():
    import numpy as np
    from PIL import Image
    p=check(inputs=True); setup(); selection=read(OUT/'selection.json')
    require(sha(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip(),'Selection changed')
    require(selection['status']=='selected','Stop: no primary candidate passed development')
    audit=read(OUT/'development/verification.json')
    require(audit['status']=='passed' and audit['selection_sha256']==sha(OUT/'selection.json'),'Independent dev verification required')
    require(not (OUT/'confirmation/records.json').exists(),'Confirmation already completed')
    rows=input_rows(p,'confirmation'); assets={}; predictions=[]
    for arm in ('baseline',)+ARMS:
        model=None if arm=='baseline' else load(arm)[0]
        t=.6 if arm=='baseline' else selection['arms'][arm]['threshold']
        for index,(row,control) in enumerate(rows,1):
            prob,path=response(row,control,arm,'confirmation',model)
            assets[relative(path)]=sha(path)
            # Prediction reads only the image being predicted, never the scoring truth/reference.
            image=native(local(row['clean_path'] if control else row['degraded_path']),rgb=True)
            support=prob>=t; repaired=prior.telea(image,support)
            sid=row['source_id']+'_control' if control else row['id']
            directory=OUT/'confirmation/predictions'/arm/sid; directory.mkdir(parents=True,exist_ok=True)
            Image.fromarray(support.astype(np.uint8)*255).save(directory/'mask.png')
            Image.fromarray(repaired).save(directory/'telea.png')
            for dest in (directory/'mask.png',directory/'telea.png'): assets[relative(dest)]=sha(dest)
            predictions.append(dict(id=sid,source_id=row['source_id'],control=control,method=arm,threshold=t,
                response_path=relative(path),mask_path=relative(directory/'mask.png'),telea_path=relative(directory/'telea.png')))
            if index % 12 == 0: print(json.dumps(dict(phase='confirmation_prediction',arm=arm,done=index,total=len(rows))),flush=True)
        del model
    write(OUT/'confirmation/prediction_records.json',predictions)
    write(OUT/'confirmation/assets.json',assets)
    write(OUT/'confirmation/prediction_complete.json',dict(at=prior.base.stamp(),
        selection_sha256=sha(OUT/'selection.json'),prediction_records_sha256=sha(OUT/'confirmation/prediction_records.json'),truth_read_for_inference=False))
    records=[]; lookup={(r['id'],r['method']):r for r in predictions}
    for row,control in rows:
        records.append(score_row(row,control,'input')[0])
        sid=row['source_id']+'_control' if control else row['id']
        for arm in ('baseline',)+ARMS:
            pred=lookup[(sid,arm)]; path=local(pred['response_path'])
            item,mask,repaired=score_row(row,control,arm,np.load(path,allow_pickle=False),pred['threshold'],path)
            require(np.array_equal(native(local(pred['mask_path']))>0,mask),'Mask replay mismatch')
            require(np.array_equal(native(local(pred['telea_path']),rgb=True),repaired),'Repair replay mismatch')
            records.append(item)
    write(OUT/'confirmation/records.json',records)
    aggregate=groups(records)
    gate=gates(aggregate['paired_structure'],aggregate['baseline'],aggregate['input'],36)
    b=aggregate['baseline']['damaged']['source_metrics']; c=aggregate['paired_structure']['damaged']['source_metrics']
    av=np.array([r['full_mse'] for r in c]);bv=np.array([r['full_mse'] for r in b])
    draws=np.random.default_rng(SEED).integers(0,54,size=(10000,54))
    lookup={(r['id'],r['method']):r for r in records}; failures=[]
    for row in p['confirmation']:
        c=lookup[(row['id'],'paired_structure')]
        for other in ('baseline','input','damage_only'):
            b=lookup[(row['id'],other)]
            if c['full_mse']>b['full_mse'] or c['masked_mse']>b['masked_mse']:
                failures.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],baseline=other,
                    full_mse_delta=c['full_mse']-b['full_mse'],masked_mse_delta=c['masked_mse']-b['masked_mse']))
    s=dict(status='complete',protocol_sha256=sha(OUT/'protocol.json'),selection_sha256=sha(OUT/'selection.json'),
        records_sha256=sha(OUT/'confirmation/records.json'),groups=aggregate,gate=gate,
        by_level={level:groups([r for r in records if r['level'] in (level,'control')]) for level in LEVELS},
        full_mse_reduction_vs_baseline_percent=100*(1-av.mean()/bv.mean()),
        source_bootstrap95_gain_percent=np.quantile(100*(1-av[draws].mean(1)/bv[draws].mean(1)),[.025,.975]).tolist(),
        failures=failures,limits=p['limitations'])
    write(OUT/'summary.json',s);write(OUT/'status.json',dict(status='complete',accepted=gate['eligible']))
    print(json.dumps(dict(status='complete',gate=gate,groups={m:dict(means=g['damaged']['means'],pixel_precision=g['damaged']['pixel_precision'],control_mse=g['controls']['means']['full_mse']) for m,g in aggregate.items()})),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','train','develop','confirm'))
    action=parser.parse_args().action
    {'prepare':prepare,'train':train,'develop':develop,'confirm':confirm}[action]()
