"""Frozen three-arm validation experiment using assistant-reviewed negatives.

Source files are read-only. Fixed calibration and matched positive optimizer steps
isolate the effect of adding masked negative supervision. Test opens only on pass.
"""
from __future__ import annotations
import gc
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/training'))
import hard_negative_alpha_finetune as lib

OUT = ROOT/'artifacts/evaluations/assistant_labels_controlled_20260920'
LABELS = ROOT/'data/work/texture_damage_labels_assistant_v1/paired_manifest_with_texture_labels.csv'
NEGATIVES = ROOT/'data/work/structure_negative_labels_assistant_v1/reviewed_training_negatives.csv'
SEED = 2026092001
STEPS = 120
SCALE = 1.35
ARMS = ('base', 'positive_replay', 'reviewed_negative')
METRICS = ('mae','mse','support_mae','background_mean','pearson','support_recall_0_1','precision_0_1')

def guard():
    if psutil.virtual_memory().available < 4*2**30:
        raise RuntimeError('available RAM below 4 GiB; stop')
    if torch.cuda.max_memory_reserved() > 6.5*2**30:
        raise RuntimeError('GPU reservation above 6.5 GiB; stop')

def prepare():
    if OUT.exists():
        raise RuntimeError(f'Preserve existing experiment: {OUT}')
    rows=lib.read_csv(LABELS); negatives=lib.read_csv(NEGATIVES)
    assert len(negatives)==8
    train=[r for r in rows if r['split']=='train']
    trainpaths={r['clean_path'] for r in train}
    heldpaths={r['clean_path'] for r in rows if r['split']!='train'}
    assert trainpaths.isdisjoint(heldpaths)
    for r in negatives:
        assert r['clean_path'] in trainpaths and r['clean_path'] not in heldpaths
        assert r['negative_training_eligible']=='true' and r['source_split']=='train'
    rng=random.Random(SEED)
    positives=[]
    for domain,count in zip(lib.DOMAINS,(90,30)):
        positives += lib.cycle([r for r in train if r['source_dataset']==domain],count,rng)
    rng.shuffle(positives)
    negschedule=lib.cycle(negatives,STEPS//4,rng)
    jobs=[]
    for i,r in enumerate(positives,1):
        jobs.append(dict(step=i,record_id=r['record_id'],rotate=rng.randrange(4),
                         flip=bool(rng.randrange(2)),invert=bool(rng.randrange(2)),
                         negative_index=negschedule[i//4-1]['review_index'] if i%4==0 else None))
    deps=[Path(__file__),Path(lib.__file__),Path(lib.parent.__file__),LABELS,NEGATIVES,
          lib.BASE_CHECKPOINT,lib.BASE_SELECTION,lib.detector.CHECKPOINT,
          Path(lib.detector.__file__),lib.detector.MODEL_DIR/'detection_models/networks.py',
          lib.detector.MODEL_DIR/'detection_models/antialiasing.py']
    deps += [ROOT/r[k] for r in negatives for k in ('clean_path','mask_path')]
    protocol=dict(seed=SEED,steps=STEPS,arms=list(ARMS),scale=SCALE,lr=1e-5,
        trainable_prefixes=list(lib.PREFIXES),jobs=jobs,negative_weight=.25,
        positive_loss='soft BCE + weighted L1 + .1 gradient L1',
        negative_loss='masked zero-target BCE + .5 masked mean alpha; added every 4th positive update',
        control='same initialization, positive images, augmentation, 120 optimizer updates; control lacks negative term',
        negative_supervision='assistant-reviewed algorithm masks, train only; outside-mask pixels ignored',
        inference='existing dual scale and max of normal/inverted grayscale; fixed baseline scale 1.35',
        selection=dict(validation_only=True,mse_max_ratio=1.05,pearson_min_ratio=.98,
            class_recall_max_drop=.05,class_min_unique_sources=5,
            clean_coverage_max_ratio_vs_base=.90,clean_coverage_max_ratio_vs_control=.95),
        limitations=['Assistant image-level texture labels, not pixel class gold',
            'Clean validation coverage is a proxy; clean targets may contain real defects',
            'Eight negative sources are training data; their reduction is not generalization',
            'Texture files overlap across existing splits; no unseen-texture claim',
            'Only five v4 sources in paired test; marked domain has no paired test',
            'Validation and legacy test have been used in prior experiments; exploratory not fresh confirmatory evidence'],
        dependencies={str(p):lib.sha256(p) for p in dict.fromkeys(deps)})
    OUT.mkdir(parents=True)
    lib.write_json(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(lib.sha256(OUT/'protocol.json'))
    lib.write_json(OUT/'status.json',dict(status='prepared'))
    return rows,negatives,protocol

def tensor_pair(row,job,negative=False):
    image=lib.parent.gray(ROOT/row['clean_path' if negative else 'degraded_path'])
    target=lib.parent.gray(ROOT/row['mask_path']).astype(np.float32)/255 if negative else lib.parent.alpha(ROOT/row['alpha_path'])
    assert target.shape==image.shape
    image=np.rot90(image,job['rotate']); target=np.rot90(target,job['rotate'])
    if job['flip']: image=np.fliplr(image);target=np.fliplr(target)
    if job['invert']: image=255-image
    x=F.interpolate(torch.from_numpy(image.copy()).float()[None,None].cuda()/127.5-1,(256,256),mode='bilinear',align_corners=False)
    # Area weights preserve small normal-structure regions that nearest resize can erase.
    y=F.interpolate(torch.from_numpy(target.copy()).float()[None,None].cuda(),(256,256),mode='area')
    return x,y

def train(arm,rows,negatives,protocol):
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    model,provenance=lib.load_model_state(lib.BASE_CHECKPOINT)
    for name,p in model.named_parameters(): p.requires_grad_(name.startswith(lib.PREFIXES))
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm): module.requires_grad_(False)
    model.cuda().float().eval()
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=protocol['lr'],weight_decay=1e-4)
    rowmap={r['record_id']:r for r in rows if r['split']=='train'}
    negmap={r['review_index']:r for r in negatives}
    logs=[];start=time.perf_counter()
    for job in protocol['jobs']:
        x,y=tensor_pair(rowmap[job['record_id']],job)
        optimizer.zero_grad(set_to_none=True)
        z=model(x).float();p=z.sigmoid()
        loss=F.binary_cross_entropy_with_logits(z,y)+(torch.abs(p-y)*(1+3*y)).mean()
        loss=loss+.1*(F.l1_loss(p[:,:,:,1:]-p[:,:,:,:-1],y[:,:,:,1:]-y[:,:,:,:-1])+F.l1_loss(p[:,:,1:,:]-p[:,:,:-1,:],y[:,:,1:,:]-y[:,:,:-1,:]))
        posloss=float(loss.detach());negative_loss=None
        if arm=='reviewed_negative' and job['negative_index']:
            nx,mask=tensor_pair(negmap[job['negative_index']],job,True)
            assert float(mask.sum())>0
            nz=model(nx).float()
            nl=((F.softplus(nz)+.5*nz.sigmoid())*mask).sum()/mask.sum()
            loss=loss+protocol['negative_weight']*nl
            negative_loss=float(nl.detach())
        if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step()
        logs.append(dict(step=job['step'],positive_loss=posloss,negative_loss=negative_loss))
        guard()
        if job['step']%40==0:print(f'{arm} train {job["step"]}/{STEPS}',flush=True)
    state={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    checkpoint=OUT/f'{arm}.pt'
    torch.save(dict(trainable_state=state,base_sha256=provenance['weights_sha256'],
                    protocol_sha256=lib.sha256(OUT/'protocol.json')),checkpoint)
    lib.write_json(OUT/f'training_{arm}.json',dict(logs=logs,seconds=time.perf_counter()-start,checkpoint_sha256=lib.sha256(checkpoint)))
    del model,optimizer,state;lib.detector._load_model.cache_clear();gc.collect();torch.cuda.empty_cache()
    return checkpoint

def metrics(p,y):
    m=lib.parent.alpha_metrics(p,y);positive=y>.1;pred=p>.1
    tp=int((pred & positive).sum())
    m['support_recall_0_1']=tp/int(positive.sum()) if positive.any() else None
    m['precision_0_1']=tp/int(pred.sum()) if pred.any() else None
    return m

def grouped(records,key):
    groups=defaultdict(list)
    for r in records:groups[r[key]].append(r)
    out={}
    for name,rs in groups.items():
        s=dict(rows=len(rs),unique_sources=len({r['clean_path'] for r in rs}))
        for k in METRICS:
            vals=[r[k] for r in rs if r[k] is not None]
            s[k]=float(np.mean(vals)) if vals else None
        out[name]=s
    return out

def predict(model,path):
    guard()
    p=np.clip(lib.parent.predict_multiscale(model,lib.parent.gray(ROOT/path),'cuda')*SCALE,0,1)
    if not np.isfinite(p).all():raise RuntimeError('nonfinite prediction')
    return p

def evaluate(arm,checkpoint,rows,negatives):
    model,_=lib.load_model_state(checkpoint);model.cuda().float().eval().requires_grad_(False)
    validation=[r for r in rows if r['split']=='validation'];clean=lib.unique_sources(validation)
    records=[];clean_records=[];training_scores=[]
    previewdir=OUT/'previews';previewdir.mkdir(exist_ok=True)
    first_by_family={}
    for r in validation:first_by_family.setdefault(r['damage_family'],r['record_id'])
    for i,r in enumerate(validation,1):
        p=predict(model,r['degraded_path']);y=lib.parent.alpha(ROOT/r['alpha_path'])
        records.append({k:r[k] for k in ('record_id','source_dataset','source_id','clean_path','damage_family')}|metrics(p,y))
        if r['record_id'] in first_by_family.values():
            Image.fromarray(np.rint(p*255).astype(np.uint8)).save(previewdir/f'{arm}_{r["damage_family"]}.png')
        if i%60==0:print(f'{arm} validation damaged {i}/{len(validation)}',flush=True)
    for i,r in enumerate(clean,1):
        p=predict(model,r['clean_path'])
        clean_records.append(dict(source_id=r['source_id'],source_dataset=r['source_dataset'],
            clean_path=r['clean_path'],coverage=float(np.mean(p>.1)),mean_alpha=float(p.mean())))
        if i%30==0:print(f'{arm} validation clean {i}/{len(clean)}',flush=True)
    for r in negatives:
        p=predict(model,r['clean_path']);m=lib.parent.gray(ROOT/r['mask_path'])>0
        training_scores.append(dict(source_id=r['source_id'],masked_mean_alpha=float(p[m].mean()),
            masked_coverage=float(np.mean(p[m]>.1))))
    summary=lib.paired_summary(records)
    summary['by_family']=grouped(records,'damage_family')
    domain_family=[dict(r,domain_family=r['source_dataset']+' / '+r['damage_family']) for r in records]
    summary['by_domain_family']=grouped(domain_family,'domain_family')
    summary['clean_coverage']=float(np.mean([r['coverage'] for r in clean_records]))
    summary['clean_macro_domain_coverage']=float(np.mean([np.mean([r['coverage'] for r in clean_records if r['source_dataset']==d]) for d in lib.DOMAINS]))
    summary['training_negative_mean_alpha']=float(np.mean([r['masked_mean_alpha'] for r in training_scores]))
    lib.write_json(OUT/f'validation_{arm}.json',summary)
    lib.write_json(OUT/f'records_{arm}.json',dict(paired=records,clean=clean_records,training_negatives=training_scores))
    del model;lib.detector._load_model.cache_clear();gc.collect();torch.cuda.empty_cache()
    print(f'{arm}: MSE={summary["macro_mean_mse"]:.6f}, r={summary["macro_mean_pearson"]:.4f}, clean={summary["clean_coverage"]:.6f}',flush=True)
    return summary

def decision(summaries):
    b=summaries['base'];c=summaries['positive_replay'];n=summaries['reviewed_negative']
    failures=[];family_checks={}
    for label,s in b['by_family'].items():
        if label=='low_signal_unclear' or s['unique_sources']<5 or s['support_recall_0_1'] is None:continue
        delta=n['by_family'][label]['support_recall_0_1']-s['support_recall_0_1']
        family_checks[label]=dict(recall_change=delta,pass_guard=delta>=-.05)
    checks=dict(mse_guard=n['macro_mean_mse']<=b['macro_mean_mse']*1.05,
        correlation_guard=n['macro_mean_pearson']>=b['macro_mean_pearson']*.98,
        family_recall_guard=all(v['pass_guard'] for v in family_checks.values()),
        clean_improves_base=n['clean_coverage']<=b['clean_coverage']*.90,
        clean_improves_control=n['clean_coverage']<=c['clean_coverage']*.95)
    return dict(passed=all(checks.values()),checks=checks,family_checks=family_checks,
                selected='reviewed_negative' if all(checks.values()) else 'base',
                selection_uses_test=False)

def heldout(checkpoint):
    """Only run after validation decision has been persisted."""
    assert lib.read_json(OUT/'selection.json')['passed']
    model,_=lib.load_model_state(checkpoint);model.cuda().float().eval().requires_grad_(False)
    test=[];real=[]
    for r in lib.read_csv(lib.DATA/'paired_test.csv'):
        p=predict(model,r['degraded_path'])
        test.append(dict(record_id=r['record_id'],**metrics(p,lib.parent.alpha(ROOT/r['alpha_path']))))
    for i,r in enumerate(lib.read_csv(lib.DATA/'real_test_manifest.csv'),1):
        p=predict(model,r['image_path']);flat=p.ravel();k=max(1,round(flat.size*.01))
        real.append(dict(record_id=r['record_id'],dataset_class=r['dataset_class'],
            top1pct_mean=float(np.partition(flat,-k)[-k:].mean()),coverage_gt_0_1=float(np.mean(flat>.1))))
        if i%50==0:print(f'legacy real test {i}/223',flush=True)
    value=dict(paired=test,real=real,weak_auc=lib.weak_auc(real),
        clean_coverage=float(np.mean([r['coverage_gt_0_1'] for r in real if r['dataset_class']=='clean_near'])))
    lib.write_json(OUT/'legacy_test.json',value)
    del model;lib.detector._load_model.cache_clear();gc.collect();torch.cuda.empty_cache()

def report(summaries,selection,rows,runtime):
    chinese={'scratch_linear':'线状划痕','stain_smudge':'污渍/涂抹','abrasion_grain':'颗粒磨损','mixed_damage':'混合破损','low_signal_unclear':'不确定'}
    lines=['# 助手标注后的受控实验','',
        '本轮沿用现有 seed2 破损检测模型，比较原模型、120 步配对数据继续训练、相同 120 步训练并加入 8 张助手复核负样本。后者每 4 步加一次局部负监督，权重 0.25。固定原校准系数 1.35，不为新模型单独调阈值。','',
        '## 验证集结果','',
        '|组别|两来源等权 MSE ↓|两来源等权相关系数 ↑|干净图覆盖率 ↓|训练负区域平均强度 ↓|',
        '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        s=summaries[arm]
        lines.append(f'|{arm}|{s["macro_mean_mse"]:.6f}|{s["macro_mean_pearson"]:.4f}|{s["clean_coverage"]:.2%}|{s["training_negative_mean_alpha"]:.4f}|')
    lines+=['','213 张破损验证图、71 个干净验证来源；8 张负样本仅用于训练，其训练区域下降不能证明泛化。干净图覆盖率是误检代理指标，不是人工像素真值上的误检率。','',
            '## 按助手纹理类型分组','',
            '|类型|样本/照片来源|原 MSE|继续训练 MSE|加负样本 MSE|原召回→加负样本召回|',
            '|---|---:|---:|---:|---:|---:|']
    for family,b in sorted(summaries['base']['by_family'].items()):
        n=summaries['reviewed_negative']['by_family'][family];c=summaries['positive_replay']['by_family'][family]
        rec=lambda v:'无目标' if v is None else f'{v:.1%}'
        lines.append(f'|{chinese[family]}|{b["rows"]}/{b["unique_sources"]}|{b["mse"]:.6f}|{c["mse"]:.6f}|{n["mse"]:.6f}|{rec(b["support_recall_0_1"])} → {rec(n["support_recall_0_1"])}|')
    lines+=['','召回是在该类型样本的总体透明度 >0.1 区域上计算；类型来自源纹理弱标签，并非类别像素真值。各类破损强度与来源组成不同，不能仅凭 MSE 排名判断类别难度。','',
            '## 判定','',f'验证保护条件：{json.dumps(selection["checks"],ensure_ascii=False)}','',
            '通过预设验证条件；随后执行已使用过的测试集复验，结果属于探索性证据。' if selection['passed'] else '未通过预设验证条件，保留原 seed2 模型；本轮不打开测试集，也不继续搜索同类参数。',
            '', '## 范围与限制','',
            '照片、纹理和旧模型文件未改动。未生成新破损、未下载权重。两训练组使用相同配对样本与增强；增强只在内存中执行。',
            '现有划分的纹理仍有交叉，不能声称陌生纹理泛化。8 张负样本规模小，只有一个训练随机种子。验证集已被多轮使用，结果需新来源数据再验证。',
            f'本轮总耗时 {runtime["seconds"]:.1f} 秒；峰值 PyTorch 显存预留 {runtime["peak_gpu_reserved_GiB"]:.2f} GiB；输出 {runtime["output_MiB"]:.1f} MiB。','',
            '## 可视对照','', '以下每行从左至右为：破损输入、透明度真值、原模型、继续训练、加入复核负样本。每类固定取验证清单首张，不按效果挑选。','',
            f'![类型对照]({(OUT/"family_comparison.jpg").as_posix()})']
    (OUT/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')

def sheet(rows):
    chosen={}
    for r in rows:
        if r['split']=='validation':chosen.setdefault(r['damage_family'],r)
    canvas=Image.new('RGB',(1280,len(chosen)*284),'white');draw=ImageDraw.Draw(canvas)
    for i,(family,r) in enumerate(sorted(chosen.items())):
        draw.text((5,i*284+4),family+' | input / target / base / replay / reviewed',fill='black')
        paths=[ROOT/r['degraded_path'],ROOT/r['alpha_path']]+[OUT/'previews'/f'{a}_{family}.png' for a in ARMS]
        for j,path in enumerate(paths):
            with Image.open(path) as im:tile=ImageOps.contain(im.convert('RGB'),(250,250))
            canvas.paste(tile,(j*256+(256-tile.width)//2,i*284+26+(250-tile.height)//2))
    canvas.save(OUT/'family_comparison.jpg',quality=92)

def main():
    started=time.perf_counter();rows,negatives,protocol=prepare()
    assert torch.cuda.is_available()
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.reset_peak_memory_stats();guard()
    summaries={};paths={'base':lib.BASE_CHECKPOINT}
    summaries['base']=evaluate('base',paths['base'],rows,negatives)
    # Reproducing the frozen baseline guards against changed preprocessing/runtime.
    ref=lib.read_json(ROOT/'artifacts/evaluations/combined_alpha_structural_hard_negative_20260919/validation_base_step0.json')
    assert abs(summaries['base']['macro_mean_mse']-ref['macro_mean_mse'])<1e-6
    for arm in ARMS[1:]:
        paths[arm]=train(arm,rows,negatives,protocol)
        summaries[arm]=evaluate(arm,paths[arm],rows,negatives)
    selection=decision(summaries);lib.write_json(OUT/'selection.json',selection)
    if selection['passed']:heldout(paths['reviewed_negative'])
    sheet(rows)
    for p,digest in protocol['dependencies'].items():
        assert lib.sha256(Path(p))==digest, f'changed dependency: {p}'
    runtime=dict(seconds=time.perf_counter()-started,peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        output_MiB=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())/2**20,downloads=0)
    lib.write_json(OUT/'summary.json',dict(arms=summaries,selection=selection,runtime=runtime))
    report(summaries,selection,rows,runtime)
    lib.write_json(OUT/'audit.json',dict(status='passed',dependencies_unchanged=True,negative_sources_train_only=True,
        matched_positive_schedule=True,fixed_scale=SCALE,test_run=selection['passed']))
    lib.write_json(OUT/'status.json',dict(status='complete',selected=selection['selected'],test_run=selection['passed']))
    print(json.dumps(dict(selection=selection,runtime=runtime),indent=2),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        if OUT.exists():lib.write_json(OUT/'failure.json',dict(error=repr(e)))
        raise
