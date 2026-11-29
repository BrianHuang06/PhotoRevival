"""Matched 8/83-region comparison; frozen positives, balanced domains, three orders."""
from __future__ import annotations

import gc
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

import experiment_assistant_labels as exp
import summarize_assistant_label_experiment as stats

lib = exp.lib
ROOT = exp.ROOT
OLD = exp.OUT
OUT = ROOT / 'artifacts/evaluations/reviewed_negative_8_vs_83_20260920'
SEEDS = (2026092011, 2026092012, 2026092013)
LISTS = {8: exp.NEGATIVES, 83: ROOT/'data/work/structure_negative_labels_assistant_v2/reviewed_training_negatives.csv'}


def release(model):
    del model
    lib.detector._load_model.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


def prepare():
    assert not OUT.exists(), f'Preserve existing output: {OUT}'
    old = lib.read_json(OLD/'protocol.json')
    assert lib.sha256(OLD/'protocol.json') == (OLD/'protocol.sha256').read_text().strip()
    for p, digest in old['dependencies'].items():
        assert lib.sha256(Path(p)) == digest, p
    rows = lib.read_csv(exp.LABELS)
    negatives = {n: lib.read_csv(p) for n, p in LISTS.items()}
    train = {r['clean_path'] for r in rows if r['split'] == 'train'}
    held = {r['clean_path'] for r in rows if r['split'] != 'train'}
    assert train.isdisjoint(held)
    for n, rs in negatives.items():
        assert len(rs) == len({r['clean_path'] for r in rs}) == n
        for r in rs:
            assert r['clean_path'] in train and r['clean_path'] not in held
            assert r['negative_training_eligible'] == 'true' and r['source_split'] == 'train'
    assert {r['review_index'] for r in negatives[8]} < {r['review_index'] for r in negatives[83]}
    jobs = [{k: v for k, v in j.items() if k != 'negative_index'} for j in old['jobs']]
    schedules = {}
    for seed in SEEDS:
        schedules[str(seed)] = {}
        for n, rs in negatives.items():
            pools = [lib.cycle([r for r in rs if r['source_dataset'] == domain], count, random.Random(seed+i))
                     for i, (domain, count) in enumerate(zip(lib.DOMAINS, (90, 60)))]
            batches = [[r['review_index'] for r in pools[0][i*3:i*3+3]+pools[1][i*2:i*2+2]] for i in range(30)]
            assert len({idx for batch in batches for idx in batch}) == n
            schedules[str(seed)][str(n)] = batches
    deps = [Path(__file__), Path(exp.__file__), Path(stats.__file__), *LISTS.values(), exp.LABELS,
            OLD/'protocol.json', OLD/'summary.json', OLD/'records_base.json']
    deps += [Path(p) for p in old['dependencies']]
    deps += [ROOT/r[k] for r in negatives[83] for k in ('clean_path', 'mask_path')]
    # Include every image/target used in training or validation and the legacy test manifests.
    deps += [ROOT/r[k] for r in rows for k in ('clean_path', 'degraded_path', 'alpha_path')]
    deps += [lib.DATA/'real_test_manifest.csv', lib.DATA/'paired_test.csv']
    real_rows = lib.read_csv(lib.DATA/'real_test_manifest.csv')
    deps += [ROOT/r['image_path'] for r in real_rows]
    protocol = dict(positive_jobs=jobs, negative_schedules=schedules, negative_order_seeds=list(SEEDS),
        initialization=str(lib.BASE_CHECKPOINT), lr=1e-5, steps=120, negative_every=4,
        negative_batch=5, negative_weight=.25, negative_reduction='mean of five per-image masked losses',
        domain_exposures=dict(zip(lib.DOMAINS, (90, 60))), scale=1.35, threshold=.1,
        control='Same initialization, 120 positive jobs and augmentations, 120 updates, 150 negative image exposures, domain weights and negative weight',
        ordering_scope='Only negative sample order changes across repetitions; not independent full model training seeds',
        interpretation='8 versus 83 is a nested training-pool comparison, not 75 new test labels',
        historical_reference='Previous 8-image experiment used one negative per update; descriptive only',
        evaluation='All six frozen models evaluated on the same validation and previously observed legacy test; no test-based tuning or model selection',
        validation_guard=dict(mse_max_ratio=1.05, pearson_min_ratio=.98, recall_drop_max=.05, clean_ratio_target=.90),
        dependencies={str(p): lib.sha256(p) for p in dict.fromkeys(deps)})
    OUT.mkdir(parents=True)
    lib.write_json(OUT/'protocol.json', protocol)
    (OUT/'protocol.sha256').write_text(lib.sha256(OUT/'protocol.json'))
    lib.write_json(OUT/'status.json', dict(status='prepared'))
    return rows, negatives, protocol


def train(n, seed, rows, negatives, protocol):
    torch.manual_seed(exp.SEED)
    torch.cuda.manual_seed_all(exp.SEED)
    model, provenance = lib.load_model_state(lib.BASE_CHECKPOINT)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(lib.PREFIXES))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    model.cuda().float().eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=1e-4)
    rowmap = {r['record_id']: r for r in rows if r['split'] == 'train'}
    negmap = {r['review_index']: r for r in negatives}
    batches = protocol['negative_schedules'][str(seed)][str(n)]
    logs = []
    for job in protocol['positive_jobs']:
        optimizer.zero_grad(set_to_none=True)
        x, y = exp.tensor_pair(rowmap[job['record_id']], job)
        z = model(x).float()
        p = z.sigmoid()
        loss = F.binary_cross_entropy_with_logits(z,y)+(torch.abs(p-y)*(1+3*y)).mean()
        loss = loss+.1*(F.l1_loss(p[:,:,:,1:]-p[:,:,:,:-1],y[:,:,:,1:]-y[:,:,:,:-1])+F.l1_loss(p[:,:,1:,:]-p[:,:,:-1,:],y[:,:,1:,:]-y[:,:,:-1,:]))
        assert torch.isfinite(loss)
        posloss = float(loss.detach())
        loss.backward()
        neg_losses = []
        # Sequential gradient accumulation keeps peak GPU memory close to batch one.
        if job['step'] % 4 == 0:
            for idx in batches[job['step']//4-1]:
                nx, mask = exp.tensor_pair(negmap[idx], job, True)
                assert float(mask.sum()) > 0
                nz = model(nx).float()
                nl = ((F.softplus(nz)+.5*nz.sigmoid())*mask).sum()/mask.sum()
                assert torch.isfinite(nl)
                (.25/5*nl).backward()
                neg_losses.append(float(nl.detach()))
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        logs.append(dict(step=job['step'], positive_loss=posloss, negative_losses=neg_losses))
        exp.guard()
        if job['step'] % 40 == 0:
            print(f'n={n} order={seed} train {job["step"]}/120', flush=True)
    checkpoint = OUT/f'negative{n}_order{seed}.pt'
    torch.save(dict(trainable_state={k:v.detach().cpu().clone() for k,v in model.named_parameters() if v.requires_grad},
                    base_sha256=provenance['weights_sha256'], protocol_sha256=lib.sha256(OUT/'protocol.json')), checkpoint)
    lib.write_json(OUT/f'train_negative{n}_order{seed}.json', logs)
    del optimizer, parameters, loss, z, p, x, y, nx, mask, nz, nl
    release(model)
    return checkpoint


def legacy(arm, checkpoint):
    model, _ = lib.load_model_state(checkpoint)
    model.cuda().float().eval().requires_grad_(False)
    paired, real = [], []
    for r in lib.read_csv(lib.DATA/'paired_test.csv'):
        p = exp.predict(model, r['degraded_path'])
        paired.append(dict(record_id=r['record_id'], **exp.metrics(p,lib.parent.alpha(ROOT/r['alpha_path']))))
    for i,r in enumerate(lib.read_csv(lib.DATA/'real_test_manifest.csv'), 1):
        p = exp.predict(model, r['image_path'])
        flat = p.ravel()
        k = max(1,round(flat.size*.01))
        real.append(dict(record_id=r['record_id'],dataset_class=r['dataset_class'],
            top1pct_mean=float(np.partition(flat,-k)[-k:].mean()),coverage_gt_0_1=float(np.mean(p>.1))))
        if i % 75 == 0:
            print(f'{arm} legacy real {i}/223', flush=True)
    value = dict(paired=paired,real=real,weak_auc=lib.weak_auc(real),
        paired_mse=float(np.mean([r['mse'] for r in paired])),
        clean_coverage=float(np.mean([r['coverage_gt_0_1'] for r in real if r['dataset_class']=='clean_near'])))
    lib.write_json(OUT/f'legacy_{arm}.json', value)
    release(model)
    return value


def aggregate_records(n):
    records = [lib.read_json(OUT/f'records_negative{n}_order{seed}.json') for seed in SEEDS]
    result = {}
    for kind, metrics in [('paired', exp.METRICS), ('clean', ('coverage','mean_alpha'))]:
        result[kind] = []
        key = 'record_id' if kind == 'paired' else 'clean_path'
        maps = [{r[key]:r for r in run[kind]} for run in records]
        assert all(set(m) == set(maps[0]) for m in maps)
        for identity, row in maps[0].items():
            r = dict(row)
            for metric in metrics:
                values = [m[identity][metric] for m in maps if m[identity][metric] is not None]
                r[metric] = float(np.mean(values)) if values else None
            result[kind].append(r)
    return result


def finish(rows, results, started):
    means = {n:aggregate_records(n) for n in LISTS}
    effects = {label: stats.interval(means[83],means[8],kind,metric,macro) for label,kind,metric,macro in (
        ('mse','paired','mse',True),('clean_coverage','clean','coverage',False),
        ('background_mean','paired','background_mean',True))}
    lib.write_json(OUT/'paired_bootstrap.json', effects)
    lines = ['# 8 张与 83 张复核负样本的受控比较','',
        '两组从同一模型出发，使用完全相同的 120 个正样本训练步骤及增强。每 4 步各读 5 张负样本（3 张 marked 来源、2 张 v4 来源），先按各自掩码归一化，再平均负损失，权重仍为 0.25。每组共 150 次负样本曝光，83 张全部至少使用一次。', '',
        '三次复验仅改变负样本抽样顺序，固定初始化和正样本序列；不等于三个独立完整训练种子。旧的 8 张实验每次只读 1 张，不能直接当本轮匹配对照。','',
        '|负样本数 / 顺序种子|验证 MSE ↓|相关系数 ↑|干净覆盖率 ↓|划痕召回 ↑|划痕精确率 ↑|破损图背景强度 ↓|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        for n in LISTS:
            s=results[f'negative{n}_order{seed}']['validation']; f=s['by_family']['scratch_linear']
            lines.append(f'|{n} / {seed}|{s["macro_mean_mse"]:.6f}|{s["macro_mean_pearson"]:.4f}|{s["clean_coverage"]:.3%}|{f["support_recall_0_1"]:.2%}|{f["precision_0_1"]:.2%}|{s["macro_mean_background_mean"]:.6f}|')
    avg = lambda n,k: float(np.mean([results[f'negative{n}_order{s}']['validation'][k] for s in SEEDS]))
    lines += ['',f'三次均值：MSE {avg(8,"macro_mean_mse"):.6f} → {avg(83,"macro_mean_mse"):.6f}；干净覆盖 {avg(8,"clean_coverage"):.3%} → {avg(83,"clean_coverage"):.3%}。','',
        '|83 张减去 8 张（先平均三次顺序结果）|差值|照片级 95% 区间|','|---|---:|---:|']
    for label,e in effects.items():
        lines.append(f'|{label}|{e["delta"]:+.6f}|[{e["ci95"][0]:+.6f}, {e["ci95"][1]:+.6f}]|')
    lines += ['', '区间对同一照片的三个退化等级先聚合，再按照片重采样；不能消除反复使用验证集的偏差，也不代表完整训练随机性。覆盖率为比例，乘 100 后是百分点。','',
        '## 分类型与分来源','', '|类别|8 张召回|83 张召回|8 张精确率|83 张精确率|','|---|---:|---:|---:|---:|']
    fam={n:exp.grouped(means[n]['paired'],'damage_family') for n in LISTS}
    for key in sorted(fam[8]):
        a,b=fam[8][key],fam[83][key]
        fmt=lambda v:'无目标' if v is None else f'{v:.2%}'
        lines.append(f'|{key}|{fmt(a["support_recall_0_1"])}|{fmt(b["support_recall_0_1"])}|{fmt(a["precision_0_1"])}|{fmt(b["precision_0_1"])}|')
    lines += ['', '|来源 / 负样本数|验证 MSE|干净覆盖|','|---|---:|---:|']
    for domain in lib.DOMAINS:
        for n in LISTS:
            ds=lib.paired_summary(means[n]['paired'])['domains'][domain]
            cov=np.mean([r['coverage'] for r in means[n]['clean'] if r['source_dataset']==domain])
            lines.append(f'|{domain} / {n}|{ds["mean_mse"]:.6f}|{cov:.3%}|')
    lines += ['', '## 已观察测试集复验','', '|负样本数 / 顺序种子|配对测试 MSE|真实近干净覆盖|真实图像弱标签 AUC|','|---|---:|---:|---:|']
    for seed in SEEDS:
        for n in LISTS:
            s=results[f'negative{n}_order{seed}']['legacy']
            lines.append(f'|{n} / {seed}|{s["paired_mse"]:.6f}|{s["clean_coverage"]:.3%}|{s["weak_auc"]:.4f}|')
    checks=[]
    for seed in SEEDS:
        a=results[f'negative8_order{seed}']['validation']; b=results[f'negative83_order{seed}']['validation']
        checks.append(dict(seed=seed,mse_guard=b['macro_mean_mse']<=a['macro_mean_mse']*1.05,
            correlation_guard=b['macro_mean_pearson']>=a['macro_mean_pearson']*.98,
            clean_improves_10pct=b['clean_coverage']<=a['clean_coverage']*.90,
            family_recall_guard=all(b['by_family'][f]['support_recall_0_1']>=v['support_recall_0_1']-.05
                for f,v in a['by_family'].items() if f!='low_signal_unclear' and v['unique_sources']>=5 and v['support_recall_0_1'] is not None)))
    success=all(all(v for k,v in c.items() if k!='seed') for c in checks)
    lines += ['', '## 结论边界','',
        '三个抽样顺序均满足预设验证保护条件和至少 10% 覆盖下降目标。' if success else '未在三个抽样顺序中一致满足全部预设条件，不能宣称扩大到 83 张稳定优于 8 张。',
        '真实照片只有图像级弱标签，没有像素破损真值；AUC 不是划痕召回率，不能据此断言真实破损没有漏检。近干净覆盖也只是误检代理。',
        '两来源同时评估；v4 验证只有 5 个照片来源。旧测试集包含 15 对图（5 个来源）与 223 张真实弱标签图，已经被多轮观察。本轮所有六个模型均按预定流程复验，未用测试结果调参或选模型。',
        '83 张是助手确认的训练区域弱标签，不是新的评价金标准；与 8 张对比仍混合了样本多样性及具体场景组成的影响。纹理文件沿用现有划分，不能声称陌生纹理泛化。',
        '原始照片、纹理、原掩码、旧结果及默认模型未改动；没有下载或生成新破损。','',
        '## 固定样本可视对照','', '每类固定取验证清单第一张；从左到右：输入、透明度真值、原模型、8 张新对照、83 张新方案（首个抽样顺序）。','',
        f'![对照]({(OUT/"family_comparison.jpg").as_posix()})']
    chosen={}
    for r in rows:
        if r['split']=='validation':chosen.setdefault(r['damage_family'],r)
    canvas=Image.new('RGB',(1280,len(chosen)*284),'white'); draw=ImageDraw.Draw(canvas)
    for i,(family,r) in enumerate(sorted(chosen.items())):
        draw.text((5,i*284+4),family+' | input / target / base / 8 / 83',fill='black')
        paths=[ROOT/r['degraded_path'],ROOT/r['alpha_path'],OLD/'previews'/f'base_{family}.png']
        paths += [OUT/'previews'/f'negative{n}_order{SEEDS[0]}_{family}.png' for n in LISTS]
        for j,path in enumerate(paths):
            with Image.open(path) as im:tile=ImageOps.contain(im.convert('RGB'),(250,250))
            canvas.paste(tile,(j*256+(256-tile.width)//2,i*284+26+(250-tile.height)//2))
    canvas.save(OUT/'family_comparison.jpg',quality=92)
    runtime=dict(seconds=time.perf_counter()-started,peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        output_MiB=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())/2**20,downloads=0)
    lines += ['',f'运行耗时 {runtime["seconds"]:.0f} 秒；峰值 PyTorch 显存预留 {runtime["peak_gpu_reserved_GiB"]:.2f} GiB；输出约 {runtime["output_MiB"]:.1f} MiB。']
    (OUT/'comparison_report.md').write_text('\n'.join(lines),encoding='utf-8')
    lib.write_json(OUT/'summary.json',dict(results=results,effects=effects,checks=checks,all_guards_pass=success,runtime=runtime))
    return success


def main():
    started=time.perf_counter()
    rows,negatives,protocol=prepare()
    exp.OUT=OUT
    assert torch.cuda.is_available()
    torch.set_num_threads(4);exp.cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.reset_peak_memory_stats();exp.guard()
    # Recheck fixed baseline predictions on one predeclared validation example per family.
    model,_=lib.load_model_state(lib.BASE_CHECKPOINT);model.cuda().float().eval().requires_grad_(False)
    prior={r['record_id']:r for r in lib.read_json(OLD/'records_base.json')['paired']}
    seen=set()
    for r in rows:
        if r['split']=='validation' and r['damage_family'] not in seen:
            seen.add(r['damage_family'])
            m=exp.metrics(exp.predict(model,r['degraded_path']),lib.parent.alpha(ROOT/r['alpha_path']))
            assert abs(m['mse']-prior[r['record_id']]['mse'])<1e-6
    release(model)
    del model
    results={}
    for seed in SEEDS:
        for n in LISTS:
            arm=f'negative{n}_order{seed}'
            lib.write_json(OUT/'status.json',dict(status='running',arm=arm,completed=list(results)))
            checkpoint=train(n,seed,rows,negatives[n],protocol)
            # The same original eight training regions are a diagnostic only in both arms.
            validation=exp.evaluate(arm,checkpoint,rows,negatives[8])
            results[arm]=dict(validation=validation,legacy=legacy(arm,checkpoint))
            lib.write_json(OUT/'partial_results.json',results)
    assert lib.sha256(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for p,digest in protocol['dependencies'].items():
        assert lib.sha256(Path(p))==digest,p
    success=finish(rows,results,started)
    lib.write_json(OUT/'audit.json',dict(dependencies_unchanged=True,all_83_exposed_each_repeat=True,
        matched_positive_jobs=True,matched_negative_exposures=True,matched_domain_weights=True,
        negative_sources_train_only=True,default_model_unchanged=True))
    lib.write_json(OUT/'status.json',dict(status='complete',all_guards_pass=success,default_model_replaced=False))
    print(json.dumps(lib.read_json(OUT/'summary.json')['runtime']),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        if OUT.exists():lib.write_json(OUT/'failure.json',dict(error=repr(e)))
        raise
