"""Read-only data/loss audit and frozen-state gradient probes; no optimizer steps."""
from __future__ import annotations

import gc
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

import compare_reviewed_negative_sizes as cmp

exp, lib, ROOT = cmp.exp, cmp.lib, cmp.ROOT
RUN = cmp.OUT
OUT = ROOT/'artifacts/evaluations/reviewed_negative_diagnosis_20260920'


def summary(values):
    a=np.asarray(values,dtype=float)
    return dict(count=len(a),mean=float(a.mean()),min=float(a.min()),median=float(np.median(a)),
                p90=float(np.quantile(a,.9)),max=float(a.max())) if len(a) else {}


def resize(a,mode):
    t=torch.from_numpy(a.copy()).float()[None,None]
    return F.interpolate(t,(256,256),mode=mode,**({'align_corners':False} if mode=='bilinear' else {}))[0,0].numpy()


def save_csv(name, rows):
    if rows:lib.write_csv(OUT/name,rows,list(rows[0]))


def image_signature(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def static_audit(rows, negatives, protocol):
    old_ids={r['review_index'] for r in negatives[8]}
    paired=defaultdict(list)
    for r in rows:
        if r['split']=='train':paired[r['clean_path']].append(r)
    schedule_ids={j['record_id'] for j in protocol['positive_jobs']}
    geometry=[];visibility=[];exposures=[];loss_records=[]
    clean_signatures=defaultdict(list)
    maps={r['review_index']:r for r in negatives[83]}
    masks={}
    for r in negatives[83]:
        clean=lib.parent.gray(ROOT/r['clean_path'])
        mask=lib.parent.gray(ROOT/r['mask_path'])
        assert mask.shape==clean.shape and set(np.unique(mask)) <= {0,255}
        m=resize(mask.astype(np.float32)/255,'area')
        c=resize(clean.astype(np.float32)/127.5-1,'bilinear')
        clean_signatures[image_signature(c)].append(r['review_index'])
        mass=float(m.sum()); effective=int((m>0).sum())
        assert mass>0
        masks[r['review_index']]=m
        count,labels,stats,_=cv2.connectedComponentsWithStats((mask>0).astype(np.uint8),8)
        geometry.append(dict(review_index=r['review_index'],source_id=r['source_id'],source_dataset=r['source_dataset'],
            cohort='old8' if r['review_index'] in old_ids else 'new75',clean_path=r['clean_path'],mask_path=r['mask_path'],
            original_mask_pixels=int((mask>0).sum()),original_mask_fraction=float((mask>0).mean()),
            mass_256=mass,effective_pixels_256=effective,soft_edge_mass_fraction=float(m[(m>0)&(m<1)].sum()/mass),
            components=count-1,largest_component_fraction=float(stats[1:,cv2.CC_STAT_AREA].max()/(mask>0).sum()),
            max_negative_bce_coefficient_vs_positive_mean=float(.05*m.max()/mass*65536),
            resize_mass_ratio=float(m.mean()/((mask>0).mean()))))
        for p in paired[r['clean_path']]:
            damaged=lib.parent.gray(ROOT/p['degraded_path'])
            alpha=lib.parent.alpha(ROOT/p['alpha_path'])
            assert damaged.shape==clean.shape==alpha.shape
            d=resize(damaged.astype(np.float32)/127.5-1,'bilinear')
            y=resize(alpha,'area')
            diff=np.abs(d-c)*127.5
            support=y>.1
            overlap=m*support
            den=float(overlap.sum())
            local_diff=cv2.dilate(diff,np.ones((3,3),np.uint8))
            visibility.append(dict(review_index=r['review_index'],record_id=p['record_id'],source_dataset=r['source_dataset'],
                in_positive_schedule=p['record_id'] in schedule_ids,cohort='old8' if r['review_index'] in old_ids else 'new75',
                alpha_support_mass_in_negative_region=den,negative_mass=mass,
                support_overlap_fraction=den/mass,
                weak_difference_mass=float((overlap*(diff<=1)).sum()),
                weak_context_difference_mass=float((overlap*(local_diff<=1)).sum()),
                whole_support_pixels=int(support.sum()),whole_low_difference_pixels=int((support&(diff<=1)).sum()),
                exact_same_resized_clean_and_degraded=bool(np.array_equal(c,d))))
    exact_conflicts=[]
    for j in protocol['positive_jobs']:
        row=next(r for r in rows if r['record_id']==j['record_id'])
        a=resize(lib.parent.gray(ROOT/row['degraded_path']).astype(np.float32)/127.5-1,'bilinear')
        for idx in clean_signatures.get(image_signature(a),[]):
            y=resize(lib.parent.alpha(ROOT/row['alpha_path']),'area')
            exact_conflicts.append(dict(record_id=row['record_id'],negative_index=idx,
                contradictory_alpha_mass=float((y*masks[idx]).sum())))
    for seed in cmp.SEEDS:
        for n in (8,83):
            batches=protocol['negative_schedules'][str(seed)][str(n)]
            logs=lib.read_json(RUN/f'train_negative{n}_order{seed}.json')
            assert len(logs)==120
            counts=Counter(idx for batch in batches for idx in batch)
            assert len(counts)==n and sum(counts.values())==150
            for idx,count in counts.items():
                exposures.append(dict(seed=seed,pool_size=n,review_index=idx,source_dataset=maps[idx]['source_dataset'],
                    cohort='old8' if idx in old_ids else 'new75',exposures=count))
            for j,log in zip(protocol['positive_jobs'],logs):
                assert j['step']==log['step']
                if j['step']%4:assert not log['negative_losses'];continue
                batch=batches[j['step']//4-1]
                assert len(log['negative_losses'])==len(batch)==5
                for idx,loss in zip(batch,log['negative_losses']):
                    loss_records.append(dict(seed=seed,pool_size=n,step=j['step'],review_index=idx,
                        source_dataset=maps[idx]['source_dataset'],cohort='old8' if idx in old_ids else 'new75',
                        raw_negative_loss=loss,weighted_loss=.05*loss,positive_loss=log['positive_loss']))
    save_csv('region_geometry.csv',geometry);save_csv('paired_visibility.csv',visibility)
    save_csv('exposures.csv',exposures);save_csv('actual_training_loss_contributions.csv',loss_records)
    loss_summary={}; exposure_summary={}
    for n in (8,83):
        rs=[r for r in loss_records if r['pool_size']==n]
        event=defaultdict(list)
        for r in rs:event[(r['seed'],r['step'])].append(r)
        loss_summary[n]=dict(negative_to_positive_loss_ratio=summary([sum(r['weighted_loss'] for r in v)/v[0]['positive_loss'] for v in event.values()]),
            by_domain={d:dict(total_weighted_loss=sum(r['weighted_loss'] for r in rs if r['source_dataset']==d),
                mean_raw_loss=float(np.mean([r['raw_negative_loss'] for r in rs if r['source_dataset']==d]))) for d in lib.DOMAINS})
        exposure_summary[n]={d:summary([r['exposures'] for r in exposures if r['pool_size']==n and r['source_dataset']==d]) for d in lib.DOMAINS}
    visibility_summary={}
    for label in ('old8','new75'):
        rs=[r for r in visibility if r['cohort']==label]
        denom=sum(r['alpha_support_mass_in_negative_region'] for r in rs)
        visibility_summary[label]=dict(paired_rows=len(rs),scheduled_positive_rows=sum(r['in_positive_schedule'] for r in rs),
            overlap_mass=denom,weak_pixel_fraction=sum(r['weak_difference_mass'] for r in rs)/max(denom,1e-12),
            weak_context_fraction=sum(r['weak_context_difference_mass'] for r in rs)/max(denom,1e-12),
            exact_same_full_inputs=sum(r['exact_same_resized_clean_and_degraded'] for r in rs))
    result=dict(exact_input_label_conflicts=exact_conflicts,geometry={label:{k:summary([r[k] for r in geometry if r['cohort']==label])
        for k in ('mass_256','max_negative_bce_coefficient_vs_positive_mean','soft_edge_mass_fraction','resize_mass_ratio')}
        for label in ('old8','new75')},exposures=exposure_summary,losses=loss_summary,visibility=visibility_summary)
    lib.write_json(OUT/'static_summary.json',result)
    return geometry,result


def grad(model,parameters,row,job,negative):
    x,y=exp.tensor_pair(row,job,negative)
    z=model(x).float();p=z.sigmoid()
    if negative:
        loss=((F.softplus(z)+.5*p)*y).sum()/y.sum()
    else:
        loss=F.binary_cross_entropy_with_logits(z,y)+(torch.abs(p-y)*(1+3*y)).mean()
        loss+=.1*(F.l1_loss(p[:,:,:,1:]-p[:,:,:,:-1],y[:,:,:,1:]-y[:,:,:,:-1])+F.l1_loss(p[:,:,1:,:]-p[:,:,:-1,:],y[:,:,1:,:]-y[:,:,:-1,:]))
    assert torch.isfinite(loss)
    vector=torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(loss,parameters)])
    return vector,float(loss.detach())


def gradients(rows,negatives,protocol):
    model,_=lib.load_model_state(lib.BASE_CHECKPOINT)
    for name,p in model.named_parameters():p.requires_grad_(name.startswith(lib.PREFIXES))
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.requires_grad_(False)
    model.cuda().float().eval()
    parameters=[p for p in model.parameters() if p.requires_grad]
    before={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
    rowmap={r['record_id']:r for r in rows};negmap={r['review_index']:r for r in negatives[83]}
    old_ids={r['review_index'] for r in negatives[8]}
    events=[];individual=[]
    for ji,job in enumerate(j for j in protocol['positive_jobs'] if j['step']%4==0):
        gp,pl=grad(model,parameters,rowmap[job['record_id']],job,False)
        pnorm=float(gp.norm()); cache={}
        for seed in cmp.SEEDS:
            for n in (8,83):
                batch=protocol['negative_schedules'][str(seed)][str(n)][ji]
                gn=torch.zeros_like(gp);domain_grad={d:torch.zeros_like(gp) for d in lib.DOMAINS}
                for idx in batch:
                    if idx not in cache:cache[idx]=grad(model,parameters,negmap[idx],job,True)
                    g,loss=cache[idx];domain=negmap[idx]['source_dataset'];weighted=g*.05
                    gn+=weighted;domain_grad[domain]+=weighted
                    norm=float(g.norm());dot=float(torch.dot(gp,g))
                    individual.append(dict(seed=seed,pool_size=n,step=job['step'],review_index=idx,source_dataset=domain,
                        cohort='old8' if idx in old_ids else 'new75',raw_loss=loss,raw_gradient_norm=norm,
                        cosine_with_positive=dot/max(pnorm*norm,1e-20),weighted_norm_ratio=.05*norm/max(pnorm,1e-20)))
                norm=float(gn.norm());dot=float(torch.dot(gp,gn))
                rec=dict(seed=seed,pool_size=n,step=job['step'],positive_domain=rowmap[job['record_id']]['source_dataset'],
                    positive_loss=pl,positive_norm=pnorm,weighted_negative_norm=norm,
                    negative_to_positive_norm_ratio=norm/max(pnorm,1e-20),cosine=dot/max(pnorm*norm,1e-20),
                    combined_dot_positive_ratio=1+dot/max(pnorm*pnorm,1e-20))
                for i,d in enumerate(lib.DOMAINS):
                    dg=domain_grad[d];dn=float(dg.norm())
                    rec[f'domain{i}_norm_ratio']=dn/max(pnorm,1e-20)
                    rec[f'domain{i}_cosine']=float(torch.dot(dg,gp))/max(dn*pnorm,1e-20)
                events.append(rec)
        del cache,gp,gn,domain_grad
        exp.guard()
        print(f'frozen gradient probe {ji+1}/30',flush=True)
    assert all(torch.equal(p.detach().cpu(),before[n]) for n,p in model.state_dict().items())
    save_csv('frozen_gradient_events.csv',events);save_csv('frozen_gradient_regions.csv',individual)
    result={}
    for n in (8,83):
        rs=[r for r in events if r['pool_size']==n]
        result[n]=dict(event_count=len(rs),opposing_fraction=float(np.mean([r['cosine']<0 for r in rs])),
            combined_opposes_positive_fraction=float(np.mean([r['combined_dot_positive_ratio']<0 for r in rs])),
            cosine=summary([r['cosine'] for r in rs]),norm_ratio=summary([r['negative_to_positive_norm_ratio'] for r in rs]),
            per_domain={d:dict(cosine=summary([r[f'domain{i}_cosine'] for r in rs]),norm_ratio=summary([r[f'domain{i}_norm_ratio'] for r in rs])) for i,d in enumerate(lib.DOMAINS)})
    region=[]
    for idx in negmap:
        rs=[r for r in individual if r['review_index']==idx and r['pool_size']==83]
        assert rs
        r=negmap[idx]
        region.append(dict(review_index=idx,source_id=r['source_id'],source_dataset=r['source_dataset'],
            cohort='old8' if idx in old_ids else 'new75',mean_raw_gradient_norm=float(np.mean([v['raw_gradient_norm'] for v in rs])),
            mean_cosine=float(np.mean([v['cosine_with_positive'] for v in rs])),mean_raw_loss=float(np.mean([v['raw_loss'] for v in rs])),
            probes=len(rs),clean_path=r['clean_path'],mask_path=r['mask_path']))
    save_csv('region_gradient_ranking.csv',sorted(region,key=lambda r:-r['mean_raw_gradient_norm']))
    lib.write_json(OUT/'gradient_summary.json',result)
    del model,parameters,before,g,weighted,dg
    lib.detector._load_model.cache_clear();gc.collect();torch.cuda.empty_cache()
    return result,region


def make_sheet(chosen):
    out=OUT/'review_sheets';out.mkdir()
    for start in range(0,len(chosen),3):
        batch=chosen[start:start+3]
        canvas=Image.new('RGB',(1040,548*len(batch)),'#eeeeea');draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(batch):
            with Image.open(ROOT/r['clean_path']) as im:im=im.convert('RGB')
            with Image.open(ROOT/r['mask_path']) as m:m=m.convert('L')
            overlay=Image.composite(Image.new('RGB',im.size,'red'),im,m.point(lambda x:110 if x else 0))
            draw.text((6,i*548+5),f'{r["review_index"]} {r["source_id"]} | original / candidate region',fill='black')
            for j,t in enumerate((im,overlay)):
                tile=ImageOps.contain(t,(508,510))
                canvas.paste(tile,(j*520+6+(508-tile.width)//2,i*548+30+(510-tile.height)//2))
        canvas.save(out/f'priority_{start//3+1:02d}.jpg',quality=95)
    lib.write_json(OUT/'priority_review.json',chosen)


def report(static,gradient,regions,runtime):
    lines=['# 复核负样本训练问题诊断','',
        '本轮只读取数据、既有训练记录，并在同一个冻结起始模型上计算梯度；没有优化器更新、没有生成新的训练图片或修改标注。','',
        '## 数据与实现核查','',
        f'83 个掩码均可读取、尺寸与原图一致、为二值且缩放后非空。实际参与训练的正图与负图，在 256 输入尺度下完全相同且标签冲突的记录数：{len(static["exact_input_label_conflicts"])}。',
        '几何增强对图片与掩码同步执行；反色只修改输入，透明度和区域位置不变。负监督只在掩码内计算，没有将掩码外像素当成零标签。读取上一轮协议和日志，逐项核对 120 步及每次 5 个负样本损失对应关系。','',
        '## 单张样本的训练次数','', '|样本池 / 来源|每张每轮最少次数|中位次数|最多次数|','|---|---:|---:|---:|']
    for n in (8,83):
        for d,s in static['exposures'][n].items():lines.append(f'|{n} / {d}|{s["min"]:.0f}|{s["median"]:.1f}|{s["max"]:.0f}|')
    lines += ['', '这是同总预算比较，控制了正样本步骤、负样本曝光总数与来源比例，但扩大样本池必然降低单图重复次数。不能把结果解释为“83 张已经充分训练，或新标注无效”。','',
        '## 掩码局部归一化','', '|区域来源|256 尺度掩码等效像素中位数|最少等效像素|单负样本 BCE 像素系数相对整图正 BCE：中位 / 最大|','|---|---:|---:|---:|']
    for c,g in static['geometry'].items():
        a=g['mass_256'];b=g['max_negative_bce_coefficient_vs_positive_mean']
        lines.append(f'|{c}|{a["median"]:.1f}|{a["min"]:.1f}|{b["median"]:.1f} / {b["max"]:.1f}|')
    lines += ['', '系数按 0.25 / 5 × mask / sum(mask) 对比整图 BCE 的 1/65536 计算，只代表 BCE 项的局部权重，不等于总参数梯度放大倍数。小掩码每图仍获得同样的总权重；需结合以下实际梯度判断。','',
        '## 既有训练损失与固定起点的梯度','', '|样本池|实际负/正损失比中位数|冻结探针负/正梯度范数比中位数|梯度余弦中位数|方向相反事件|合计梯度也反向事件|','|---|---:|---:|---:|---:|---:|']
    for n,g in gradient.items():
        lines.append(f'|{n}|{static["losses"][n]["negative_to_positive_loss_ratio"]["median"]:.3f}|{g["norm_ratio"]["median"]:.3f}|{g["cosine"]["median"]:.3f}|{g["opposing_fraction"]:.1%}|{g["combined_opposes_positive_fraction"]:.1%}|')
    lines += ['', '探针对上一轮 30 个加负监督的步骤、三种顺序、两个样本池，共 180 个组合逐项计算。所有探针都在同一起始参数上，没有重放训练轨迹，也没有 Adam 更新；方向相反说明局部优化目标存在竞争，不证明标签错误或因果解释。负样本本来就应抑制误检，不能将所有负余弦自动当成错误。','',
        '## 配对正图与负区域重叠','', '|区域来源|配对图数量|其中进入上一轮正样本序列的数量|alpha>0.1 重叠区域内灰度变化≤1 的比例|连同 3×3 邻域都≤1 的比例|','|---|---:|---:|---:|---:|']
    for c,v in static['visibility'].items():
        lines.append(f'|{c}|{v["paired_rows"]}|{v["scheduled_positive_rows"]}|{v["weak_pixel_fraction"]:.2%}|{v["weak_context_fraction"]:.2%}|')
    lines += ['', '负图是未叠加纹理的原图，正图是另一个输入；同一坐标在两张不同输入中标签不同，本身不是冲突。此处只筛查 256 灰度输入下视觉变化很小却具有较大 alpha 的区域，不能把低灰度差直接当错误真值，也不能把合成 alpha 等同于人眼可见破损强度。','',
        '## 优先复核候选','', '按固定起点下每张负区域的平均梯度范数排序，展示前六张，另取最小掩码的三个不同候选。这个排序用于查找影响较大的样本，不自动剔除任何训练数据。详见 priority_review.json 与 review_sheets。','',
        f'耗时 {runtime["seconds"]:.1f} 秒；峰值显存预留 {runtime["peak_gpu_reserved_GiB"]:.2f} GiB；没有模型更新或下载。']
    (OUT/'diagnosis_report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    started=time.perf_counter();assert not OUT.exists(),f'Preserve {OUT}'
    protocol=lib.read_json(RUN/'protocol.json')
    assert lib.sha256(RUN/'protocol.json')==(RUN/'protocol.sha256').read_text().strip()
    for p,h in protocol['dependencies'].items():assert lib.sha256(Path(p))==h,p
    assert lib.read_json(RUN/'status.json')['status']=='complete'
    deps=dict(protocol['dependencies'])
    for p in [Path(__file__),RUN/'protocol.json',*RUN.glob('train_*.json')]:deps[str(p)]=lib.sha256(p)
    OUT.mkdir(parents=True);lib.write_json(OUT/'input_sha256.json',deps)
    lib.write_json(OUT/'status.json',dict(status='running',stage='static'))
    rows=lib.read_csv(exp.LABELS);negatives={n:lib.read_csv(p) for n,p in cmp.LISTS.items()}
    torch.set_num_threads(4);cv2.setNumThreads(1)
    geometry,static=static_audit(rows,negatives,protocol)
    print(json.dumps(static,ensure_ascii=False),flush=True)
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats();exp.guard()
    lib.write_json(OUT/'status.json',dict(status='running',stage='frozen_gradients'))
    gradients_summary,regions=gradients(rows,negatives,protocol)
    chosen=sorted(regions,key=lambda r:-r['mean_raw_gradient_norm'])[:6]
    index={r['review_index']:r for r in regions}
    for r in sorted(geometry,key=lambda r:r['mass_256']):
        if r['review_index'] not in {v['review_index'] for v in chosen}:chosen.append(index[r['review_index']])
        if len(chosen)==9:break
    make_sheet(chosen)
    for p,h in deps.items():assert lib.sha256(Path(p))==h,p
    runtime=dict(seconds=time.perf_counter()-started,peak_gpu_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    report(static,gradients_summary,regions,runtime)
    lib.write_json(OUT/'audit.json',dict(inputs_unchanged=True,model_parameters_and_buffers_unchanged=True,
        optimizer_steps=0,downloads=0,real_test_used=False))
    lib.write_json(OUT/'status.json',dict(status='complete',runtime=runtime))
    print(json.dumps(gradients_summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        if OUT.exists():lib.write_json(OUT/'failure.json',dict(error=repr(e)))
        raise
