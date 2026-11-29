"""Photo-level paired bootstrap and Chinese reading of the fixed experiment."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/assistant_labels_controlled_20260920'
NAMES={'base':'原模型','positive_replay':'继续训练对照','reviewed_negative':'加入复核负样本'}
FAMILIES={'scratch_linear':'线状划痕','stain_smudge':'污渍/涂抹','abrasion_grain':'颗粒磨损','mixed_damage':'混合破损','low_signal_unclear':'不确定'}

def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))

def interval(records,reference,kind,metric,domain_macro=True):
    # First average each photograph's severities, then resample photographs.
    pools=defaultdict(lambda:defaultdict(list))
    ref={r.get('record_id',r['clean_path']):r for r in reference[kind]}
    for r in records[kind]:
        previous=ref[r.get('record_id',r['clean_path'])]
        if r[metric] is None or previous[metric] is None:continue
        pools[r['source_dataset']][r['clean_path']].append(r[metric]-previous[metric])
    domains=[np.array([np.mean(v) for v in sources.values()]) for sources in pools.values()]
    rng=np.random.default_rng(20260920)
    if not domain_macro:domains=[np.concatenate(domains)]
    boot=np.mean([a[rng.integers(0,len(a),(2000,len(a)))].mean(axis=1) for a in domains],axis=0)
    return dict(delta=float(np.mean([a.mean() for a in domains])),
                ci95=[float(v) for v in np.quantile(boot,[.025,.975])],
                independent_sources=sum(map(len,domains)),replicates=2000)

def main():
    assert read('status.json')['status']=='complete'
    summary=read('summary.json');s=summary['arms']
    records={a:read(f'records_{a}.json') for a in NAMES}
    effects={}
    for ref in ('base','positive_replay'):
        effects[ref]={
            'damage_macro_mse':interval(records['reviewed_negative'],records[ref],'paired','mse'),
            'damage_macro_pearson':interval(records['reviewed_negative'],records[ref],'paired','pearson'),
            'clean_coverage':interval(records['reviewed_negative'],records[ref],'clean','coverage',False),
        }
    (OUT/'paired_bootstrap.json').write_text(json.dumps(effects,indent=2),encoding='utf-8')
    b=s['base'];c=s['positive_replay'];n=s['reviewed_negative']
    change=lambda x,y:(x/y-1)*100
    lines=['','## 对实验结果的解释','',
        f'加入复核负样本相对原模型：验证干净覆盖变化 {change(n["clean_coverage"],b["clean_coverage"]):+.1f}%；破损透明度 MSE 变化 {change(n["macro_mean_mse"],b["macro_mean_mse"]):+.1f}%；相关系数变化 {n["macro_mean_pearson"]-b["macro_mean_pearson"]:+.4f}。',
        f'相对相同训练步数的继续训练对照：干净覆盖变化 {change(n["clean_coverage"],c["clean_coverage"]):+.1f}%；MSE 变化 {change(n["macro_mean_mse"],c["macro_mean_mse"]):+.1f}%。','',
        '|复核负样本组减去参照组|MSE 差值及照片级 95% 区间|干净覆盖差值及照片级 95% 区间|',
        '|---|---:|---:|']
    for ref,eff in effects.items():
        m=eff['damage_macro_mse'];v=eff['clean_coverage']
        lines.append(f'|{NAMES[ref]}|{m["delta"]:+.6f} [{m["ci95"][0]:+.6f}, {m["ci95"][1]:+.6f}]|{v["delta"]*100:+.3f} 个百分点 [{v["ci95"][0]*100:+.3f}, {v["ci95"][1]*100:+.3f}]|')
    lines+=['','区间按照片来源而非把三个退化等级当独立照片重采样；只反映现有验证照片抽样波动，不包含训练随机性，也不能消除多轮查看验证集带来的偏差。','',
            '## 两个数据来源分别看','',
            '|来源|组别|破损 MSE|相关系数|干净覆盖率|','|---|---|---:|---:|---:|']
    for domain in b['domains']:
        for arm in NAMES:
            d=s[arm]['domains'][domain]
            clean=[r['coverage'] for r in records[arm]['clean'] if r['source_dataset']==domain]
            lines.append(f'|{domain}|{NAMES[arm]}|{d["mean_mse"]:.6f}|{d["mean_pearson"]:.4f}|{np.mean(clean):.2%}|')
    lines+=['','两来源均参与训练和验证；v4 验证只有 5 个照片来源，并且类型只有混合与污渍类，因此不能用它单独确认纯划痕提升。','']
    scratch_b=b['by_family']['scratch_linear'];scratch_n=n['by_family']['scratch_linear']
    lines += ['## 不能忽略的代价','',
        f'划痕类区域召回从 {scratch_b["support_recall_0_1"]:.1%} 升到 {scratch_n["support_recall_0_1"]:.1%}，但精确率从 {scratch_b["precision_0_1"]:.1%} 降到 {scratch_n["precision_0_1"]:.1%}。',
        f'总体等权 MAE 从 {b["macro_mean_mae"]:.6f} 变为 {n["macro_mean_mae"]:.6f}，合成破损图中未加纹理区域的平均预测强度从 {b["macro_mean_background_mean"]:.6f} 变为 {n["macro_mean_background_mean"]:.6f}。干净图覆盖下降不能解释为所有场景的误检都下降。','']
    if summary['selection']['passed']:
        test=read('legacy_test.json')
        old=json.loads((ROOT/'artifacts/evaluations/combined_alpha_multiseed_20260919/result_seed2026091902.json').read_text(encoding='utf-8'))
        new_mse=float(np.mean([r['mse'] for r in test['paired']]))
        new_r=float(np.mean([r['pearson'] for r in test['paired']]))
        table=[('配对测试 MSE',old['paired_test']['mean_mse'],new_mse),
               ('配对测试相关系数',old['paired_test']['mean_pearson'],new_r),
               ('真实 clean_near 覆盖率',old['real_test']['clean_mean_coverage_gt_0_1'],test['clean_coverage']),
               ('真实图像弱标签 AUC',old['real_test']['weak_image_auc'],test['weak_auc'])]
        lines += ['## 固定模型后的测试复验','',
                  '|指标|原模型|复核负样本组|','|---|---:|---:|']
        for label,prior,value in table:lines.append(f'|{label}|{prior:.6f}|{value:.6f}|')
        lines += ['',f'配对测试 MSE 变化 {change(new_mse,old["paired_test"]["mean_mse"]):+.1f}%；真实近干净图覆盖变化 {change(test["clean_coverage"],old["real_test"]["clean_mean_coverage_gt_0_1"]):+.1f}%。测试集包含 15 对图（仅 5 个 v4 照片来源）和 223 张真实弱标签照片。该测试集历史上已被使用，本轮结果仅作复验，不能当作全新盲测。',
            '', '本轮保留新模型为候选，不替换产品默认模型。下一步应扩大经原图复核的正常结构区域，并用新增、未参与挑选的来源验证；同时检查破损图上精确率下降的原因，而不是继续在这 8 张图上加训练步数。','']
    if not summary['selection']['passed']:
        lines += ['本轮停止继续微调这 8 个负样本和搜索其权重。下一项值得做的是审计同一照片退化前后的检测响应：分别测量原图已有响应、加入纹理后的新增响应与真实透明度，区分“标注干净图残留破损”和“模型把场景纹理当破损”。这能定位监督目标是否互相矛盾，再决定是否扩大逐区域标注。','']
    path=OUT/'experiment_report.md'
    original=path.read_text(encoding='utf-8')
    assert '## 对实验结果的解释' not in original
    path.write_text(original+'\n'+'\n'.join(lines),encoding='utf-8')
    print(json.dumps(effects,indent=2))

if __name__=='__main__':main()
