"""Judge detection changes by matched restoration benefit and normal-content harm."""
import numpy as np
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.evaluation.compare_mixed_windows_repair_cfg1_20261114 import OUT,ROOT,rgb,mask,measure

def main():
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');scores=read(OUT/'scorecard.json')
    assert sha(ROOT/'scripts/evaluation/compare_mixed_windows_repair_cfg1_20261114.py')==p['script_sha256']
    assert sha(p['adapter_path'])==p['adapter_sha256']
    for path,h in p['assets'].items():assert sha(path)==h
    for arm,path in p['detector_configs'].items():
        assert sha(path)==p['detector_hashes'][arm];cfg=read(path);assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    parent={'old':ROOT/'artifacts/evaluations/detector_interleave_20261114','new':ROOT/'artifacts/evaluations/detector_mixed_windows_20261114'}
    rows=[];inferred=0
    for r in p['cases']:
        dest=OUT/r['id'];inp=rgb(r['input']);images={};masks={}
        for arm in ['old','new']:
            rec=read(dest/(arm+'.json'));det=read(dest/(arm+'_detection.json'));images[arm]=rgb(dest/(arm+'.png'));masks[arm]=mask(dest/(arm+'_mask.png'))
            assert rec['output_sha256']==sha(dest/(arm+'.png')) and rec['protocol_sha256']==sha(OUT/'protocol.json')
            assert rec['mask_sha256']==det['mask_sha256']==sha(dest/(arm+'_mask.png'))
            assert np.array_equal(masks[arm],mask(parent[arm]/r['id']/'new_calibrated.png'))
            assert np.array_equal(images[arm][~masks[arm]],inp[~masks[arm]])
            assert rec['metrics']==measure(images[arm],r) and not det['metadata']['uses_annotations']
            assert max(rec['working_size'])==1024 and rec['actual_steps'] in [0,28]
            inferred+=int(rec['actual_steps']==28 and not rec.get('reused',False))
        if r['group']!='materials':continue
        target=rgb(r['target']).astype('float64');vis=mask(r['mask']);normal=(~mask(r['alpha_support']))&mask(r['trusted_reference'])
        err={k:((a.astype('float64')-target)**2).sum(2) for k,a in dict(input=inp,**images).items()}
        regions={'new_only':vis&masks['new']&~masks['old'],'old_only':vis&masks['old']&~masks['new'],'both':vis&masks['old']&masks['new'],'neither':vis&~masks['old']&~masks['new']}
        benefit={k:dict(pixels=int(v.sum()),old_sse=float(err['old'][v].sum()),new_sse=float(err['new'][v].sum()),sse_reduction=float((err['old'][v]-err['new'][v]).sum())) for k,v in regions.items()}
        assert sum(v['pixels'] for v in benefit.values())==int(vis.sum())
        assert abs(sum(v['sse_reduction'] for v in benefit.values())-float((err['old'][vis]-err['new'][vis]).sum()))<1e-5
        rows.append(dict(id=r['id'],tone=r['tone'],detection={a:dict(visible_recall=float(masks[a][vis].mean()),normal_fpr=float(masks[a][normal].mean())) for a in masks},region_benefit=benefit,metrics={a:measure(im,r) for a,im in dict(input=inp,**images).items()}))
    change=lambda a,b:100*(a/b-1) if b else None
    groups={}
    for tone in ['all','light','dark']:
        group=[r for r in rows if tone=='all' or r['tone']==tone]
        groups[tone]={a:{k:float(np.mean([r['metrics'][a][k] for r in group])) for k in ['visible_damage_mse','all_damage_mse','normal_mae']} for a in ['input','old','new']}
    for a in ['input','old','new']:
        for k,v in groups['all'][a].items():assert abs(v-s['means'][a][k])<1e-9
    write(OUT/'repair_benefit_by_type.json',dict(groups=groups,cases=rows,interpretation='Positive regional SSE reduction means new pipeline better. New-only mask region does not establish all detection improvements translate to semantic repair; mask context also changes shared-region generation. Three cases per tone, no population inference.'))
    text=['# 以最终修复效果评估普通/难例混合（2026-11-14）','','比较上一轮穿插检测器与本轮普通/难例混合检测器，两者使用各自已经冻结的校准阈值。修复模型均为同一版全素材SDXL Inpainting＋LoRA，CFG1、长边1024、强度0.95、28实际步、seed42，BF16 UNet/FP32 VAE。无训练、调阈值或部署。','','固定6张既有素材诊断图（亮暗各3张）和8张实拍，28份新检测掩膜与各自上一轮掩膜逐像素一致，14个新推理输出及14个严格核验复用的上轮输出经哈希、重新计分及原尺寸掩膜外写回检查。已知素材/反复使用开发图片，非全250验证或独立盲测；实拍无人工GT。细线实拍只作视觉检查，不报告真实细线修复准确率。','','## 修复结果（同一固定区域计分，越低越好）','','| 分组 | 指标 | 上轮检测器＋修复 | 本轮检测器＋修复 | 变化 |','|---|---|---:|---:|---:|']
    for tone,g in groups.items():
        for k in ['visible_damage_mse','normal_mae']:
            text.append(f"| {tone} | {k} | {g['old'][k]:.4f} | {g['new'][k]:.4f} | {change(g['new'][k],g['old'][k]):+.2f}% |")
    text+=['','按图算术平均，三张亮色和三张暗色不是严格配对。近干净参考允许原有细小旧痕；正常区域指可信未注入区域。误差降低不等同于语义修复成功。','','## 检出增加是否带来实际修复收益','','| 案例 | 上轮覆盖 | 本轮覆盖 | 明显破损MSE变化 | 正常MAE变化 |','|---|---:|---:|---:|---:|']
    for r in rows:
        text.append(f"| {r['id']} | {r['detection']['old']['visible_recall']:.2%} | {r['detection']['new']['visible_recall']:.2%} | {change(r['metrics']['new']['visible_damage_mse'],r['metrics']['old']['visible_damage_mse']):+.2f}% | {change(r['metrics']['new']['normal_mae'],r['metrics']['old']['normal_mae']):+.2f}% |")
    text+=['','另存逐例区域分解：新检测器独有区域、旧检测器独有区域、共同检出、共同漏检分别计算修复后误差。区域SSE收益为正表示新流程更好；共同区域也可能因掩膜上下文不同而产生不同生成结果，不能把收益全部归因于新增像素数量。','','选区外不变由写回机制保证，不是学会保护正常内容的证据。全图/原像素局部对照及视觉结论见后文。','','[14例对照](../artifacts/evaluations/mixed_windows_repair_cfg1_20261114/index.html) · [分组及区域收益](../artifacts/evaluations/mixed_windows_repair_cfg1_20261114/repair_benefit_by_type.json) · [协议](../artifacts/evaluations/mixed_windows_repair_cfg1_20261114/protocol.json)','']
    (ROOT/'docs/mixed_windows_repair_cfg1_20261114.md').write_text('\n'.join(text),encoding='utf-8')
    write(OUT/'delivery_verification.json',dict(passed=True,outputs_verified=28,fresh_inferences=inferred,reused_outputs=14,fresh_detections=28,masks_reproduce_previous=28,metrics_recomputed=True,input_and_model_hashes_verified=True,regional_error_decomposition_verified=True))
    print(dict(groups=groups,fresh_inferences=inferred),flush=True)
if __name__=='__main__':main()
