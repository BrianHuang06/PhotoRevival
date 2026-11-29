"""Verify full pipeline outputs and assemble comparison report."""
import re
import numpy as np
from pathlib import Path
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.evaluation.compare_detector_repair_cfg1_20261113 import OUT,ROOT,rgb,mask,measure

def main():
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');scores=read(OUT/'scorecard.json')
    assert read(OUT/'verification.json')['passed'] and read(OUT/'detection_reproduction.json')['passed']
    assert sha(ROOT/'scripts/evaluation/compare_detector_repair_cfg1_20261113.py')==p['script_sha256']
    assert sha(p['adapter_path'])==p['adapter_sha256']
    for path,digest in p['assets'].items():assert sha(path)==digest
    for arm,path in p['detector_configs'].items():
        assert sha(path)==p['detector_hashes'][arm];cfg=read(path);assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    inferred=0
    for r in p['cases']:
        inp=rgb(r['input'])
        for arm in ['old','new']:
            dest=OUT/r['id'];rec=read(dest/(arm+'.json'));det=read(dest/(arm+'_detection.json'));a=rgb(dest/(arm+'.png'));selected=mask(dest/(arm+'_mask.png'))
            assert sha(dest/(arm+'.png'))==rec['output_sha256'] and sha(dest/(arm+'_mask.png'))==rec['mask_sha256']==det['mask_sha256']
            assert rec['input_sha256']==sha(r['input']) and not det['metadata']['uses_annotations']
            assert rec['metrics']==measure(a,r) and np.array_equal(a[~selected],inp[~selected])
            assert max(rec['working_size'])==1024 and rec['actual_steps'] in [0,28]
            inferred+=int(rec['actual_steps']==28)
    for arm in ['input','old','new']:
        for key,value in s['means'][arm].items():assert abs(value-float(np.mean([q['metrics'][arm][key] for q in scores if q['metrics'][arm][key] is not None])))<1e-9
    m=s['means'];change=lambda a,b:100*(a/b-1) if b else None
    comparison={k:change(m['new'][k],m['old'][k]) for k in m['new']}
    write(OUT/'comparison_metrics.json',dict(new_vs_old_pct=comparison,new_vs_input_visible_pct=change(m['new']['visible_damage_mse'],m['input']['visible_damage_mse'])))
    text=['# 新旧检测器接同一修复模型：CFG1完整流程（2026-11-13）','','本轮使用同一版最新全素材SDXL Inpainting＋LoRA，只替换检测器：原hard010阈值0.1，对比保留细划痕候选的已冻结校准阈值0.9911851287。固定CFG=1、长边1024、强度0.95、30计划/28实际步、seed42、BF16 UNet与FP32 VAE。没有重新训练、自动调参或部署。','','固定六张历史素材诊断图（037、047、056、116、173、240）与八张既有实拍完整图；共28个输出。选择在推理前固定，结果不是全250素材验证，也不是盲测。素材图来自重复使用的开发照片来源，不能将六例当六个独立人群样本。','','全流程为原尺寸图片→新旧检测器各自重新自动检测→按长边1024保留比例并填充到兼容尺寸→SDXL修复→映回原图→仅自动掩膜内写回。未扩张掩膜，未用真值指导修复。28份新检测掩膜与上一轮检测结果逐像素一致；真值只用于结果评分。选区外不变由写回规则保证，不是模型学会保护的证据。','','## 六个素材样例的结果','','在同一套固定真值区域计算，避免用各模型自己的检测选区作分母而产生偏差。明显破损=maxRGB输入参考变化>=24的可信注入区域；全部有效破损采用既有>2标签；正常区域=可信且未注入。参考是近干净图，允许微小原有旧痕。','','| 指标（六例算术平均） | 破损输入 | 旧检测器＋修复 | 新检测器＋修复 | 新相对旧 |','|---|---:|---:|---:|---:|']
    for key,label in [('visible_damage_mse','明显破损MSE，越低越好'),('all_damage_mse','全部有效破损MSE，越低越好'),('normal_mae','可信未注入区域MAE，越低越好')]:
        delta=comparison[key];text.append(f"| {label} | {m['input'][key]:.4f} | {m['old'][key]:.4f} | {m['new'][key]:.4f} | {delta:+.2f}% |" if delta is not None else f"| {label} | {m['input'][key]:.4f} | {m['old'][key]:.4f} | {m['new'][key]:.4f} | 分母为0 |")
    text+=['','| 样例 | 输入明显MSE | 旧流程 | 新流程 | 新/旧变化 |','|---|---:|---:|---:|---:|']
    for r in scores:
        v={a:r['metrics'][a]['visible_damage_mse'] for a in ['input','old','new']};text.append(f"| {r['id']} | {v['input']:.2f} | {v['old']:.2f} | {v['new']:.2f} | {change(v['new'],v['old']):+.2f}% |")
    text+=['',f"明显破损误差改善：新流程优于旧流程{s['new_better_damage_than_old']}/6例。不能只凭均值较低就判定划痕完全修复；正常内容改动及新增伪影需视觉复核。",'','## 八张实拍与交付','','八张实拍没有近干净参考，因此不报告真实破损修复准确率。完整图和局部原像素对照均已保存；局部窗口按新旧自动掩膜并集最密集处确定，不根据修复好坏挑选。后续视觉结论记录在本报告末尾。','','[完整14例对照](../artifacts/evaluations/detector_repair_cfg1_20261113/index.html) · [逐例数值](../artifacts/evaluations/detector_repair_cfg1_20261113/scorecard.json) · [实验协议](../artifacts/evaluations/detector_repair_cfg1_20261113/protocol.json)','']
    report=ROOT/'docs/detector_repair_cfg1_20261113.md';report.write_text('\n'.join(text),encoding='utf-8')
    for link in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')):assert (report.parent/link).resolve().is_file()
    write(OUT/'delivery_verification.json',dict(passed=True,outputs_verified=28,fresh_inferences=inferred,all_input_and_model_hashes_verified=True,metrics_recomputed=True,working_long_side=1024,original_size_writeback_verified=True,report_sha256=sha(report)))
    print({'means':m,'new_vs_old_pct':comparison,'fresh_inferences':inferred})
if __name__=='__main__':main()
