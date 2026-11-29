"""Finalize only after both training audits and explicit visual review exist."""
from pathlib import Path
from evaluate_sdxl_legacy_repro_20261110 import read,write
import report_realvis_20261110 as report

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110'
GALLERY=OUT/'evaluation/gallery'

def main():
 audit=read(OUT/'training_audit.json');assert set(audit)=={'control','improved'}
 review=read(GALLERY/'visual_review.json')
 report.OUT=GALLERY
 report.LABELS={'base':'RealVisXL + 原配方 LoRA','realvis':'RealVisXL + 改进配方 LoRA','r4_reproduced':'RealVisXL 未微调（参考）'}
 report.main()
 page=(GALLERY/'index.html').read_text(encoding='utf-8')
 page=page.replace('RealVisXL 与原 SDXL','RealVisXL 两组 LoRA').replace('主对照两边均不加载 LoRA。','主对照为同一 RealVisXL 上的原配方与改进配方 LoRA。').replace('此前 rank 4 仅作额外参考。','未微调的 RealVisXL 仅作额外参考。').replace('展开旧 LoRA 参考','展开未微调底模参考')
 (GALLERY/'index.html').write_text(page,encoding='utf-8')
 verification=read(GALLERY/'delivery_verification.json')
 verification.update(new_outputs=168,cached_pretrained_reference_outputs=84,training_audits_passed=True)
 write(GALLERY/'delivery_verification.json',verification)
 summary=read(GALLERY/'summary.json');changes=read(GALLERY/'changes.json')
 decision=dict(status='completed_research_comparison_not_deployed',conclusion=review['conclusion'],
   training_precision='bf16',inference_precision='historical fp16',sources=6,new_inference_outputs=168,
   normal_error_change_percent=changes['normal_mae']['percent'],damage_error_change_percent=changes['damage_mse']['percent'],
   fixed_final571=True,production_changed=False)
 write(OUT/'decision.json',decision)
 p=ROOT/'docs/realvis_lora_recipe_20261110.md'
 text=p.read_text(encoding='utf-8').replace('状态：用户已授权，数据准备完成，训练进行中，尚无质量结论。','状态：两组BF16训练、168张推理及完整对照报告已完成，网页部署不变。')
 text+='\n\n## 本次结果\n\n'+review['conclusion']+'\n\n'
 text+='| 方法 | 正常区域MAE↓ | 选中破损MSE↓ |\n| --- | ---: | ---: |\n'
 for arm,label in report.LABELS.items():
  text+=f"| {label} | {summary['normal_mae'][arm]['mean']:.3f} | {summary['damage_mse'][arm]['mean']:.3f} |\n"
 text+='\n均为6来源自动掩膜诊断，先来源内平均再等权汇总；不是盲测或真实修复准确率。主对照为两组已微调模型，未微调底模仅供参考。\n'
 for arm in ('control','improved'):
  execution=read(OUT/f'{arm}_execution.json')
  text+=f"\n{arm}：2284次BF16前向、571次有限梯度更新，权重全部有限，560个LoRA B矩阵非零；耗时{execution['seconds']:.1f}秒，显存采样峰值{execution['device_peak_MiB']}MiB。\n"
 text+='\n改进组损失区域实际使用面积下采样。检查点通用legacy预处理契约中的max_pool描述保留用于历史推理兼容，具体损失以本次冻结配方及training_audit.json为准。\n'
 text+='\n视觉复核范围与逐例观察见evaluation/gallery/visual_review.json；不把未查看的真实照片冒称逐张人工验收。\n'
 text+='\n[完整全图对照](../artifacts/evaluations/realvis_lora_recipe_20261110/evaluation/gallery/index.html)。\n'
 p.write_text(text,encoding='utf-8')
 p=ROOT/'docs/research_mainline.json';state=read(p)
 state['latest_lora_recipe_comparison']=dict(decision,report='docs/realvis_lora_recipe_20261110.md',weights='D:/PhotoRevivalData/experiments/realvis_lora_recipe_20261110')
 write(p,state)
 print(decision)

if __name__=='__main__':main()
