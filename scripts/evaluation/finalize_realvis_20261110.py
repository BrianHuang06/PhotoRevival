from evaluate_realvis_20261110 import ROOT,OUT,read,write

review=dict(reviewer='assistant_visual',coverage='8 full-photo comparisons, not all60 manual review',
 conclusion='在固定检测器和旧整图256配置下，RealVisXL未优于原SDXL：正常区域误差增加3.48%，破损区域误差增加2.30%；保留对照，不替换现有模型。',
 observations={
 'D070':'右侧裂痕及左下长裂痕两者均残留，未见明确整体改善。',
 'D071':'穿过眉眼的裂痕及青色线段仍在，白色缺损仍残留。',
 'N134':'铆钉局部改变，两者整体接近，未见明确保护优势。',
 'N081':'右下字迹两者均被改变、模糊；RealVis减少部分彩色痕迹，但不等于字迹保留。',
 'D021':'两者弧形暗划痕减轻但仍不完整，未见明确全面改善。',
 'D038':'顶部大白色缺损仍在；原底模天空局部斑点更明显，但新底模也未修好白色缺损。',
 'D072':'两者仍有贯穿面部及衣物的裂痕残留，未完整修复。',
 'D075':'RealVis在中部天空出现明显竖向暗斑，原底模在此处更干净。'})
write(OUT/'visual_review.json',review)
write(OUT/'decision.json',dict(status='completed_not_promoted',reason=review['conclusion'],
    scope='Pretrained packages without LoRA at historical256 settings; not optimal-settings or post-training ranking',
    training_started=False,production_changed=False,model_retained_on_D=True))
p=ROOT/'docs/realvis_pretrained_20261110.md'
t=p.read_text(encoding='utf-8').replace('状态：下载和评测进行中，尚无质量结论。','状态：下载、84张推理、完整对比页及8张重点全图视觉检查均完成；未推广。')
t+='''

## 完成结果

下载全部通过官方LFS哈希校验。原SDXL的D070复跑与缓存逐像素相同，84张输入/掩膜、168份参考输出均核验。实际84张新推理耗时331.61秒，设备显存采样峰值5611MiB（约5.48GiB），未发生OOM。

| 底模 | 选区内正常MAE↓ | 选区内破损MSE↓ |
| --- | ---: | ---: |
| 原SDXL，不加载LoRA | 27.723 | 4100.979 |
| RealVisXL，不加载LoRA | 28.687 | 4195.310 |
| 原SDXL＋恢复rank4，额外参考 | 27.476 | 4247.787 |

主对照正常误差增加3.476%，破损误差增加2.300%。正常误差3/6来源改善，破损误差仅1/6来源改善；差异不作显著性或总体能力结论。记录分类型统计于by_damage_kind.json。

视觉复核8张全图：D070、D071、N134、N081、D021、D038、D072、D075。裂痕、白色缺损及字迹误伤仍存在；D038部分天空斑点减少，但D075新增天空竖向暗斑。没有显示出值得直接替换底模的整体收益。保留下载权重和结果，不自动训练或更改生产。

[完整对比页](../artifacts/evaluations/realvis_pretrained_20261110/index.html) · [视觉记录](../artifacts/evaluations/realvis_pretrained_20261110/visual_review.json) · [统计](../artifacts/evaluations/realvis_pretrained_20261110/summary.json)。
'''
p.write_text(t,encoding='utf-8')
p=ROOT/'docs/research_mainline.json';state=read(p)
state['latest_pretrained_comparison']=dict(status='completed_not_promoted',report='docs/realvis_pretrained_20261110.md',
    outputs=84,model='D:/PhotoRevivalData/models/RealVisXL_V4.0_inpainting',training_started=False,
    normal_error_change_percent=3.47648,damage_error_change_percent=2.30021)
write(p,state)
print(review['conclusion'])
