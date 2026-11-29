# RealVisXL 预训练底模固定检测对照（2026-11-10）

状态：下载、84张推理、完整对比页及8张重点全图视觉检查均完成；未推广。

用户授权将 `OzzyGT/RealVisXL_V4.0_inpainting` 下载到 D 盘，沿用此前照片、检测器及推理配置，与原 SDXL 比较划痕去除和正常结构保护。本次不训练、不迁移旧 LoRA、不更改网页部署。

## 对照条件

- 新底模：`D:/PhotoRevivalData/models/RealVisXL_V4.0_inpainting`，官方仓库固定 revision `d96a5d31bda33a1295cac59cae975b5ac4875339`，文件约 6.46 GiB，权重按官方 LFS SHA256 校验。
- 原底模：`D:/PhotoRevivalData/models/sdxl-inpainting-0.1`。两边均不加载 LoRA；此前恢复的 rank4 仅作额外参考。
- 同一 60 张真实照片及 24 张自动检测掩膜配对诊断图（6 个来源 × 正常、亮划痕、暗划痕、白色缺损）。不使用人工补画掩膜。
- 固定 hard010 检测器，阈值 0.1，逐文件核验并复用原自动检测掩膜，不扩张。
- 原 `TwoStageRestorationPipeline.run`：整图等比例缩放、补边至 256，strength 0.4，计划10步/实际4步，CFG7.5，seed42，同一提示词，FP16推理，CPU组件卸载及VAE切片。关闭所有额外增强。
- 本次是推理。用户指定的新训练 BF16 默认不变；推理沿用明确要求复现的历史 FP16 配置。
- 核验调度器有效 timesteps/sigmas 一致；原结果核验代码、输入、掩膜、输出哈希，并重跑 D070 检查逐像素复现。

## 评价与交付

结果目录：`artifacts/evaluations/realvis_pretrained_20261110`。页面及三栏比较图展示整张照片；原尺寸输出、固定掩膜、旧 rank4 结果可以单独打开。

配对诊断分别报告检测选区内正常区域 MAE 和破损区域 MSE，先在来源内平均再按来源等权平均。真实照片无干净真值，不能把改动面积视作修复率。掩膜外像素相同由写回约束保证，不代表模型学会了保护正常结构。

结论仅适用于用户要求的历史整图256配置，不能外推为两个模型在各自最佳分辨率/配置下的全面排序；这些照片已反复查看，不属于盲测。

下载脚本：`scripts/diagnostics/download_realvis_inpainting_20261110.py`。普通传输曾中断，Xet接口曾返回416；改为官方源可续传短分段，所有临时数据也在D盘，最终只有通过完整SHA256校验的权重才用于推理。

评测入口：`scripts/evaluation/run_realvis_20261110.py`；冻结推理：`scripts/evaluation/evaluate_realvis_20261110.py`；报告：`scripts/evaluation/report_realvis_20261110.py`。历史冻结代码不修改。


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
