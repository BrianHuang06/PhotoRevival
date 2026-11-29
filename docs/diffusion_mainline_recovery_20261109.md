# diffusion＋LoRA 主线恢复（2026-11-09）

**同日后续已完成：** 基础权重已恢复到D盘并通过SHA256核验，完整SDXL BF16训练短测已在256/rank4、512/rank4、512/rank8跑通。最新资源结论见[显存实测](sdxl_bf16_memory_20261109.md)。下文是恢复初期快照；“权重缺失、完整模型尚未跑通”已被此次执行更新。旧LoRA未恢复，新增端点均从基础模型重新初始化。

用户明确纠正并要求重新回归 diffusion＋LoRA。项目以 **固定检测器＋SDXL Inpainting＋LoRA** 为研究主线，目标仍是轻中度划痕修复、正常结构保护和成本控制；正常保护稍优先，允许合理取舍，但不能用基本不修复来换取少误伤。未经用户明确同意，不再把修复器替换成另一个模型方法。

## 当前恢复到哪一步

- 已恢复独立入口 `scripts/training/train_diffusion_lora.py`、配置 `configs/diffusion_mainline_recovery_20261109.json` 和 BF16 训练实现 `src/photo_revival/training/diffusion_lora_trainer.py`。
- 原 FP16 `lora_trainer.py` 未修改。新实现从它明确派生，文件头记录原文件哈希，沿用SDXL 9通道输入、扩散噪声监督、PEFT LoRA及掩码角色，不引入Telea/A。
- 已通过3项检查：缺权重拒绝就绪；fp16文件variant与BF16计算精度分离；随机小型UNet＋VAE真实2步训练，只更新LoRA、冻结主干不变并保存适配器。这是代码执行验证，不是完整SDXL训练、质量验证或容量测量。
- 完整SDXL尚不能加载。预检明确列出UNet、VAE、两个文本编码器的权重缺失；不会降级到A。此次没有下载或启动完整SDXL训练。
- 网页仍运行检测器→Telea→A，可选温和增强。没有把未验证的扩散入口接入网页，也没有把网页状态称为主线恢复完成。

## 原有资产检查

原基础模型目录 `models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1` 仍有model_index、UNet 9通道配置、tokenizer等元数据，总计约3.18MB，未找到safetensors权重。已检查的C盘Hugging Face缓存仅82字节，D盘对应缓存无文件；D盘模型存储中未发现其他model_index.json。此结论限于已检查的项目和缓存位置，不表示检查了整个硬盘或外部备份。

旧LoRA参考 `models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/` 的训练配置和adapter_config仍在，adapter_model权重已不在。配置是rank=4、alpha=4、q/k/v/out、256分辨率、429次更新。它是可核实的旧参考，不宣称是全局最优；不能只凭配置续训旧权重，重新训练也不等于找回旧端点。

旧配对清单 `data/work/markedimages_v1/releases/texture_v3_512/manifest.csv` 有1911行：训练1713对/571来源，验证198对/66来源；clean/degraded/mask路径均存在。所有行标为assistant_visual，不冒称人工审核。此次仅做清单与文件存在检查，正式使用前仍通过原manifest完整图像、哈希和来源隔离校验。历史反复查看的照片继续作为回归，不是新的盲测。

新权重下载按 `docs/download_storage.json` 默认放 `D:/PhotoRevivalData/models`，不自动重新堆到C盘。恢复配置目前指向原目录以显示真实缺失状态，权重恢复后必须明确更新路径。无需恢复旧SwinIR或其他已舍弃模型。

## 训练与评估边界

1. 先恢复同一SDXL Inpainting基础权重；若无旧LoRA备份，明确按“从基础模型重新初始化LoRA”记录，不称断点续训。
2. 先以小秩完成完整模型执行检查，记录真正训练时的allocated/reserved峰值，再确定能否在8GB显存下升秩。当前配置只是2步执行检查，不是完整训练承诺或已经选定的质量实验。
3. 后续比较固定检测器及自动掩码，比较基础扩散模型、LoRA修复和历史Telea＋A对照，整图展示正常结构误伤与划痕残留。训练GT掩码、生成掩码、写回掩码分开，不把检测输出当干净真值。
4. 升秩时明确rank与alpha/r缩放关系，固定数据、步数、种子及评价照片，不同时更改多个因素。旧A的三档损失比例不能直接当作LoRA最佳比例。

最近A实验确实发生了训练，但并非diffusion＋LoRA训练。A的约26.8万参数、约504MiB短测峰值、BF16速度和修复取舍均不能用于判断扩散主线的参数量、显存、瓶颈或效果。

## 可核对的入口

- `AGENTS.md`：今后工作的主线约束。
- `docs/research_mainline.json`：主线、部署、阻塞与完成范围。
- `docs/restoration_current_focus.json`：保留历史实验，最新方向指向本报告。
- `artifacts/evaluations/diffusion_mainline_recovery_20261109/preflight.json`：本次离线预检。
- `tests/test_diffusion_mainline.py`：执行检查；小模型结果不用于对外报告修复或显存效果。
