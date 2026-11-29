# 完整SDXL BF16训练显存实测（2026-11-09）

基础权重恢复到 `D:\PhotoRevivalData\models\sdxl-inpainting-0.1`，固定官方版本 `115134f363124c53c7d878647567d04daf26e41e`，6.46 GiB。四组权重通过官方SHA256校验。旧LoRA端点缺失，本次重新初始化LoRA，不称续训。

完整预训练SDXL Inpainting；冻结主干，只训练q/k/v/out LoRA，alpha/r=1；BF16前向，LoRA参数/AdamW状态/损失FP32，VAE编码FP32。microbatch=1、累积4、梯度检查点开启、EMA关闭。固定提示词在CPU编码一次；检测器不参与训练。

| 运行 | 分辨率 | rank | 更新数 | 可训练参数 | 分配峰值 MiB | 保留峰值 MiB | 整卡采样峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| r4_256 | 256 | 4 | 10 | 5,806,080 | 5587.0 | 5890.0 | 6019 |
| r4_512 | 512 | 4 | 6 | 5,806,080 | 6076.0 | 6446.0 | 6575 |
| r8_512 | 512 | 8 | 6 | 11,612,160 | 6164.6 | 6544.0 | 6673 |

这是真实完整模型的训练执行测量，不是推理，也不是此前小型A的训练。已核对BF16输出、FP32损失、有限梯度、更新次数及保存后非零LoRA B参数。短测不代表修复质量改善或长训已完成。

## 升秩结论

512分辨率、rank 8、BF16、microbatch 1、梯度累积4、梯度检查点；已实测完成6次更新。后续质量实验与rank 4同预算比较；更高秩、更多损失和长训稳定性未验证。

allocated/reserved是训练期间PyTorch分配器峰值；整卡数字来自nvidia-smi采样，包含系统和其他程序，也包含加载/保存阶段，可能漏过短暂峰值。各阶段记录为累计峰值。开启同步测量会影响速度，不用此处耗时作为吞吐基准。

CUDA mem_get_info报告的可用预算与“整卡容量减nvidia-smi占用”并不相同，尤其Windows WDDM下不能把两者混用。逐步可用预算见results.json和训练trace；不要按整卡占用差额推断还能任意增大batch或增加图像域损失。

本次沿用旧配对数据，1911对/637来源，助手视觉审核标签保留；已做清单完整校验。真实照片回归、保护/去痕平衡和正式更高秩训练仍需后续独立评价。

来源：[官方SDXL Inpainting模型](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1)。详细证据见同目录results.json，各运行的protocol.json、execution.json、console.log，以及D盘对应输出中的training_memory.jsonl和适配器。
