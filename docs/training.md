# 当前训练状态与历史训练指南

## 2026-11-11 当前分辨率约定

用户确认后续研究采用1024，训练与推理工作分辨率均按 `configs/sdxl_research_defaults.json` 约定；原版SDXL＋LoRA、固定hard010检测器和BF16训练要求不变。该文件是后续实验的配置依据，不是可直接启动的训练配方。各对照组必须使用相同工作尺度；512训练的旧LoRA用于1024推理时须标明跨分辨率测试。

已有v2配对资产为512，冻结的 `supervision_lora_trainer.py` 还使用512尺寸条件，因此不能只把配置数字改成1024就启动它。下一份训练协议需要同步准备图像、参考、全部角色掩膜与尺寸条件，优先从原始图片获取细节；放大512不等于新增原图细节。训练显存尚未验证，不允许失败后静默降回512。本次仅确认后续尺度，没有新训练、没有替换网页模型。历史配置与已完成评测保持原样。

依据：[流程排查](inpaint_flow_audit_20261111.md)。单例明显改善支持采用1024继续研究，不意味着所有破损类型已经解决。下文均为对应日期的历史说明。

## 2026-11-10最新状态

当前工作底模为原版SDXL Inpainting，固定检测器，新训练默认BF16；现有LoRA均未通过质量验收。完整交接见[主线最新总结](progress_summary_20261110.md)。

- [RealVisXL两组LoRA](realvis_lora_recipe_20261110.md)均完成2284样本/571来源、571次更新。改进配方相对原配方正常误差+3.16%、破损误差−1.52%，不推广；训练精度BF16，历史对齐推理FP16，两者不能混称。
- [大片缺损能力诊断](sdxl_fill_diagnostic_20261110.md)完成3张照片12次推理，没有训练。指定完整覆盖与高重建设置能填补部分缺损，仍有结构重绘和边缘问题；手绘掩膜只作诊断，不接入正式自动流程。
- 后续讨论方向是完整覆盖、自动检测、正常保护三类条件混合采样。它尚未实现或开训，混合比例、尺度、预算和验收门槛未冻结；不能直接把本段当作训练配置。
- 自动掩膜训练、正常保护项、原样样本和解码RGB重建损失已有历史实验，不重新包装为首次尝试。下一轮需说明相对已有实验的具体变化，并保留同配置未微调底模对照。

下文复现参数和历史命令保留追溯，不自动代表下一轮默认设置，也不授权新训练或覆盖端点。

**11月10日最新复现：** [旧256/rank4/BF16完整一轮与旧整图推理](sdxl_legacy_repro_20261110.md)已完成。旧开发集masked MSE538.97→537.77；自动掩码诊断相对rank8-native去痕误差−59.39%、正常误差+38.95%。它是已找回的研究对照基线，尚不能推广。权重保存在D盘独立目录；不自动重训、不覆盖旧端点。

## 2026-11-09主线纠正：diffusion＋LoRA

**上一轮执行结果（11月9日启动、11月10日完成）：** 已完成[512 / rank 8 / BF16 正式一轮训练与对照](sdxl_r8_full_20261109.md)：571个来源、1713对样本、429次更新，训练整卡峰值6.52GiB。固定检测器，完成[60张历史整图对照](../artifacts/evaluations/sdxl_r8_full_20261109/index.html)、24张自动掩码诊断和198对已知掩码验证。正式一轮训练完成，但固定4步主对照没有达到正常结构保护与去痕的平衡：自动掩码诊断相对基础SDXL正常选区MAE下降37.4%，命中破损MSE却上升77.2%；相对历史A，两项分别变差29.5%和176.5%。重点真实病例仍有划痕残留、正常纹理误伤和伪影，因此本轮不推广。 网页默认未替换。

实测配置在 `artifacts/evaluations/sdxl_bf16_memory_20261109/r4_256.json`、`r4_512.json`、`r8_512.json`，均指向D盘；对应输出目录已有端点，禁止直接覆盖。旧恢复配置仍指向缺权重的C盘目录，保留作初始预检历史，不能拿它启动新训练。下文“权重缺失”是恢复前的检查结果。

研究主线为固定检测器＋SDXL Inpainting＋LoRA。新入口 `scripts/training/train_diffusion_lora.py` 使用独立的 `diffusion_lora_trainer.py`，不调用Telea/A，不在权重缺失时切换模型。原 `lora_trainer.py` 和带日期的实验代码保留供历史追溯，不能原样当作新训练默认。

离线预检（本次已运行，正确报告缺少四组基础权重）：

```powershell
.venv/Scripts/python.exe -X utf8 scripts/training/train_diffusion_lora.py --config configs/diffusion_mainline_recovery_20261109.json --preflight --report artifacts/evaluations/diffusion_mainline_recovery_20261109/preflight.json
```

恢复配置只定义2步完整模型执行检查，不是新一轮质量实验或正式训练方案。它沿用旧LoRA参考的rank=4、alpha=4、q/k/v/out，采用现有aspect_pad_v1几何和BF16；不冒充旧FP16结果的逐位复现。恢复权重并更新base_model路径后，显式`--train`才会启动。正式训练需新配置和输出目录；独立来源隔离和真实照片回归要求不变。

BF16前向、FP32可训练LoRA参数/损失/Adam状态、FP32 VAE编码、不使用GradScaler；非有限梯度在更新前报错。fp16文件variant只是权重文件命名，加载后的主干dtype为BF16。训练摘要分别记录CUDA allocator allocated/reserved峰值，排除验证推理峰值；不等同于整个进程显存。

恢复前曾用随机初始化的小型UNet＋VAE验证真实2步训练、冻结主干不变、LoRA更新和保存，不能据此宣称完整SDXL已经跑通或只占少量显存。当时完整权重缺失，详见历史[主线恢复报告](diffusion_mainline_recovery_20261109.md)。该恢复步骤现已完成；历史小模型检查不能替代本轮完整SDXL记录，不默认加宽A。

## 历史A分支：2026-11-09 BF16设置

用户已明确要求后续训练统一使用BF16。A对照入口为 `scripts/training/train_A.py`，默认 `--precision bf16`。以下仅用于明确要求的A对照，不是主线训练命令（输出目录必须是新目录）：

```powershell
.venv/Scripts/python.exe -X utf8 scripts/training/train_A.py --output artifacts/evaluations/my_new_A_run --steps 1200
```

此入口使用已有完整流程输入及1:1损失配方；可显式指定新的manifest、初始权重和损失权重。它负责训练和保存端点，不自动评估修复质量或替换网页模型。

统一精度工具在 `src/photo_revival/training/precision.py`。卷积前向采用CUDA BF16 autocast；主参数、Adam状态、损失及其归约保持FP32；A的最终tanh、64/255残差合成和clamp保持FP32。不对整个模型调用`.bfloat16()`，不启用GradScaler。反向和更新放在autocast外。硬件不支持时明确报错，不静默降级。

新检测器训练和将来恢复使用的其他路线也必须遵循此默认策略；敏感算子可局部用FP32。`--precision fp32`仅用于明确记录的精度对照、历史复现或兼容例外。带日期的冻结脚本保留原精度，不能直接作为新实验默认入口，也不能改写旧协议后假装精确复现。BF16实验需与FP32历史结果区分，正式质量结论仍需同预算对照。

每次新运行记录precision、参数/损失精度、软硬件环境、输入/代码哈希。设置阶段完成2步新入口检查及BF16/FP32前向兼容核验；此前短测见 `artifacts/evaluations/bf16_smoke_20261109/result.json`。

随后按用户要求完成[BF16完整1200步训练与评测](bf16_A_full_20261109.md)：29个训练来源、219个图块，采样序列与FP32折中档一致；6个留出来源和60张历史整图已比较。相对FP32，正常误差+0.019%、命中破损误差−0.032%，重点真实案例未见明显退步。结果延续旧折中档，不是新的修复质量突破。端点在`artifacts/evaluations/bf16_A_full_20261109/head.pt`；生产权重与推理精度不变。

## 2026-11-07：固定检测器与A结构，比较输入与损失取舍

当前实际运行仍是hard010 → Telea → 原A，可选温和增强。最新候选未替换默认。先读[11月7日三档取舍](tradeoff_A_experiment_20261107.md)、[整图流程对照](fullflow_A_experiment_20261107.md)、[近期总结](progress_summary_20261106.md)、[11月5日A训练](structure_A_experiment_20261105.md)、[11月4日人脸损失](face_loss_experiment_20261104.md)。

| 轮次 | 准备 / 训练 / 评测入口（项目根目录相对路径） | 状态 |
|---|---|---|
| A三档损失取舍 | `scripts/training/tradeoff_A_20261107.py`，init/train/evaluate；`scripts/evaluation/report_tradeoff_A_20261107.py`，report/verify | 三档各1200次更新；有条件推荐1:1折中研究候选，默认未替换 |
| A整图流程输入 | `scripts/training/fullflow_A_20261107.py`，命令prepare/local/full/evaluate；`scripts/diagnostics/verify_fullflow_A_20261107.py`；`scripts/evaluation/report_fullflow_A_20261107.py` | 两组1200次更新，29训练来源、6历史留出、60张真实回归，未推广 |
| 人脸损失 | `scripts/data/build_face_loss_pairs_20261104.py`；`scripts/training/train_face_loss_20261104.py`；`scripts/evaluation/evaluate_face_loss_20261104.py` | 两组800步，未推广 |
| A正常结构保护 | `scripts/data/prepare_structure_A_20261105.py`；`scripts/training/train_structure_A_20261105.py`；`scripts/evaluation/evaluate_structure_A_20261105.py` | 两组1200次更新、各2400份采样，未推广 |

运行脚本前读相应`artifacts/evaluations/face_loss_20261104/`、`structure_A_20261105/`或`fullflow_A_20261107/`内的`protocol.json`、`manifest.json`、`decision.json`和`verification.json`。现有端点存在时脚本返回，不自动重训；新试验应另设目录并冻结新协议，不覆盖旧端点和来源分组。11月5日的`pretraining_coverage_revision`记录了挖掘后、训练前的采样调整，复现以冻结协议和实际`schedule.json`为准。

11月7日对照冻结的是检测器权重和阈值；图块/整图上下文产生的掩码可不同，这是本轮输入干预的一部分。评测阶段三种A共用同一完整流程和同一自动掩码。只监督共同原图的有效中心，训练目标始终是参照原图，不能把旧A的输出当成干净真值。该轮正常误差相对匹配图块组+1.0%、命中破损误差−3.2%，未达到共同门槛。

后续三档使用完全相同的整图流程输入和采样顺序，正常L1/破损MSE权重分别1.5/0.5、1/1、0.5/1.5，梯度项均0.1。用户明确允许一方适度退步，正常保护稍优先；不再要求两项同时提高。三档中1:1最接近取舍需求，但暗划痕退步13.7%超过暂定单类10%参考，故为有条件研究推荐，并非所有参考门槛通过。复现时同时读取`tradeoff_A_20261107/numeric_tolerance_amendment.json`：折中档参数与上一轮差2.98e-8，完成训练后过严的逐位相同检查中止；保留端点和日志，改按已记录浮点容差核验，没有追加训练或改变损失配方。

训练只更新A，自动检测器及推理掩码固定，A架构和64/255残差限制不变；正常结构权重图属于监督区域，不是人工破损掩码。保护项必须有有效像素和非零梯度，按完整采样窗口记录损失；同时核对破损残留，不能靠少改图冒充修复。

51张训练原图不等于726张独立照片；19张旧留出人脸与60张历史照片已反复查看，属于回归，不是新盲测。独立来源、合成变体和实际采样次数分别报告。没有干净参照的真实照片不能计算真实修复准确率。下载位置见[存储策略](download_storage.json)。

## 以下为历史SDXL / LoRA训练说明

下面记录早期扩散实验的数据格式、命令与检查，保留供研究追溯；不是当前网页依赖，也不是本轮A训练流程。旧权重可能已清理，不能据命令仍在就认为可直接复跑。

### 历史数据、训练小试验与统一评测

新局部修复试验使用 `scripts.training.train_lora --manifest ...`。当前 `texture_v3_512` 来自助手审核，默认仅允许有限步数 smoke；显式允许的较长运行仍属于探索性试验，不能当作人工金标准。已有 SwinIR、基础 SDXL、旧 v29 LoRA 与新 smoke LoRA 的单图记录；2 步优化只验证执行链路。

所有命令从项目根目录运行，使用已安装项目的 `.venv`。

## 2026-09-21：训练与推理输入统一

新建训练默认采用 `preprocessing_version=aspect_pad_v1`、`preprocessor=none`。图像先统一 EXIF 方向和 RGB，在同一几何下保持比例缩放、右侧/底部补边到 64 的倍数，像素归一化到 [-1,1]。不再把非正方形训练照片拉伸成正方形。横向翻转发生在补边之前。

三类掩码分开使用：

- **UNet 输入掩码**：二值支持区域按 nearest 缩至潜空间，与本地 Diffusers 原生推理一致。
- **损失监督与空间门控掩码**：单独最大池化，保留细划痕监督；不再直接作为 UNet 条件通道。完全补边的潜空间单元不参与损失，边界单元按有效内容面积加权。启用图像损失时先裁去补边。
- **最终写回掩码**：使用原图坐标下的支持区域；合成透明度没有作为修复权重混入统一处理。

文本 tokenizer、词表编号、文本编码器和 VAE 继续使用同一套本地 SDXL 组件，没有另建词表或修改数据集划分。每次前向的 SDXL 尺寸条件使用实际工作画布的高/宽，验证输出先去补边、还原尺寸并按原掩码写回，再与原尺寸目标比较；新版验证指标不能直接与旧版正方形、整图生成指标拼接。

每个新版 checkpoint 保存 `restoration_preprocessing.json`，记录规则和训练分辨率。`pipeline.run()`、恢复命令行及网页入口默认遵循模型设置；新版不自动经过旧的正方形 SwinIR 缓存。增强单独模式仍可使用 SwinIR。统一基准评测会把同一个训练分辨率用于基础模型和 LoRA 两组。

**这不要求训练 1024。** 可以继续使用 `--resolution 256`；新模型默认也在 256 推理。如需研究跨分辨率迁移，明确设置 `--target-size 1024 --allow-resolution-mismatch`。Python 接口对应 `allow_resolution_mismatch=True`。

旧 JSON 没有版本字段时，按 `legacy_square_maxpool_v0` 解释，维持旧训练行为。若要用旧配置参数新建统一实验，显式增加 `--preprocessing-version aspect_pad_v1 --preprocessor none` 并指定新的输出目录。旧 checkpoint 不会自动转换；跨处理版本的 `--resume-from` 会拒绝，须匹配旧版设置或重新开始新版训练。旧 SwinIR 缓存仅由 legacy 训练支持，避免把已拉伸的缓存误当作原始条件图。

已完成的冻结实验和权重保留。历史实验绑定的源码哈希会因代码升级不再匹配，不应修改历史协议来绕过检查；新实验应使用新的协议与输出目录。

CPU 验证结果见 [统一输入检查](../artifacts/evaluations/unified_inputs_verification_20260921/verification.json)。这些检查验证数据接口，不代表已经完成新版模型训练或证明修复效果提升。完整记录见 [变更说明](unified_inputs_20260921.md)。

## 从 MarkedImages 准备配对数据

```powershell
.\.venv\Scripts\python.exe -m scripts.data.prepare_marked_dataset `
  --expand-candidates --train-candidates 684 --validation-candidates 81 `
  --page-size 16
```

原包保持只读。适配输出位于 `data/work/markedimages_v1/`，保留全部原标签、source_id、split、内容组和来源信息；视觉颜色标签与 RGB 通道模式分开。去重后的候选拼图含 682 train＋81 validation，不选择 97 张 test。

逐图审核后填写 `reviews.csv`：

```text
 dataset_id,target_approved,reviewer,review_method,notes
```

`target_approved=1` 才允许合成，且 reviewer/review_method 必填；方法为 `assistant_visual` 或 `human_visual`。空白、拒绝或只是 `clean_near` 均不能自动通过。助手审核不等于人工真值；来源缺失也不会因视觉审核而补齐。

当前已生成的 `releases/texture_v3_512/` 可直接用于下面的配对校验与 smoke：

| 独立原图 | 退化版本 | 用途 |
|---|---:|---|
| 571 张 train | 1,713 对 | 优化与消融试验 |
| 66 张 validation | 198 对 | 独立早停与配对评测 |

每张三档，512×512 RGB 输入/目标、L PNG mask/alpha；mask 直接来自实际纹理合成 alpha，白色 255 为损坏。1,911 对已逐项验证，mask 覆盖 1.20%–18.00%、外部像素变化为 0，按种子可逐像素重现。退化来自本地 250 张 grunge 纹理的确定性裁剪、旋转与翻转，部分目标仍保留轻微历史痕迹、边框或文字，因此真实破损照片上的泛化仍需独立验证。

重新合成请使用新目录，已有 release 不覆盖：

```powershell
.\.venv\Scripts\python.exe -m scripts.data.generate_restoration_pairs `
  --output data/work/markedimages_v1/releases/texture_next_512 `
  --degradation-mode texture --variants-per-level 1 `
  --resolution 512 --fit crop --seed 20260906
```

可选 `--limit` 限制原图数量、`--split train|validation` 选择划分、`--fit crop|pad` 指定统一几何变换。同一内容组最多用一张目标。更多说明见 [数据准备文档](marked_dataset.md)。

## 严格训练 manifest

必须包含以下 11 列：

```text
sample_id,source_id,content_group,split,degraded_path,clean_path,mask_path,task_kind,seed,metadata_path,review_status
```

生成器的路径相对 manifest 所在目录；读取器也接受已存在的绝对文件路径。metadata_path 列必须存在，值可为空；有值时文件必须存在。读取器先验证**全部划分**，之后才交付训练数据：

- sample_id 非空且唯一；source_id/content_group 非空；split 仅为 train、validation、test。
- 当前训练任务仅接受 `local_restoration`；配对尺寸一致，外部 mask 与图像同尺寸，像素只含 0/255、非空且非全白。
- 原来源 ID、内容组、输入/目标文件 SHA-256 及解码 RGB 内容不能跨划分。近似重复依赖上游内容组标注，不把哈希去重称为完整近似去重。
- review_status 接受 `reviewed`、`approved`、`human_reviewed`、`human_approved`。`assistant_visual` 默认只允许 `--smoke`；用户明确要求进行较长的探索性训练时，必须显式使用 `--allow-assistant-visual`。运行记录会标记为 `assistant_visual_pilot`，不会把数据改写成人工审核，也不能据此宣称泛化或人工验证质量。

manifest 模式自动使用 `external` mask，不再用 BOPBTL 预测结果替换合成真值；不要同时指定 `--mask-mode full/bopbtl`。原划分保持不变，test 仅校验，不参与预处理、训练或早停；正式训练还要求非空 validation。

## 先校验，再做有限步数试验

只校验数据并保存准备配置，不开始优化：

```powershell
.\.venv\Scripts\python.exe -m scripts.training.train_lora --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --smoke --prepare-only --output-dir models/checkpoints/markedimages_texture
```

明确进行 2 个优化步：

```powershell
.\.venv\Scripts\python.exe -m scripts.training.train_lora --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --smoke --max-train-steps 2 --resolution 256 --preprocessor none --no-ema --output-dir models/checkpoints/markedimages_texture
```

第一阶段的“单 LoRA＋空间门控”使用 `--spatial-lora`。它只把 LoRA 增量作用于潜空间损伤掩膜，冻结的 SDXL 基础输出不被门控；交叉注意力的全局 K/V 更新会被排除。二值掩膜下采样使用最大池化，避免细划痕在低分辨率层消失：

```powershell
.\.venv\Scripts\python.exe -m scripts.training.train_lora --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --smoke --spatial-lora --max-train-steps 2 --resolution 256 --preprocessor none --lora-r 4 --lora-alpha 4 --no-ema --output-dir models/checkpoints/markedimages_spatial_stage1
```

局部修复的短对照实验应增加 `--mask-normalized-loss --mask-context-weight 0.05`。损失分别在潜空间破损像素和外侧一像素边界环内归一化，边界环只占 5%，避免正常区域数量压低划痕监督。普通 LoRA 对照再加 `--lora-targets q_out`，使它与空间 LoRA 都只训练 Q 和输出投影，秩、参数量及训练步数一致；空间 LoRA 自动使用同一目标集合。

空间 LoRA 的每个 checkpoint 会保存 `photo_revival_adapter.json`。评测与网页恢复流程据此自动启用相同门控；缺少该文件的历史 checkpoint 继续按普通 LoRA 加载。空间 LoRA 不接受全白训练 mask，因为这会退化为全图 LoRA。

`--smoke` 默认 2 步，允许 1–20 步；这里计数的是成功的 optimizer 更新，不是读入图片次数。未达到要求的更新数不会记录为成功。仅设置 `--max-train-steps` 不会允许 assistant_visual，也不把普通训练变成 smoke。

需要比较同一次训练轨迹的中间状态时，可使用 `--checkpoint-steps 150 300`；训练器会在对应 optimizer 更新完成后保存 `step150/`、`step300/`，最终状态仍保存在 `final/`。这些检查点共享同一学习率计划和样本顺序，适合判断继续训练是否仍带来验证收益。

明确授权的助手审核长训练试验示例：

```powershell
.\.venv\Scripts\python.exe -m scripts.training.train_lora --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --allow-assistant-visual --max-train-steps 150 --epochs 50 --resolution 256 --preprocessor none --lora-r 4 --lora-alpha 4 --learning-rate 2e-5 --gradient-accumulation 4 --warmup-steps 15 --no-ema --no-8bit-adam --gradient-checkpointing --eval-every 5 --save-every 2 --patience 4 --output-dir models/checkpoints/marked_texture_long_training/pilot_时间戳
```

当前 release 有 571 个独立训练来源和 66 个独立验证来源，已足以开展受控消融；由于目标仍是助手目视筛选且退化是合成纹理，较长运行仍应标记为探索性试验。

未提供 JSON 配置或显式覆盖时，smoke 默认分辨率 256、无 SwinIR 预处理、关闭 EMA；跳过模型质量评估，并写入新的 `smoke_时间_随机ID/` 子目录。配置、split_sample_ids、loss_log、最终权重和 training_summary 记录实际执行情况。summary 中的步数、溢出跳过数、有限损失与峰值显存用于判断优化是否跑通，不能证明修复有效。

**8GB 显存先小规模验证。** 从单图基准或 1–2 步、256 分辨率开始，保留梯度检查点；LPIPS/SSIM 图像损失默认 0，先保持关闭。模型加载也消耗系统提交内存，不能仅根据空闲显存判断可运行。若加载或优化失败，检查日志并保留失败记录，不把 partial 输出当完成。

新训练要求本地 SDXL Inpainting 基础模型和 CUDA。LoRA 训练的 9 通道顺序为噪声 latent、mask、被遮挡输入 latent。缓存键包含输入内容、参数及权重信息，避免错误复用旧条件图。

## 同一批样本比较方法

先用当前配对数据跑原输入与 SwinIR；基准对助手目标须显式设置 `--allow-assistant-visual`，这只允许探索性对比，不放开正式训练：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluation.benchmark_restoration --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --allow-assistant-visual --split validation --methods input,swinir --limit 1 --target-size 256
```

基础 SDXL 和现有 v29 LoRA 单图都已跑通。比较时仍须固定样本、seed 和 mask；下列命令可复现实验：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluation.benchmark_restoration --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --allow-assistant-visual --split validation --sample-ids clean_near_000219_medium --methods input,sdxl,lora --lora-path models/checkpoints/lora_inpainting_v29/epoch5 --limit 1 --target-size 256 --num-inference-steps 10 --seed 42
```

`sdxl` 不加载 LoRA，`lora` 明确使用给定目录。两者关闭 SwinIR 和第二次全图扩散，采用同一原尺寸 mask 与种子；配对样本使用合成外部 mask，真实图使用共享检测器预测 mask。`swinir` 方法则只做增强。这与网页 quick/fine 的完整流程不同，目的是分别比较各方法。

真实照片没有干净参考图：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluation.benchmark_restoration --real-dir MarkedImages --split validation --dataset-class damaged_obvious --methods input,swinir --limit 1 --target-size 256
```

此时 **PSNR/SSIM 为不可用（null）**，仅检查视觉对比、耗时和失败原因。图片级损坏标签及预测 mask 不足以计算真实分割 Dice/IoU。test 留待方案冻结后的独立评测，不用于来回调参。

默认每次写入新的 `artifacts/evaluations/benchmark_*`。输出包括 summary、per_image CSV/JSON、samples、PNG 预测和拼图；指定 `--output-dir` 时必须使用空目录。汇总同时保留失败数量，均值只统计成功项。配对指标包括全图 PSNR/SSIM、mask 内 MSE、mask 外 MAE；正常区域变化和遮挡区域恢复应一起看。

当前 SwinIR 单图实测已完成，但并非所有指标都改善；输入基准也必须保留。下方旧消融只使用了一个验证来源的三档退化，仍不能支持模型泛化结论；新 release 的 66 个验证来源应作为后续重跑基准。

### 2026-09-07：局部归一化损失短消融

使用 12 个训练对进行 30 个 optimizer 更新，普通 LoRA 与空间 LoRA 均为 rank/alpha 4、Q＋输出投影、学习率 2e-5、256 分辨率、相同 seed 和样本顺序。损失在破损区归一化，并加入权重 0.05 的一像素边界环。验证使用同一独立来源的轻/中/重三档和 seed 7/42/123，共 9 个配对试验：

| 方法 | 平均 PSNR | 平均 SSIM | 平均 mask 内 MSE | 相对基础 SDXL |
|---|---:|---:|---:|---|
| 基础 SDXL | 30.50688 | 0.9463615 | 1622.40 | — |
| 普通 LoRA | 30.53038 | 0.9464280 | 1613.70 | PSNR +0.02350，mask MSE -0.54% |
| 空间 LoRA | 30.52049 | 0.9464132 | 1617.37 | PSNR +0.01361，mask MSE -0.31% |

普通 LoRA 在 9/9 组 PSNR 上略高于基础模型，并在 8/9 组 PSNR 和 mask MSE 上优于空间 LoRA；空间 LoRA 在 8/9 组 PSNR 上略高于基础模型。差距很小且验证集只有 1 个独立内容来源，不能宣称质量提升或泛化。mask 外 MAE 为 0 还受到推理末端显式合成保护，不能单独证明空间门控有效。

本轮停止空间 LoRA 长训练。检查点在 `models/checkpoints/marked_local_maskloss_ablation/`，三 seed 汇总、逐样本数值和五栏图在 `artifacts/evaluations/maskloss_ablation_3seeds_qout_30_20260907/`。增加独立验证来源后再决定是否继续；当前优先保留结构更简单且数值略好的普通 LoRA 作为候选。

## 其他入口与检查

`scripts.training.train_swinir`、`train_controlnet_lora` 为独立实验路线；旧 LoRA 实验在 `scripts/training/legacy/`。不指定 manifest 的旧入口仍按同名文件配对并生成划分，只用于回溯旧基线，不承接新的标准数据流程。

JSON 配置可通过 `--config` 加载，显式命令行参数覆盖同名字段。`--resume-from` 加载已有 LoRA 参数，不应称为完整恢复 optimizer/scheduler 状态。新输出目录已有内容且未指定 resume 时会拒绝覆盖。

```powershell
.\.venv\Scripts\python.exe -m scripts.training.train_lora --help
.\.venv\Scripts\python.exe -m scripts.evaluation.benchmark_restoration --help
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 2026-09-08：LoRA 注意力容量消融

在 150 个 optimizer 更新、rank/alpha 4、学习率 2e-5、256 分辨率及同一局部归一化损失下，对比普通 LoRA 的两组目标层：Q＋输出投影，以及 Q/K/V＋输出投影。为避免模块数量改变初始化和 dropout 的随机数消耗，训练器会在适配器初始化后重置随机状态，按 epoch 使用局部洗牌器，并根据 epoch 与样本序号固定每个样本的增强、VAE、噪声和时间步随机性。修复前只跑了 5 步的 Q/K/V 结果已废弃，不进入统计。

训练成本如下：

| 目标层 | 可训练参数 | 权重大小 | 训练时间 | 峰值显存 | 最终 loss |
|---|---:|---:|---:|---:|---:|
| Q＋输出 | 2,662,400 | 10.24 MiB | 455.93 秒 | 5.41 GiB | 0.155932 |
| Q/K/V＋输出 | 5,806,080 | 22.32 MiB | 647.64 秒 | 5.46 GiB | 0.154024 |

固定验证集含 12 张独立来源、每张轻/中/重三档，并使用 seed 7/42/123，共 108 个成对试验：

| 方法 | 平均 PSNR | 平均 SSIM | 平均 mask 内 MSE | 相对基础 SDXL |
|---|---:|---:|---:|---|
| 基础 SDXL | 33.13925 | 0.927466 | 667.63 | — |
| Q＋输出 LoRA | 33.30345 | 0.928111 | 641.29 | PSNR +0.16420，mask MSE -3.94% |
| Q/K/V＋输出 LoRA | **33.43391** | **0.928591** | **621.71** | **PSNR +0.29465，mask MSE -6.88%** |

Q/K/V＋输出相对 Q＋输出再提高 0.13045 dB PSNR、0.000480 SSIM，mask 内 MSE 再降 3.05%；PSNR 和 mask MSE 在 89/108 个试验中胜出，按来源求均值后 12/12 张都胜出。以独立来源聚类重采样，PSNR 差值的 95% 区间为 +0.08901 至 +0.17594 dB。三个 seed 和三档严重程度的平均差值均为正，因此将 Q/K/V＋输出作为下一次较长训练候选，同时保留 Q＋输出作为效率基线。

五栏图显示改进主要是掩膜内残留纹理和异常色斑略少，肉眼差距仍小，重度损坏也没有完全恢复。结果只适用于当前合成纹理、助手审核目标和 12 个独立验证来源；完整报告、逐样本数值与 108 张对比图位于 `artifacts/evaluations/capacity_rngreset_qout_vs_qkvout_seeds7_42_123/`。

#### 未参与筛选来源的独立复验

随后排除上述 12 张原图，在 validation 剩余全部 54 张独立来源上复验；每张仍取轻/中/重三档，固定 seed 42，共 162 个成对试验，与筛选集来源重叠为 0。

| 方法 | 平均 PSNR | 平均 SSIM | 平均 mask 内 MSE | 相对基础 SDXL |
|---|---:|---:|---:|---|
| 基础 SDXL | 33.77630 | 0.930648 | 544.19 | — |
| Q＋输出 LoRA | 33.88762 | 0.931151 | 526.26 | PSNR +0.11132，mask MSE -3.30% |
| Q/K/V＋输出 LoRA | **33.96335** | **0.931556** | **514.77** | **PSNR +0.18705，mask MSE -5.41%** |

Q/K/V＋输出相对 Q＋输出提高 0.07573 dB PSNR、0.000405 SSIM，mask 内 MSE 再降 11.49（2.18%）。按独立来源聚类重采样，PSNR 差值的 95% 区间为 +0.05431 至 +0.09903 dB；它在 45/54 张来源均值和 122/162 个试验上赢得 PSNR 与 mask MSE，轻、中、重三档平均值也都改善。

本轮门槛要求 PSNR 区间下界大于 0、mask 内 MSE 改善、至少 60% 来源胜出，三项均通过。复验幅度小于筛选集的 +0.13045 dB，肉眼差距仍细微，但说明排序可以推广到未参与选择的 validation 来源。继续采用 Q/K/V＋输出作为较长训练候选，暂不增加多 LoRA 路由；真实破损照片泛化仍需无参考视觉评测或另建人工配对真值集。完整记录与 162 张对比图位于 `artifacts/evaluations/capacity_confirmation_qout_vs_qkvout_seed42/`。

### 2026-09-09：完整一轮训练与检查点选择

保持 rank/alpha 4、Q/K/V＋输出投影和其余配置不变，在一次 429 optimizer-step 训练中保存 step150、step300 和 final。旧 150 步模型的余弦学习率在第 150 步归零；新轨迹的 step150 尚未衰减结束，因此两者差距也检验了旧学习率计划是否过早结束。

固定 seed 42 的 12 来源开发集上，旧 150、新轨迹 150、300、429 步的 PSNR 分别为 33.59003、33.93156、34.05108、34.08995 dB。429 相对旧 150 提高 0.49992 dB；300→429 只提高 0.03887 dB，来源级 95% 区间为 -0.00744 至 +0.09420 dB，表明后段接近平台。

选出的 429 步模型在 seed 7/42/123 共 108 个配对试验中，相对旧 150 步提高 0.48638 dB PSNR、0.002289 SSIM，mask 内 MSE 降 10.96%；来源级 95% 区间为 +0.31376 至 +0.67267 dB。随后在另外 54 个来源、162 张确认样本上提高 0.32889 dB PSNR、0.002406 SSIM，mask 内 MSE 降 8.85%，来源级 95% 区间为 +0.23272 至 +0.43176 dB。

因此当前候选改为 `models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final`。300 步可作为后续快速消融的节省版本，但尚未单独经过 54 来源确认。当前优先级应转向真实破损照片盲评和伪影失败案例分析，而不是继续增加 rank。完整报告位于 `artifacts/evaluations/qkvout_training_length_confirmation_20260909/experiment_report.md`。
