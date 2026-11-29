# 尘拂光回（PhotoRevival）

## 当前进展（2026-11-28）

[11 月工作总览与当前模型取舍](docs/progress_summary_20261128.md) 汇总了监督与标注、自动检测、修复方法、系统消融和真实照片评测。最近两项训练分别尝试让检测器区分同一局部的划痕与正常线条、让修复 LoRA 利用划痕内残留亮度。两者均在部分亮痕上改善，暗痕或正常内容仍有退步，研究流程继续使用原融合检测器和全素材 LoRA。[配对线条监督](docs/paired_lines_fusion_20261125.md) · [掩膜内亮度线索](docs/masked_observation_20261127.md)

冻结模型后在 28 张新增馆藏实拍上做了匿名配对评测。完整方法综合改善 6 张、持平 19 张、退步 3 张；8 张预选划痕或折裂中，只有 1 张去损优于基线。另按同样两条流程重新汇总了原素材、细痕与正常对照的逐图退步数。[新实拍泛化与回归报告](docs/fresh_real_20261125.md)

以 SegFormer＋SDXL＋LoRA 为基线，已完成三种检测配置与五种修复配置的交叉消融。完整方法在原素材 250 例的破损误差降低 32.2%，扩展细痕 96 例平均降低 12.4%，后者的来源区间跨零。[整套方法消融](docs/system_ablation_20261124.md)

研究流程已跑通自动检测、SDXL＋LoRA 修复和局部反演。原素材 250 例上，固定原融合检测器，局部平滑选择把可见破损区均方误差从单独 SDXL 的 683.24 降到 593.70。最近加入 22 个难例重训检测融合模块，部分真实裂缝少漏，但 D038 的宽白带仍基本漏掉，旧细线对照的修复退步。该版本保留作研究对照。网页默认仍使用 hard010 检测器 → Telea → A。

11 月 21 日完成修复消融。原素材 19 个评估来源上，选择器优于在另外 10 个来源上校准的固定混合比例；扩展细痕上，两种自动掩膜均以连通区均值优于原局部平滑。

[项目工作总结与模型取舍](docs/progress_summary_20261121.md) · [修复权重消融](docs/selector_location_ablation_20261121.md) · [完整修复方法对照](artifacts/evaluations/integrated_repair_20261118/index.html) · [22 个难例重训后的 420 组修复对照](artifacts/evaluations/hard22_fusion_20261119/index.html)

## 11 月 10–12 日训练与流程排查记录

**250份素材重训与评测完成：** 全部250份素材均在两遍训练中获得非空修补监督。250项已知素材／新照片评测中，0/250项同时改善输入并不劣于旧模型；平均明显区域MSE相对输入+256.66%，相对旧模型+250.12%。 [逐素材对比](artifacts/evaluations/all_textures1024_20261112/index.html) · [报告](docs/all_textures1024_20261112.md)。

**仅明显破损区域修复完成：** 本次仅修明显区域：同一明显破损区域MSE相对输入变化-32.49%，相对上轮全部alpha选区变化-21.57%。排除微弱纹理后获得明确的部分修复改善，说明旧的全alpha掩膜会拖累效果；当前模型能减轻部分明显细痕和磨损，但尚不能稳定还原细节，仍有选区内新生黑白颗粒、条带和结构改写，未达到整体修复验收。 [实际掩膜与结果](artifacts/evaluations/visible_damage1024_20261111/index.html) · [报告](docs/visible_damage1024_20261111.md)。

**精确完整掩膜诊断完成：** 87张破损输入已完成精确完整掩膜修复。全部破损MSE相对输入变化+208.28%，相对自动选区结果变化+205.33%。抽查仍有明显斑块、颗粒和内容改写；当前LoRA及这组推理参数不能稳定修好这批纹理破损，失败不能只归因于检测器漏检。 [四列对照与掩膜](artifacts/evaluations/texture_fullmask1024_exact_20261111/index.html) · [报告](docs/texture_fullmask1024_20261111.md)。

**原素材输入重新修复完成：** 全部116份修复输出及指标重算已完成。合成破损覆盖率：自动选区合计命中2.57%，每例覆盖中位数1.00%。相对修复前，全部破损MSE变化+0.97%，命中破损MSE变化+6.65%。大量破损没有进入修复；抽查还发现选区内残痕、新增白痕及正常内容误改，不能称为已经修好。 [全部结果](artifacts/evaluations/texture_restore1024_20261111/index.html) · [报告](docs/texture_restore1024_20261111.md)。

**原素材验证输入已重建：** 按用户要求，29来源／116组开发输入改用原Resource Boy纹理，保留自然不规则形状与连续透明度；固定检测器及全部数据核验完成，尚未重跑修复模型。此前规则划痕分数仅作诊断，不移用到新输入。[查看新输入和素材](artifacts/data/texture_validation_20261111/index.html) · [说明](docs/texture_validation_20261111.md)。

**1024重训及推理测试已完成：** 568张原始照片＋原纹理素材，2272样本／568次更新；修正版三模型共372份输出已核验。新模型相比旧LoRA全部破损误差-24.94%，选中正常误差+7.37%。细痕有所改善，但宽缺口及正常内容误修仍在，未通过验收，网页未替换。[完整对照](artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/index.html) · [结果包](artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/restored_photos.zip) · [报告](docs/sdxl_train1024_20261111.md)。

**真实素材完整流程已完成：** 8张真实整图重新运行hard010检测器，再由原版SDXL＋现有混合LoRA按长边1024修复，保存原尺寸结果。全部使用自动掩膜，无新训练；仍有裂痕残留、白色缺损失败和字迹误改，未推广。[完整流程对照](artifacts/evaluations/real_end_to_end_1024_20261111/index.html) · [下载结果包](artifacts/evaluations/real_end_to_end_1024_20261111/restored_photos.zip) · [报告](docs/real_end_to_end_1024_20261111.md)。

**1024重新推理已完成：** 6组配对图、基础SDXL/旧混合LoRA、4种设置，共48次新推理。高强度完整诊断选区下亮暗细痕明显改善，低强度可能退步，散点与白色缺损仍未修好。旧LoRA依然是512训练，未开新训练、未替换生产模型。[结果报告](docs/repair_1024_rerun_20261111.md) · [全部新旧对照](artifacts/evaluations/repair_1024_rerun_20261111/index.html)。

**当前研究约定：** 用户已确认后续采用1024工作分辨率，固定原版SDXL＋LoRA与hard010检测器。见[研究默认配置](configs/sdxl_research_defaults.json)及[训练说明](docs/training.md)。旧512实验保留，新1024监督训练已完成数据与尺寸条件对齐并完成上述一轮测试；网页未替换。

**2026-11-11 流程排查完成：** 9次推理控制＋3张VAE重建，未发现掩膜反向、归一化或重复缩放错误。细痕案例改用1024后破损误差下降78.92%，外观明显改善；散点伪影在官方FP16流程中仍存在，连通大框会重画结构。此前失败结论应限定于具体512设置。没有新训练或生产替换。[流程排查报告](docs/inpaint_flow_audit_20261111.md) · [对照图](artifacts/evaluations/inpaint_flow_audit_20261111/index.html)。

**2026-11-11 修补能力诊断：** 6组配对图完成48次推理；排除自动选区漏检后，现有SDXL及混合LoRA仍有明显块状伪影、残痕和结构改写，部分MSE下降不代表修好。同时确认训练与验证的自动破损覆盖率存在显著差异。本轮没有新训练，尚未做少样本充分拟合试验。[诊断报告](docs/repair_capacity_20261111.md) · [逐图对照](artifacts/evaluations/repair_capacity_20261111/index.html)。

**2026-11-11 训练配方验证完成：** 固定原版SDXL＋LoRA及检测器，两组各568来源/142次更新，完成372张对照输出与独立核验。混合条件相对自动对照，正常误差下降0.95%，选中破损误差上升0.56%；相对基础SDXL破损误差上升3.30%。本轮未通过验收，保留研究权重，网页未替换。[实验报告](docs/sdxl_supervision_recipe_20261111.md) · [完整对照图](artifacts/evaluations/sdxl_supervision_recipe_20261111/index.html)。

**2026-11-10 数据整理 v2：** 方法固定为固定检测器 → 原版SDXL Inpainting＋LoRA。按用户“正常观看没有明显破损即可”的标准，全量复核571张参考图，保留568张、形成2272组配对样本；37张保留可用区域，3张隔离。另提供完整覆盖条件，使490组自动选区没有有效修补监督的样本可用于覆盖训练。开发验证保持29来源/116组，另61来源本次保留。[数据、使用约定与核验报告](docs/sdxl_supervision_v2_20261110.md)。不是全新盲测；本次未开训。

本地老照片修复项目：React 前端、Flask API。**2026-11-09 用户纠正后，研究主线恢复为 SDXL Inpainting diffusion＋LoRA，固定检测器，正常结构保护稍优先，同时守住划痕去除能力。** Telea＋A 仅作历史对照，不能用其训练结果或显存数字代表扩散模型。

**此前说明（11月10日）：** [SDXL主线进展、结论与待验证方案](docs/progress_summary_20261110.md)记录当时状态。当前以原版SDXL Inpainting为工作基线；RealVisXL底模及两组LoRA对照未体现切换收益。改进LoRA相对原配方正常误差增加3.16%、破损误差下降1.52%，未达到保护优先目标。随后完成3张照片、12次大片缺损诊断：补充指定覆盖并提高重建强度能填补部分缺损，仍有接缝和结构重绘；手绘诊断掩膜不算检测器成果。当时提议的混合条件训练已于11月11日完成上述首轮验证；网页未替换。

[RealVisXL完整LoRA对照](artifacts/evaluations/realvis_lora_recipe_20261110/evaluation/gallery/index.html) · [大片缺损完整对照与掩膜](artifacts/evaluations/sdxl_fill_diagnostic_20261110/index.html) · [机器可读研究状态](docs/research_mainline.json)。

**此前完成（11月10日）：** [旧256/rank4训练与整图推理复现](docs/sdxl_legacy_repro_20261110.md)已完成，仍采用BF16训练。旧已知掩码开发集MSE538.97复现为537.77，基本找回原扩散基线；但自动掩码诊断相对上一轮去痕误差−59.39%、正常误差+38.95%，仍未达到结构保护优先的平衡。保留作研究对照，网页不替换。[查看60张真实整图及配对验证](artifacts/evaluations/sdxl_legacy_repro_20261110/index.html)。

已完成[512 / rank 8 / BF16 正式一轮训练与对照](docs/sdxl_r8_full_20261109.md)：571个来源、1713对样本、429次更新，训练整卡峰值6.52GiB。固定检测器，完成[60张历史整图对照](artifacts/evaluations/sdxl_r8_full_20261109/index.html)、24张自动掩码诊断和198对已知掩码验证。正式一轮训练完成，但固定4步主对照没有达到正常结构保护与去痕的平衡：自动掩码诊断相对基础SDXL正常选区MAE下降37.4%，命中破损MSE却上升77.2%；相对历史A，两项分别变差29.5%和176.5%。重点真实病例仍有划痕残留、正常纹理误伤和伪影，因此本轮不推广。 网页默认未替换。

基础权重仍位于D盘；此前[显存短测](docs/sdxl_bf16_memory_20261109.md)保留供追溯，正式训练使用重新初始化的LoRA。

主线入口为 `scripts/training/train_diffusion_lora.py`，默认BF16。先前[恢复检查](docs/diffusion_mainline_recovery_20261109.md)保留作历史快照。网页暂时仍运行检测器→Telea→A，尚未切换到新LoRA；部署事实不等于研究主线。11月3日清理历史见 `docs/current_retained_scheme.json`。

## 历史 A 分支进展（截至2026-11-09，不代表 diffusion＋LoRA）

2026-11-09早先训练设置更新：A分支采用**BF16混合精度**，对照入口为 `scripts/training/train_A.py`。见[训练精度与用法](docs/training.md)。这些训练仅更新小型A，不是扩散模型或LoRA训练；下列“完整1200步”也仅指A。

已完成[BF16完整1200步训练](docs/bf16_A_full_20261109.md)及[60张全图对照](artifacts/evaluations/bf16_A_full_20261109/index.html)。相对同预算FP32折中，正常误差+0.019%、破损误差−0.032%，本轮未见明显精度切换退步；既有真实误伤和残留问题仍在。

先读[近期工作总结与交接](docs/progress_summary_20261106.md)及[机器可读当前状态](docs/restoration_current_focus.json)。11月7日完成整图流程输入对照后，又固定输入训练偏保护、折中、偏去痕三档，各1200步，完成60张真实全图比较。有条件推荐1:1折中档作为研究基线：相对原A正常误差−9.0%、破损误差+3.5%，暗划痕+13.7%；接受适度取舍，但真实改善有限，产品默认未替换。

- [最新三档取舍训练](docs/tradeoff_A_experiment_20261107.md)与[60张全图对照](artifacts/evaluations/tradeoff_A_20261107/index.html)。
- [整图流程输入训练结论](docs/fullflow_A_experiment_20261107.md)与[当轮全图对照](artifacts/evaluations/fullflow_A_20261107/index.html)。
- [11月5日正常结构保护训练](docs/structure_A_experiment_20261105.md)与[当轮对照](artifacts/evaluations/structure_A_20261105/index.html)。
- [人脸损失实验](docs/face_loss_experiment_20261104.md)与[实际惩罚位置核对](artifacts/evaluations/face_loss_20261104/penalty_audit.md)。
- [运行保留记录](docs/current_retained_scheme.json)描述11月3日清理和上线状态；其中权重数量、验证次数是当日快照，不是当前库存或11月6日重新测试。

**验证边界：** 反复查看的历史照片用于回归，不是新盲测；合成配对指标不是实际修复成功率。正常区域改动减少、身份特征更相似，也不能单独证明划痕去净或正常细节保住。下载默认走D盘，ARTeFACT的C盘例外见[存储策略](docs/download_storage.json)。

## 历史实验记录与交接（2026-10-28快照）

产品运行说明与研究候选分开阅读；检测器实验中的局部收益不表示产品默认已经替换。接手研究先看以下入口：

1. [实验时间线与问题解释](docs/scratch_detection.md)：记录做了什么、收益与退步、失败原因和解释修正。
2. [当前研究状态与停止决定](docs/scratch_detector_iteration.json)：查看 `current_iteration_candidate`、`last_completed_experiment`、`last_completed_diagnostic`、`next_iteration` 以及 `storage_maintenance`。不要把早期建议当作当前执行计划。
3. [全面复盘](artifacts/reviews/experiment_retrospective_20261025/report/dist/index.html)及[后续实验规则](docs/experiment_retrospective_20261025.json)：来源隔离、标签含义、同预算对照、停止条件和资源预算。
4. [记录完整性核查](artifacts/reviews/experiment_records_audit_20261028/audit.json)：本次检查 2026-10-26 至 27 日的 13 个目录，其中 12 组完成的实验、诊断或输入准备具备计划、预检、协议、决策、验证及完成记录；另 1 个选样目录单独按数据准备记录检查。这不是对所有历史实验的逐项重算。

每轮先读 `plan.json` 和 `protocol.json` 理解问题、对照、来源、预算与门槛，再看指标/图例和 `decision.json`。最终执行与验证状态以 `completion.json`、`verification.json` 为准；早期 `decision.json` 可能保留当时的待验证状态。验证通过只表示检查通过，不表示实验达到了收益门槛。当前 570 来源候选保留了无注入场景的收益，但混合场景修复退步，未提升为主线；后续简单加大局部背景损失的建议已经撤回，未进行该训练。

清理后的复现边界见[大权重清理](artifacts/maintenance/large_weight_cleanup_20261028/cleanup.json)和[缓存及配套权重清理](artifacts/maintenance/additional_cleanup_20261028/execution.json)。训练端点、指标、报告和固定例图保留；部分全量分数需重新推理，临时训练输入需重新生成，旧 OSEDiff/DiffBIR/BrushNet 需重新下载已删除的预训练权重。更早删除的优化器/中间状态不能原样续训。冻结实验记录不因清理而回改，清理清单是现存文件状态的补充。

这些记录目前可在本机读取，但本次核查的研究文档尚未纳入 Git 跟踪，`artifacts` 中的实验记录受忽略规则影响；仅克隆仓库不能视为完整交接。交接需包含研究文档、实验结果/清理清单、保留端点、数据来源与生成清单、对应代码和环境信息。本次未验证异地备份。

## 运行应用

从项目根目录运行。Python 要求 `>=3.10,<3.14`；已有 `.venv` 可直接复用。首次安装：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
cd frontend
npm.cmd install
cd ..
```

GPU 推理和训练需使用与本机环境匹配的 CUDA/PyTorch；统一 LoRA 训练要求 CUDA。8GB 显存机器先做单图、256 分辨率与 1–2 个优化步的小试验，同时关注系统内存，不直接启动长训练。

第一个终端启动后端：

```powershell
.\.venv\Scripts\python.exe -m photo_revival.api.server
```

第二个终端启动前端：

```powershell
cd frontend
npm.cmd run dev
```

打开 [前端](http://localhost:5173)，通过 [API 状态](http://localhost:5000/api/status) 检查服务。生产页面可用 `npm.cmd run build` 构建；之后 Flask 在 [localhost:5000](http://localhost:5000) 提供 `frontend/dist/`。

## 当前处理模式

| 模式 | 实际处理 |
|---|---|
| `quick` / `fine` | 同一hard010自动检测 → Telea → A；温和增强可选 |
| `enhance_only` | 仅温和增强，不检测、不修补、不做超分辨率 |

`mildEnhancement`默认true，`blendFactor`默认1；0返回原图。旧`strength/steps/seed/guidanceScale/detectionSensitivity`只兼容接收与校验，不改变当前算法，检测阈值固定0.1。详见[API文档](docs/api.md)。

运行实现为`src/photo_revival/current_restoration.py`。自动掩码外像素在A修复阶段保持不变；温和增强是全图处理，可能改变这些像素。原尺寸输出，`stage1_url`为增强前A修复图。旧SwinIR/SDXL/LoRA不再是网页依赖。

上传、输出和历史位于`artifacts/api/uploads/`、`results/`、`history.json`。模型任务串行使用共享GPU；重启不恢复未完成计算。模型缺失应检查[保留权重路径](docs/current_retained_scheme.json)，不要按下面的历史扩散实验命令自动下载旧依赖。

## 历史数据与扩散实验说明

以下MarkedImages、纹理数据、LoRA和SwinIR实验保留作历史参考，不是当前A的训练入口。最新A训练入口与复现边界见[训练指南开头](docs/training.md)。

## MarkedImages 与已准备的数据

原 `MarkedImages` 包保持只读：2101 张真实照片，1239 张 `damaged_obvious`、862 张 `clean_near`。后者表示当前算法标签未检出明确损坏，**不等于已审核无损目标**。

```powershell
.\.venv\Scripts\python.exe -m scripts.data.prepare_marked_dataset --expand-candidates --train-candidates 684 --validation-candidates 81 --page-size 16
```

结果位于 `data/work/markedimages_v1/`：适配 manifest、原标注 JSON 列、元数据问题、内容组、682 张 train＋81 张 validation 候选拼图，以及独立 `reviews.csv`。763 张候选已完成助手目视筛选，637 张通过、126 张剔除；助手审核如实记为 `assistant_visual`，不称人工真值。准备脚本重跑不会覆盖已有审核决定。

当前 `releases/texture_v3_512/manifest.csv` 包含 **637 张获批目标生成的 1,911 对局部修复样本**：571 张训练原图→1,713 对，66 张验证原图→198 对，未使用 97 张 test。每张有轻、中、重三个纹理退化版本；mask 直接来自实际合成 alpha，mask 外像素变化为 0。训练端已完成全量清单验证，高置信度跨划分感知哈希检查未发现近重复。

需要按审核结果生成新版本时，使用新的输出目录，已有 release 不覆盖：

```powershell
.\.venv\Scripts\python.exe -m scripts.data.generate_restoration_pairs --output data/work/markedimages_v1/releases/texture_next_512 --degradation-mode texture --variants-per-level 1 --resolution 512 --fit crop
```

详见 [数据适配与审核说明](docs/marked_dataset.md)。

## 小试验与对比

先校验严格 manifest 并准备配置，不开始训练：

```powershell
.\.venv\Scripts\python.exe -m scripts.training.train_lora --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --smoke --prepare-only --output-dir models/checkpoints/markedimages_texture
```

确需测试优化流程时，明确限制步数；每次 smoke 写入独立子目录：

```powershell
.\.venv\Scripts\python.exe -m scripts.training.train_lora --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --smoke --max-train-steps 2 --resolution 256 --preprocessor none --no-ema --output-dir models/checkpoints/markedimages_texture
```

训练中的 `assistant_visual` 默认仅允许 `--smoke`；明确授权的探索性长训练还必须传入 `--allow-assistant-visual`，并会在 summary 中标记为 pilot，不能视作人工审核或泛化证据。本机已验证 256 分辨率、rank 4、2 个优化步的 smoke，峰值 CUDA 分配约 5.43 GiB；这只是执行验证。数据规则、资源限制与输出说明见 [训练指南](docs/training.md)。

先对一个配对样本比较原输入与 SwinIR：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluation.benchmark_restoration --manifest data/work/markedimages_v1/releases/texture_v3_512/manifest.csv --allow-assistant-visual --split validation --methods input,swinir --limit 1 --target-size 256
```

真实照片没有干净参考图，只生成处理对比与耗时记录，不计算 PSNR/SSIM：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluation.benchmark_restoration --real-dir MarkedImages --split validation --dataset-class damaged_obvious --methods input,swinir --limit 1 --target-size 256
```

基准默认写入新的 `artifacts/evaluations/benchmark_*`，包含配置、逐图结果、失败原因、PNG 与拼图；SDXL/LoRA 对比命令见训练指南。

2026-09-11 完成真实照片 `000197` 新增灰条的四组诊断：输入/掩码正确，VAE 精度对照不支持解码溢出解释；衣服局部 1024 下宽灰条目视消失，细划痕仍有残留。结果及局限见 [灰条排查记录](artifacts/evaluations/baseline_whitebar_trace_20260910/README.md)，[同区域对照图](artifacts/evaluations/baseline_whitebar_trace_20260910/review/common_region_comparison.jpg)。这是单图机制探索，未改变生产默认值，也不能作为 LoRA 泛化改善的证据。

随后在另外四张明确破损照片上完成 [局部 1024 复验](artifacts/evaluations/local1024_damage_replication_20260911/README.md)：三种设置、两个固定种子，共 24 次基线生成。两个种子下均减少了 512 条件中的宽条带和异常图案；合照裂缝、屋顶剥落线改善清楚，两张重损人像仅部分改善。全部输出及助手非盲目视记录保留，未训练或改变生产参数；四张已见过的开发照片不构成独立测试集。

同四张照片再补跑 8 次 [全图 1024 对照](artifacts/evaluations/full_vs_local1024_20260911/README.md)，复用原有种子、掩码和局部结果。全图 1024 比全图 512 减少了粗条块；合照和屋顶的局部 1024 衔接较自然，两张重损人像在共同区域较接近。整图检查发现部分面侧/领口修补伪影，不能将局部改善等同于整图可靠修复；自动分块流程尚未实现。

## 项目与检查

核心代码位于 `src/photo_revival/`，数据/训练/评测入口分别位于 `scripts/data/`、`scripts/training/`、`scripts/evaluation/`。旧实验仍在 `scripts/training/legacy/`；目录职责见 [项目结构](docs/project_structure.md)。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
cd frontend
npm.cmd run check
npm.cmd run lint
npm.cmd run build
```

API 当前无用户认证，历史使用本地 JSON 文件，适合本机或受信任网络；模型任务串行使用共享 GPU。图片、权重、缓存及输出不应直接放入普通 Git。
