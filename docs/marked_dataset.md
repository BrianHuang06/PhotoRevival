# MarkedImages 适配与合成试验

`MarkedImages` 保持只读。当前 `clean_near` 表示现有算法标签全为 0，不能直接解释为已审核无损目标。现有 0/1 标签、置信度、来源字段均保留，不替换成人工真值。

## 准备候选图

在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m scripts.data.prepare_marked_dataset `
  --expand-candidates --train-candidates 684 --validation-candidates 81 `
  --page-size 16
```

输出到 `data/work/markedimages_v1/`：

| 文件 | 内容 |
|---|---|
| `manifest.csv` | 统一 ID、来源、原划分、内容组、正式图片路径；原始两张表的完整行分别保存在 JSON 列中 |
| `candidates.csv` | 去重并满足候选尺寸条件的 682 张 train、81 张 validation；不使用 test |
| `reviews.csv` | 独立目标图审核；重复运行准备脚本不会覆盖已有决定 |
| `content_groups.csv` | 原 source_id 分组及已发现的近似重复组 |
| `metadata_issues.json` | 来源缺失、颜色语义等问题；可引用已有元数据审计 |
| `contact_sheets/` | 按划分及全部候选生成的查看拼图 |

`export_path` 始终相对原 `MarkedImages` 目录。`pixel_mode=RGB` 是通道模式，`visual_color_label=color/black_white` 是原标签的视觉属性，二者分别保留。

已知 `clean_near_000583` 与 `clean_near_000585` 属于同一近似重复内容组，二者当前都是 train。合成阶段每个内容组最多使用一张获批目标；若内容组跨划分则拒绝合成，不偷偷重新划分。

## 审核目标图

先看拼图，再打开原尺寸图片，确认人物、背景、边框、斑点、文字、水印、扫描质量和原有损坏。候选抽样只是工作队列，不构成审核通过。

2026-09-07 的扩展审核覆盖全部 763 张候选，结果为 637 张通过、126 张不通过；通过项包括 571 张 train 和 66 张 validation。49 页审核记录保存在 `assistant_review_batches.md`。扩展批次以分页拼图目视筛选为主，只有早期小样做过逐张原尺寸复核；本轮统一如实标为 `assistant_visual`，适合训练试验和消融，不能宣称为逐图人工金标准。

`reviews.csv` 固定字段：

```text
dataset_id,target_approved,reviewer,review_method,notes
```

- `target_approved` 留空表示待审、`0` 表示不通过、`1` 表示明确批准作本轮合成目标。
- 批准行必须有 `reviewer` 和 `review_method`；后者只允许 `assistant_visual` 或 `human_visual`。
- 助手目视审核应如实记录 `assistant_visual`，不能称为 human gold；这种目标适合小规模试验，正式评价仍需独立人工复核。
- 图片质量审核不补全缺失来源信息；原来源元数据在样本 JSON 中保留。

## 生成局部修复训练对

程序化划痕/污渍基线：

```powershell
.\.venv\Scripts\python.exe -m scripts.data.generate_restoration_pairs `
  --output data/work/markedimages_v1/releases/procedural_next_512 `
  --resolution 512 --seed 20260906
```

只读取已批准的 clean_near 目标，每张生成 light、medium、heavy 三个版本。`--limit` 限制原图数量，`--split train` 或 `--split validation` 可筛选原划分。默认保留两种划分，不生成真实 test 的派生数据。

默认 `--fit crop` 先等比例中心裁为正方形再缩放；`--fit pad` 等比例缩放后复制边缘像素补齐。转换只作用一次，输入、目标、mask 使用完全一致的几何关系，参数写入 JSON。原始图片不改变。

当前生成器是可复现的划痕和局部污渍基线。它不声称覆盖全部真实损坏。每层直接合成到已审核目标，保存几何形状、颜色、不透明度与随机种子；局部层 alpha 的非零支持区域生成二值 mask，白色 255 表示损坏、黑色 0 表示保持。

使用项目已有 Resource Boy 纹理库生成本轮正式数据：

```powershell
.\.venv\Scripts\python.exe -m scripts.data.generate_restoration_pairs `
  --output data/work/markedimages_v1/releases/texture_next_512 `
  --degradation-mode texture --variants-per-level 1 `
  --resolution 512 --fit crop
```

纹理模式对每张获批目标生成 light、medium、heavy 三档。纹理裁剪、旋转、翻转、极性、颜色、不透明度和文件 SHA-256 全部写入样本 JSON；随机裁剪若落在近空白区域，会确定性地尝试下一张纹理并在 `audit.json` 中计数。此次完整构建共跳过 110 次低对比裁剪，没有产生空 mask。

正式输出 `texture_v3_512` 含 637 张目标和 1,911 对配对数据：1,713 对 train、198 对 validation，共 8,603 个文件，约 1.08 GiB。全部样本的 mask 外变化像素为 0，训练端清单加载器也已通过全量解码检查；高置信度感知哈希检查未发现 train/validation 近重复，原 test 97 张没有参与合成。

纹理库含 250 张图片。release 只保存纹理文件名和 SHA-256，不复制原纹理。`License.txt` 允许派生用途，但禁止把原纹理作为素材转售、再许可或重新分发；因此共享训练 release 时也应继续排除原纹理文件夹。

每个保存后的样本检查：RGB PNG 输入/目标，L PNG mask/alpha，尺寸一致，mask 非空且非全白，mask 与实际 alpha 一致，mask 外输入与目标逐像素相同。程序化模式要求覆盖率 1%–35%；纹理模式按 light/medium/heavy 分别约束为 1.2%–3.5%、4.5%–9%、10%–18%。不调用任何损坏检测器生成真值，也不加入全局偏色、噪声或模糊冒充局部任务。

正式输出在所有样本检查通过后出现。重复运行遇到已有 release 会明确报错，必须指定新的输出目录，不会覆盖旧版本。中途失败会保留同名 `.incomplete` 目录供检查；也不会覆盖该目录。相同种子、输入、审核与软件版本会得到相同文件内容。

输出包括 `target/`、`degraded/`、`masks/`、`alpha/`、`metadata/`、`manifest.csv`、`audit.json`、对比拼图及 `files_sha256.json`。每张原图只保存一份 target，三个退化版本共享它。

训练 manifest 字段：

```text
sample_id,source_id,content_group,split,degraded_path,clean_path,mask_path,task_kind,seed,metadata_path,review_status
```

三个文件路径及 metadata_path 都相对 manifest 所在目录；`task_kind=local_restoration`。`source_id/content_group/split` 保留原定义。`review_status=assistant_visual` 或 `human_reviewed`，审核原文、原始两表完整记录、来源文件 SHA-256、局部 alpha 路径与退化参数都在样本 JSON 中。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_marked_dataset.py -v
```

测试覆盖路径越界与符号链接逃逸、原划分及重复组、未经审核不能合成、保存后的二值 alpha mask 和外部不变、种子及整份 release 可复现、原包及已存在 release 不被覆盖。
