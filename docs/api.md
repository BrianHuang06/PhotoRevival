# PhotoRevival API

网页与检测预览统一使用 hard 检测器（固定阈值 0.1）＋Telea＋A。`mildEnhancement` 为布尔值，默认 true；`blendFactor` 默认 1，0 返回原图。quick/fine 使用同一修复模型；enhance_only 在原尺寸上执行温和增强。`stage1_url` 表示温和增强前的 A 修复图。

`strength/steps/seed/guidanceScale/detectionSensitivity` 字段用于兼容接收与校验，算法使用固定设置。检测预览返回实际 `threshold: 0.1`。

默认地址 `http://localhost:5000`。除上传使用 multipart 外，请求/响应均为 JSON。修复在后台执行；检测预览同步返回。先上传，再检测或修复，最后轮询任务。

## 服务与上传

`GET /api/status` 返回 `status`、`pipeline_loaded`、`active_tasks`、`cuda_available`、`capabilities` 和 `model_issues`。`pipeline_loaded=true` 表示流水线对象已建立；仅增强也会建立流水线。

`capabilities` 包含 `enhancement`、`detection` 和 `restoration` 三个布尔值。增强可独立运行；检测需要可解析的检测配置及其引用的权重和协议文件；修复还需要 A 权重。`model_issues` 给出文件检查中发现的问题。检查只读取配置和文件是否存在，实际处理请求执行权重完整性校验和模型计算。

`POST /api/upload` 的文件字段必须是 `file`，支持 JPG/JPEG/PNG/BMP：

```powershell
curl.exe -X POST -F "file=@example.jpg" http://localhost:5000/api/upload
```

上传后先解码、应用 EXIF 方向并转换为 RGB PNG 工作副本；无法解码返回 400。响应包含：

```json
{
  "id": "task_123_a1b2c3",
  "filename": "example.jpg",
  "original_url": "/api/images/task_123_a1b2c3.png",
  "mode": "quick",
  "status": "idle",
  "progress": 0,
  "width": 1024,
  "height": 768,
  "file_size": 245760
}
```

实际响应还含 `created_at` 和默认 `params`；`file_size` 是保存后的 PNG 字节数，`filename` 保留用户上传文件名。

## 检测预览

`POST /api/detect`：

```json
{"task_id":"task_123_a1b2c3","sensitivity":0.5}
```

`sensitivity`范围0–1、默认0.5，仅兼容接收、校验和保存，不改变当前检测阈值。预览和修复调用`CurrentRestorationPipeline`，统一使用hard010检测器、固定阈值0.1和原图坐标。无需助手破损标注；仍可能误选头发、衣缝、文字、边框并漏检部分损伤。

```json
{"mask_url":"/api/images/task_123_a1b2c3_ab12cd34_detect_mask.png","coverage":3.27,"detector":"hard010-telea-A-mild-20261103","threshold":0.1,"mask_origin":"automatic_algorithm","scope":"thin_scratch_candidates"}
```

`coverage`是候选面积百分比，不是准确率。返回原尺寸二值mask，255为候选、0为其他区域。

## 修复请求与生效参数

`POST /api/restore`：

```json
{"task_id":"task_123_a1b2c3","mode":"fine","mildEnhancement":true,"blendFactor":1.0}
```

| 参数 | 默认值/范围 | 实际作用 |
|---|---|---|
| `task_id` | 必填非空字符串 | 已上传任务 |
| `mode` | 任务已有模式，否则quick | quick/fine使用同一修复模型；enhance_only仅温和增强 |
| `mildEnhancement` | true；布尔值 | 修复后是否做全图温和增强；enhance_only始终增强 |
| `blendFactor` | 1；0–1 | 原图与处理图混合，0返回原图 |
| `strength` | 0.35；0–1 | 仅兼容校验，不影响算法 |
| `guidanceScale` | 7.5；1–20 | 仅兼容校验，不影响算法 |
| `steps` | 25；整数1–100 | 仅兼容校验，不影响算法 |
| `seed` | 42；整数0–4294967295 | 仅兼容校验，不影响算法 |
| `detectionSensitivity` | 已保存值，否则0.5；0–1 | 仅兼容校验，实际阈值固定0.1 |

数值参数必须是有限JSON数字，不能使用字符串或布尔值；`mildEnhancement`必须是布尔值。省略`mode`沿用任务模式，省略检测灵敏度沿用保存值，其他参数使用表中默认值。

quick/fine执行自动检测→Telea→A，可选温和增强；不调用SwinIR或SDXL。enhance_only不检测、不修补、不做超分辨率，返回全黑mask。`strength=0`不关闭A修复；需要原图结果时用`blendFactor=0`。

保持原图宽高及输出尺寸。A修复阶段只写自动掩码，掩码外像素不变；启用全图增强后不承诺这一性质。当前权重路径见[保留方案](current_retained_scheme.json)，旧扩散权重不是运行依赖。

提交成功：

```json
{"task_id":"task_123_a1b2c3","status":"pending"}
```

后台模型任务串行执行。同一任务处理中再次提交返回 409；重新提交已结束任务会清除旧结果地址和错误状态，每次输出使用新文件名。

## 任务、图片与历史

`GET /api/task/{task_id}` 查询状态：`idle`、`pending`、`detecting`、`processing`、`completed` 或 `error`。阶段进度是工作流程提示，不是剩余时间预测。失败时读取 `error`。

完成响应含：

```json
{
  "id":"task_123_a1b2c3",
  "status":"completed",
  "progress":100,
  "restored_url":"/api/images/task_123_a1b2c3_ab12cd34_restored.png",
  "result_url":"/api/images/task_123_a1b2c3_ab12cd34_restored.png",
  "mask_url":"/api/images/task_123_a1b2c3_ab12cd34_mask.png",
  "stage1_url":"/api/images/task_123_a1b2c3_ab12cd34_stage1.png"
}
```

`restored_url` 与兼容字段 `result_url` 指向同一 PNG。`stage1_url` 在当前 API 中指 **温和增强前的A修复图**，不是旧SwinIR增强图。使用返回的地址获取图片，不自行猜文件名。

| 接口 | 行为 |
|---|---|
| `GET /api/images/{filename}` | 读取上传工作副本、mask 或结果 |
| `GET /api/history` | `{"tasks":[...]}`，最多 50 条；字段与任务查询一致 |
| `DELETE /api/history/{task_id}` | 删除任务记录，保留图片；运行中的任务返回 409 |

历史文件最多保留 100 条，更新使用锁和临时文件替换。通过 `python -m photo_revival.api.server` 启动时读取历史：已完成任务继续显示已完成及原结果；重启前尚在等待/处理的任务标为 `error`，提示重新提交，不自动恢复计算。不要只保留 `history.json` 而删除配套 uploads/results 文件。

## 错误与部署边界

错误形式为 `{"error":"说明"}`。400 表示请求或图片无效，404 表示任务/文件不存在，409 表示任务状态冲突，500 表示加载或处理异常。上传原图缺失时修复直接返回 404，不启动模型任务。

服务当前无认证与限流，使用单进程内存状态、后台线程和本地 JSON 历史；适合本地或受信任网络，不提供分布式队列和跨进程 GPU 协调。开发跨域允许 `http://localhost:5173`。
