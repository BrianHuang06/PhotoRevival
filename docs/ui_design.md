# 尘拂光回界面设计

界面依据《尘拂光回老照片修复系统需求说明书》，提供单图修复工作台与历史记录两个页面。用户通过上传、选区预览、处理设置、同坐标对比和下载完成一次照片处理。前端连接现有 API，网页修复基线为 hard010 检测、Telea 局部填补、A 模型细化及可选温和增强。

## 框架与界面规范

界面采用 React 18、TypeScript、Ant Design 6、React Router 和 Zustand。具体依赖由 `frontend/package.json` 与 `frontend/package-lock.json` 管理。Ant Design 6 要求 React 18 及以上，与项目的 React 18.3.1 对应。[官方兼容说明](https://ant.design/docs/react/migration-v6-cn/)

`ConfigProvider` 统一中文语言包和主题参数，主色为 `#305f87`，正文采用微软雅黑或苹方，基础字号为 14px，圆角为 6px。页面使用低饱和度古桥照片作为背景，叠加浅色遮罩；导航、卡片和对话框采用半透明白色磨砂表面。支持 `backdrop-filter` 的浏览器显示 18px 背景模糊，照片画布本身保持清晰。组件背景在不支持模糊或系统要求减少透明度时使用实色，高对比模式隐藏装饰背景。导航、表单、表格、按钮、进度和对话框使用组件库的交互与状态样式。照片画布保留独立实现，以保证原图、结果和掩膜坐标一致。[官方国际化说明](https://ant.design/docs/react/i18n/)

| 框架 | 官方能力与约束 | 本项目取舍 |
|---|---|---|
| Ant Design | Upload 提供点击、拖拽、自定义请求与文件数量限制；ConfigProvider 提供统一语言配置。 | 作为界面组件库，直接承载单图上传、参数表单与任务表格。 |
| Material UI | 支持 React 18；React 18 环境按官方安装说明对齐 `react-is`。官方文件上传示例由 Button 和文件输入组合。 | 可承载工作台，拖拽上传行为需要额外组合。 |
| Arco React | 官方包声明 React ≥16；Upload 提供 `customRequest`、拖拽及数量控制；支持主题参数定制。 | 可承载同类表单与上传流程，本项目统一使用 Ant Design。 |

对照依据为 [Ant Design Upload](https://ant.design/components/upload/)、[Material UI 安装说明](https://mui.com/material-ui/getting-started/installation/)、[Material UI 文件上传示例](https://mui.com/material-ui/react-button/#file-upload)、[Arco 官方包声明](https://github.com/arco-design/arco-design/blob/main/package.json)及 [Arco Upload 接口](https://github.com/arco-design/arco-design/blob/main/components/Upload/interface.tsx)。

## 页面与需求对应

工作台位于 `/`。桌面布局以左侧照片画布和右侧处理设置为主体，顶部用 Steps 表达上传、处理与结果三个阶段。窄屏将设置区排在画布下方。历史页面位于 `/history`，通过文件名和任务状态定位记录。服务状态与使用指南从顶部导航打开。

| 需求 | 界面与组件 | 交互约束 |
|---|---|---|
| F01 上传照片 | `Upload.Dragger`、Upload、Alert | 每次上传一张 JPG、JPEG、PNG 或 BMP；画布使用服务返回的方向校正副本。 |
| F02 预览检测区域 | Button、Checkbox、照片画布 | 请求候选掩膜，显示或隐藏橙色选区及候选面积占比；占比表达选区大小。 |
| F03 快速修复 | `Radio.Group`、Descriptions | 默认温和增强开启，效果比例为 100%。 |
| F04 自定义修复 | Form、Switch、Slider | 温和增强可开关，效果比例为 0% 至 100%；0% 对应原工作副本。 |
| F05 仅增强 | `Radio.Group`、Descriptions | 调整全图亮度与反差，保持原尺寸；检测按钮禁用。 |
| F06 内容保护 | 设置说明、选区叠加 | 界面说明局部修复只写入选区，温和增强影响全图明暗。 |
| F07 任务状态 | Steps、Progress、Alert | 展示等待、检测、处理、完成与错误；进度代表阶段。 |
| F08 对比下载 | Segmented、对比滑块、Button | 支持原图、结果、滑动对比和增强前图；原图与结果共用尺寸和缩放；下载 PNG。 |
| F09 历史记录 | Table、Input、Select、Tag、Modal | 显示最近 50 条记录，支持文件名搜索、状态筛选、查看、下载与删除；清空操作针对当前筛选列表中的可删除记录。 |
| F10 冲突恢复 | 禁用状态、Alert、轮询 | 等待或处理任务禁止重复提交和删除；历史任务可回到工作台，失败任务可重新发起。 |
| N01 至 N03 运行状态 | Badge、Descriptions、Modal | 展示服务连接、活动任务数和 CUDA 可用性；错误信息来自接口，查询中断提供重新查询入口。 |

工作台只提供当前算法中实际生效的处理模式、温和增强开关与效果比例。检测阈值由服务固定为 0.1。接口中保留的旧参数用于兼容校验，界面设置区以有效参数为准。

对比滑块支持鼠标、触摸和键盘方向键，Home 与 End 分别定位到两端。缩放与原尺寸查看共用照片画布，检测掩膜按原图坐标叠加。任务查询采用逐次调度，页面离开时清理查询；返回工作台时按任务状态恢复查询。

## 返回入口与服务状态

| 界面 | 布局中的返回入口 | 返回位置 |
|---|---|---|
| 历史记录 | 返回工作台、品牌链接、修复工作台导航 | `/`，保留当前任务 |
| 历史记录中的修复新照片与空列表上传 | 修复新照片、上传照片 | `/`，显示上传区 |
| 使用指南、服务状态 | 返回工作台 | 关闭对话框并进入 `/` |
| 删除与清空确认 | 返回工作台 | 关闭确认框并进入 `/` |
| 实际掩膜 | 返回工作台 | 关闭对话框，显示工作台 |
| 增强前图 | 返回对比 | 工作台的滑动对比视图 |
| 示例预览 | 关闭示例 | 工作台上传区 |
| 未知路径 | 路由回退 | `/` |

路由切换将滚动位置设为顶部。窄屏服务提示采用说明与操作上下排列，图片画布的原尺寸滚动限制在画布内部。系统要求减少动画时，Ant Design 主题关闭组件动画；系统要求减少透明度时，卡片和对话框使用实色背景。

顶部状态与工作台操作共享一份服务能力状态。状态请求串行执行，单次请求超时为 10 秒，响应完成后间隔 30 秒查询；手动检查复用当前请求。服务能力字段不完整、断开连接或请求失败时，检测、增强和修复按当前能力禁用。断开连接清除缓存能力，连接恢复后按新的接口响应启用按钮。

## 示例图片

示例照片使用项目资料中的历史合影、人物肖像和古桥风景。合影来源清单标注为 Public domain，肖像与风景来自克利夫兰艺术博物馆，标注为 CC0。展示副本只进行等比例缩小和 JPEG 编码。点击“查看原图”显示本地展示副本，点击“使用此示例”才创建服务任务。

图片用途为原图展示和操作体验。来源、许可、原始尺寸与展示尺寸见 `frontend/public/examples/README.md` 和 `sources.json`。

## 运行与验证范围

在项目根目录通过 `pwsh -NoProfile -File .\start-local.ps1` 启动本地 API 和前端。脚本检查依赖、复用健康服务，并将启动日志保存到 `artifacts/local-services`。在 `frontend` 目录使用 `npm.cmd ci` 安装锁定依赖，`npm.cmd run check` 检查 TypeScript，`npm.cmd run lint` 执行静态检查，`npm.cmd run build` 生成 `dist`。运行说明见 `frontend/README.md`。

开发服务器把 `/api` 请求代理到 `http://localhost:5000`。API 提供上传、检测、任务提交与查询、历史记录和图片读取。部署范围为本机或受信任网络，图片及历史记录保存在服务所在机器。

本机的 hard010 检测配置 `artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json` 与 A 权重 `models/checkpoints/telea_residual_pilot_20261018/A/final/head.pt` 缺失。当前真实处理范围为“仅增强”；检测和局部修复依赖上述配置与权重。界面与启动脚本负责现有服务的调用和运行，模型及依赖的安装由用户管理。

UI 验证关注页面布局、响应式显示、参数值、按钮状态、任务流转、错误反馈、同坐标对比及下载行为。模拟 API 响应适用于检查这些前端行为。真实模型验收以实际检测与修复请求、原始输入、掩膜、增强前图和最终图为依据；同时检查划痕残留与人脸、字迹、纹理的保留情况。服务连接或 CUDA 状态表示运行条件，模型可用性以实际处理请求为准。像素保护与尺寸约束按需求书 T01 至 T04 及 `tests/test_api_server.py` 核验。

可重复运行的浏览器测试为 `scripts/ui/whitebox.mjs`，覆盖页面路由、返回入口、处理状态、错误分支、筛选删除和五种窗口宽度。测试记录见 `docs/ui_whitebox.md`，机器可读结果与截图位于 `artifacts/ui-review/whitebox`。
