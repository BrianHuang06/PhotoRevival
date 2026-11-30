# 尘拂光回网页界面

前端提供单图修复工作台和历史记录页面，使用 React 18、TypeScript、Vite、Ant Design 6、React Router 和 Zustand。工作台支持照片上传、检测选区预览、三种处理模式、进度查询、同坐标对比与原尺寸 PNG 下载。历史记录支持搜索、状态筛选、查看、下载和删除。

## 本地运行

在 PowerShell 7 中运行项目根目录的启动脚本：

```powershell
pwsh -NoProfile -File .\start-local.ps1
```

脚本以自身所在目录定位项目，从 `.venv/Scripts/python.exe` 启动 API，通过 Node.js 和 `frontend/node_modules/vite/bin/vite.js` 启动前端。两个服务使用隐藏窗口，分别监听 5000 和 5173 端口。健康的现有服务直接复用；端口响应不符合本服务特征时，脚本报告占用进程并保留进程。默认只输出访问地址，使用 `-OpenBrowser` 可打开系统浏览器：

```powershell
pwsh -NoProfile -File .\start-local.ps1 -OpenBrowser
```

界面地址为 `http://127.0.0.1:5173/`，服务状态地址为 `http://127.0.0.1:5000/api/status`。`vite.config.ts` 将 `/api` 代理到 `http://localhost:5000`。脚本检查 Python 与前端依赖，依赖安装和模型下载由用户管理。首次安装前端依赖时，在 `frontend` 目录运行 `npm.cmd ci`。Python 环境安装说明见项目根目录 `README.md`，接口契约见 `docs/api.md`。

启动日志位于 `artifacts/local-services`。每次运行生成独立的 `launcher-时间.log`；由脚本启动的进程另有 `api-时间.stdout.log`、`api-时间.stderr.log` 及对应的 `frontend` 日志。复用服务的输出继续写入其原启动日志。

当前本机缺少 `artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json` 和 `models/checkpoints/telea_residual_pilot_20261018/A/final/head.pt`。真实处理可使用“仅增强”；检测预览、快速修复和自定义修复依赖 hard010 检测配置及 A 权重。启动脚本报告这些文件的存在状态，API 健康状态只表示服务可访问。

需要在终端直接观察进程输出时，后端使用 `.\.venv\Scripts\python.exe -m photo_revival.api.server`，前端在 `frontend` 目录使用 `npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort`。

## 检查与构建

在 `frontend` 目录运行：

```powershell
npm.cmd run check
npm.cmd run lint
npm.cmd run build
npm.cmd run test:ui
npm.cmd run preview
```

`check` 执行 TypeScript 检查，`lint` 执行 ESLint，`build` 将生产文件写入 `dist`，`preview` 用于本地查看构建产物。生产部署需由 Web 服务托管 `dist`、将 `/api` 转发到 API 服务，并将页面路由回退到 `index.html`。

`test:ui` 执行 `scripts/ui/whitebox.mjs`。测试使用 Playwright 和 Chrome，读取已启动的 5173 开发服务及 5000 API 服务托管的构建产物，因此执行顺序为启动服务、构建、运行测试。脚本依次尝试 `PLAYWRIGHT_MODULE` 指定的模块文件、项目内 Playwright 和当前 Node.js 所属桌面运行时中的 Playwright。Chrome 路径可通过 `CHROME_PATH` 指定，未检测到本机 Chrome 时使用 Playwright 浏览器。独立 Node.js 环境需要安装 Playwright 及其浏览器。

测试地址可通过 `UI_BASE_URL` 和 `UI_PRODUCTION_URL` 指定。结果、截图和实际增强下载文件位于 `artifacts/ui-review/whitebox`。检测、修复、故障和删除场景使用模拟接口；真实增强测试上传一张古桥示例照片，并创建一条真实任务记录。覆盖范围和运行结果见 `docs/ui_whitebox.md`。

## 页面与主要组件

| 位置 | 用途 |
|---|---|
| `src/App.tsx` | 页面路由、Ant Design 中文语言包与主题。 |
| `src/pages/Workshop.tsx` | 上传、检测、修复、对比和下载流程。 |
| `src/pages/History.tsx` | 历史表格、筛选、轮询、删除确认与下载。 |
| `src/components/Upload/UploadArea.tsx` | Ant Design Upload 单图上传与错误反馈。 |
| `src/components/ParameterPanel/ParameterPanel.tsx` | Form、Switch 与 Slider 处理设置。 |
| `src/components/PhotoCanvas.tsx` | 照片缩放、原尺寸查看和掩膜叠加。 |
| `src/components/CompareSlider/CompareSlider.tsx` | 原图与结果共用坐标的对比滑块。 |
| `src/hooks/useApi.ts` | 任务提交、轮询、恢复查询及请求清理。 |
| `src/utils/api.ts` | `/api` 请求与错误处理。 |
| `src/store/useAppStore.ts` | 当前任务、历史记录和处理参数。 |

工作台路由为 `/`，历史记录路由为 `/history`。快速修复和仅增强采用默认参数；自定义修复提供温和增强开关及 0% 至 100% 的效果比例。候选面积占比用于解释检测选区大小。完整需求对应和框架选型见 `docs/ui_design.md`。

历史页提供“返回工作台”、品牌链接和工作台导航。使用指南、服务状态及实际掩膜对话框提供“返回工作台”；增强前图提供“返回对比”，示例预览提供“关闭示例”。未知路径回到 `/`，路由切换将页面滚动位置设为顶部。系统“减少动画”设置通过 Ant Design 主题控制组件动画。

## 照片与运行边界

`public/examples` 包含三张示例原图的展示副本。历史合影的来源清单标注为 Public domain，克利夫兰艺术博物馆肖像与风景标注为 CC0；具体来源、许可和尺寸见该目录的 `README.md` 与 `sources.json`。图片只进行等比例缩小和 JPEG 编码，作为上传体验素材使用。

上传及修复调用真实 API。界面操作验证关注布局、参数、交互、任务状态和错误反馈；真实修复质量以实际模型输出及原尺寸对照为依据。服务连接与 CUDA 状态只说明运行条件，模型可用性通过实际处理请求核验。

服务适用于本机或受信任网络。前端启动脚本绑定本机回环地址，API 按现有配置监听 `0.0.0.0:5000`，网络访问范围由本机防火墙控制。照片与任务记录保存在服务所在机器，删除历史记录保留图片文件。运行中的任务通过接口状态持续显示，已结束任务可从历史记录回到工作台重新处理。
