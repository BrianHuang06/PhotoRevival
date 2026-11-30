import {
  Alert,
  Button,
  Card,
  Checkbox,
  Divider,
  Modal,
  Progress,
  Segmented,
  Space,
  Steps,
  Tag,
  Tooltip,
  Typography,
} from "antd";
import {
  CloseOutlined,
  DownloadOutlined,
  ExpandOutlined,
  MinusOutlined,
  PictureOutlined,
  PlayCircleOutlined,
  PlusOutlined,
  ReloadOutlined,
  ScanOutlined,
} from "@ant-design/icons";
import { useCallback, useEffect, useRef, useState } from "react";
import UploadArea from "@/components/Upload/UploadArea";
import ModeSelector from "@/components/ModeSelector/ModeSelector";
import ParameterPanel from "@/components/ParameterPanel/ParameterPanel";
import PhotoCanvas from "@/components/PhotoCanvas";
import { useAppStore } from "@/store/useAppStore";
import { api, type TaskInfo } from "@/utils/api";
import { useRestore } from "@/hooks/useApi";
import { useServiceStatus } from "@/hooks/useServiceStatus";
import { isTaskRunning, mapTask } from "@/utils/task";
import { downloadImage } from "@/utils/download";

const examples = [
  {
    src: "/examples/archive-photo.jpg",
    name: "历史合影",
    meta: "黑白合影 · 1910",
    width: 1400,
    height: 1016,
  },
  {
    src: "/examples/portrait.jpg",
    name: "人物肖像",
    meta: "馆藏肖像",
    width: 522,
    height: 700,
  },
  {
    src: "/examples/landscape.jpg",
    name: "古桥风景",
    meta: "馆藏风景",
    width: 700,
    height: 511,
  },
];
type View = "original" | "compare" | "result" | "stage";
export default function Workshop() {
  const { currentTask: task, params, setCurrentTask, setParams } = useAppStore();
  const { connected, checking, checked, capabilitiesKnown, canEnhance, canDetect, canRestore, refresh } = useServiceStatus();
  const canProcess = params.mode === "enhance_only"
    ? canEnhance
    : canRestore && (params.mode === "fine" && !params.mildEnhancement || canEnhance);
  const [example, setExample] = useState<number | null>(null);
  const [exampleLoading, setExampleLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const exampleController = useRef<AbortController | null>(null);
  useEffect(() => () => exampleController.current?.abort(), []);
  const [view, setView] = useState<View>(
    task?.restoredUrl ? "compare" : "original",
  );
  const [zoom, setZoom] = useState<number | "native">(1);
  const [showMask, setShowMask] = useState(false);
  const [maskPreviewOpen, setMaskPreviewOpen] = useState(false);
  const [mask, setMask] = useState<{
    taskId: string;
    url: string;
    coverage: number;
  } | null>(null);
  const [detecting, setDetecting] = useState(false);
  const detectController = useRef<AbortController | null>(null);
  const [error, setError] = useState("");
  const [downloading, setDownloading] = useState(false);
  const { startRestore, resumeTask, stopPolling } = useRestore();
  const running = !!task && isTaskRunning(task.status);
  const selected = example === null ? null : examples[example];
  const hasResult = task?.status === "completed" && !!task.restoredUrl;

  const onUpdate = useCallback((updated: TaskInfo) => {
    if (updated.status === "completed") {
      setView("compare");
      setError("");
    }
  }, []);
  const onError = useCallback((message: string) => setError(message), []);
  const taskId = task?.id;
  useEffect(() => {
    setMask(null);
    setShowMask(false);
    setMaskPreviewOpen(false);
    setZoom(1);
    setError("");
    setDetecting(false);
    setUploading(false);
    const current = useAppStore.getState().currentTask;
    setView(current?.restoredUrl ? "compare" : "original");
    if (current && isTaskRunning(current.status))
      resumeTask(current.id, onUpdate, onError);
    return () => {
      stopPolling();
      detectController.current?.abort();
    };
  }, [taskId, resumeTask, stopPolling, onUpdate, onError]);

  const uploadExample = async () => {
    if (!connected || !selected || exampleLoading || uploading || exampleController.current)
      return;
    const controller = new AbortController();
    exampleController.current = controller;
    setExampleLoading(true);
    setError("");
    try {
      const response = await fetch(selected.src, { signal: controller.signal });
      if (!response.ok) throw new Error("示例图片无法读取。");
      const blob = await response.blob();
      const uploaded = await api.upload(
        new File([blob], `${selected.name}.jpg`, { type: "image/jpeg" }),
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setCurrentTask(mapTask(uploaded));
      setExample(null);
    } catch (e) {
      if (!controller.signal.aborted)
        setError(e instanceof Error ? e.message : "示例上传失败，请重试。");
    } finally {
      exampleController.current = null;
      if (!controller.signal.aborted) setExampleLoading(false);
    }
  };
  const detect = async () => {
    if (!task || running || detecting || uploading || !canDetect) return;
    const id = task.id;
    const controller = new AbortController();
    detectController.current = controller;
    setDetecting(true);
    setError("");
    try {
      const result = await api.detect(id, 0.5, controller.signal);
      if (
        controller.signal.aborted ||
        useAppStore.getState().currentTask?.id !== id
      )
        return;
      setMask({ taskId: id, url: result.mask_url, coverage: result.coverage });
      setShowMask(true);
      setView("original");
    } catch (e) {
      if (
        !controller.signal.aborted &&
        useAppStore.getState().currentTask?.id === id
      )
        setError(e instanceof Error ? e.message : "检测失败，请重试。");
    } finally {
      if (
        !controller.signal.aborted &&
        useAppStore.getState().currentTask?.id === id
      )
        setDetecting(false);
    }
  };
  const restore = () => {
    if (!task || running || detecting || uploading || !canProcess) return;
    setError("");
    setShowMask(false);
    setMask(null);
    setView("original");
    const effective =
      params.mode === "fine"
        ? params
        : { ...params, mildEnhancement: true, blendFactor: 1 };
    void startRestore(task.id, effective, onUpdate, onError);
  };
  const download = async () => {
    if (!connected || !hasResult || !task.restoredUrl) return;
    setDownloading(true);
    try {
      await downloadImage(task.restoredUrl, task.filename);
    } catch (e) {
      setError(e instanceof Error ? e.message : "下载失败，请重试。");
    } finally {
      setDownloading(false);
    }
  };
  const maskUrl = task && mask?.taskId === task.id ? mask.url : task?.maskUrl;

  const stage = hasResult ? 2 : task ? 1 : 0;
  const stageTitle =
    task?.status === "pending"
      ? "任务已进入处理队列"
      : task?.status === "detecting"
        ? "正在检测照片中的疑似划痕"
        : params.mode === "enhance_only"
          ? "正在调整照片亮度与反差"
          : "正在修复检测选区";
  const source = task?.originalUrl || selected?.src;
  const unavailableCapabilities = [
    !canDetect && "自动检测",
    !canRestore && "自动修复",
    !canEnhance && "照片增强",
  ].filter(Boolean).join("、");
  const serviceNotice = !connected
    ? {
        title: !checked && checking ? "检查服务连接" : "服务未连接",
        description: !checked && checking
          ? "服务连接与处理能力尚未确认，上传和处理操作暂不可用。"
          : "当前无法连接处理服务，上传、检测、增强、修复和下载不可用。可检查连接后继续操作。",
      }
    : !capabilitiesKnown
      ? {
          title: "服务能力状态未知",
          description: "服务未返回完整能力信息，检测、增强和修复不可用。请检查服务接口。",
        }
      : unavailableCapabilities
        ? {
            title: canEnhance && !canDetect && !canRestore
              ? "仅增强可用"
              : canEnhance || canDetect || canRestore ? "部分功能不可用" : "处理功能不可用",
            description: `当前不可用：${unavailableCapabilities}。服务状态中可查看能力与文件检查结果。`,
          }
        : null;

  return (
    <div className="workshop app-page">
      <div className="page-heading">
        <div>
          <Typography.Title level={3}>照片修复</Typography.Title>
          <Typography.Text type="secondary">
            上传照片，检查修复区域，对比并下载结果。
          </Typography.Text>
        </div>
        <Tag>单张处理 · 原尺寸输出</Tag>
      </div>
      {serviceNotice && (
        <Alert
          className="service-notice"
          type={!checked && checking ? "info" : "warning"}
          showIcon
          title={serviceNotice.title}
          description={serviceNotice.description}
          action={
            <Space wrap>
              {canEnhance && !canRestore && (
                <Button size="small" disabled={running || detecting || uploading || params.mode === "enhance_only"} onClick={() => setParams({ mode: "enhance_only", mildEnhancement: true, blendFactor: 1 })}>
                  使用仅增强
                </Button>
              )}
              <Button size="small" icon={<ReloadOutlined />} loading={checking} onClick={refresh}>
                检查连接
              </Button>
            </Space>
          }
          style={{ marginBottom: 20 }}
        />
      )}
      <Steps
        className="workflow-steps"
        size="small"
        responsive={false}
        current={stage}
        items={[
          { title: "上传照片" },
          { title: "选择处理方式" },
          { title: "对比与下载" },
        ]}
      />
      <div className="workspace-grid">
        <section className="workspace-main" aria-label="照片预览">
          <Card
            className="preview-card"
            title={
              <Space>
                <PictureOutlined />
                <Typography.Text ellipsis className="filename-title">
                  {task ? task.filename : selected ? selected.name : "照片预览"}
                </Typography.Text>
                {selected && !task && <Tag>示例原图</Tag>}
              </Space>
            }
            extra={
              task ? (
                <UploadArea
                  compact
                  disabled={!connected || running || detecting}
                  onBusy={setUploading}
                />
              ) : selected ? (
                <Button
                  type="text"
                  icon={<CloseOutlined />}
                  onClick={() => {
                    setExample(null);
                    setError("");
                  }}
                >
                  关闭示例
                </Button>
              ) : undefined
            }
            styles={{ body: { padding: 0 } }}
          >
            {source ? (
              <>
                <div className="view-toolbar">
                  <Segmented
                    size="small"
                    aria-label="照片显示方式"
                    value={view}
                    onChange={(value) => setView(value as View)}
                    options={[
                      { value: "original", label: "原图" },
                      {
                        value: "compare",
                        label: "滑动对比",
                        disabled: !hasResult,
                      },
                      {
                        value: "result",
                        label: "修复结果",
                        disabled: !hasResult,
                      },
                      ...(hasResult && task?.stage1Url
                        ? [{ value: "stage", label: "增强前图" }]
                        : []),
                    ]}
                  />
                  <Checkbox
                    checked={showMask}
                    disabled={!maskUrl}
                    onChange={(event) => setShowMask(event.target.checked)}
                  >
                    显示检测选区
                  </Checkbox>
                </div>
                {view === "stage" && (
                  <Alert
                    type="info"
                    title="当前查看增强前的局部修复图"
                    banner
                    action={
                      <Button
                        type="link"
                        size="small"
                        onClick={() => setView("compare")}
                      >
                        返回对比
                      </Button>
                    }
                  />
                )}
                <PhotoCanvas
                  original={source}
                  result={
                    view === "compare" || view === "result"
                      ? task?.restoredUrl
                      : view === "stage"
                        ? task?.stage1Url
                        : undefined
                  }
                  compare={view === "compare"}
                  mask={maskUrl}
                  showMask={showMask}
                  width={task?.width || selected?.width}
                  height={task?.height || selected?.height}
                  zoom={zoom}
                  onMaskError={() => {
                    setShowMask(false);
                    setError("检测选区图片无法读取，请重新检测或检查服务。");
                  }}
                />
                <div className="canvas-footer">
                  <Typography.Text type="secondary">
                    {showMask ? (
                      <>
                        <span className="mask-legend" />
                        橙色为检测候选区域
                      </>
                    ) : (
                      `${task?.width || selected?.width} × ${task?.height || selected?.height} px`
                    )}
                  </Typography.Text>
                  <Space.Compact>
                    <Tooltip title="缩小">
                      <Button
                        size="small"
                        aria-label="缩小照片"
                        icon={<MinusOutlined />}
                        disabled={zoom !== "native" && zoom <= 0.5}
                        onClick={() =>
                          setZoom((z) =>
                            Math.max(
                              0.5,
                              (typeof z === "number" ? z : 1) - 0.25,
                            ),
                          )
                        }
                      />
                    </Tooltip>
                    <Button size="small" onClick={() => setZoom(1)}>
                      {zoom === "native"
                        ? "原尺寸"
                        : zoom === 1
                          ? "适应画布"
                          : `${Math.round(zoom * 100)}%`}
                    </Button>
                    <Tooltip title="放大">
                      <Button
                        size="small"
                        aria-label="放大照片"
                        icon={<PlusOutlined />}
                        disabled={typeof zoom === "number" && zoom >= 3}
                        onClick={() =>
                          setZoom((z) =>
                            Math.min(3, (typeof z === "number" ? z : 1) + 0.25),
                          )
                        }
                      />
                    </Tooltip>
                    <Tooltip title="原尺寸查看">
                      <Button
                        size="small"
                        aria-label="原尺寸查看"
                        icon={<ExpandOutlined />}
                        onClick={() =>
                          setZoom(zoom === "native" ? 1 : "native")
                        }
                      />
                    </Tooltip>
                  </Space.Compact>
                </div>
              </>
            ) : (
              <div className="empty-workspace">
                <UploadArea
                  disabled={!connected || exampleLoading || uploading}
                  onBusy={setUploading}
                  onUploaded={() => setExample(null)}
                />
              </div>
            )}
            {selected && !task && (
              <div className="example-notice">
                <Typography.Text type="secondary">
                  馆藏原图，用于体验处理流程。
                </Typography.Text>
                <Button
                  type="primary"
                  onClick={uploadExample}
                  loading={exampleLoading}
                  disabled={!connected || uploading}
                >
                  使用此示例
                </Button>
              </div>
            )}
            {running && (
              <div
                className="processing-panel"
                role="status"
                aria-live="polite"
              >
                <Typography.Text strong>{stageTitle}</Typography.Text>
                <Progress
                  percent={Math.round(task.progress)}
                  status="active"
                  size="small"
                />
                <Typography.Text type="secondary" className="control-hint">
                  进度表示当前阶段，处理时间随设备与照片尺寸变化。
                </Typography.Text>
              </div>
            )}
          </Card>
          {(error || task?.error) && (
            <Alert
              className="operation-alert"
              type="error"
              showIcon
              title={running ? "任务状态查询中断" : "操作未完成"}
              description={error || task?.error}
              action={
                running ? (
                  <Button
                    onClick={() => {
                      setError("");
                      resumeTask(task.id, onUpdate, onError);
                    }}
                  >
                    重新查询
                  </Button>
                ) : undefined
              }
            />
          )}
          {!task ? (
            <Card
              className="examples-card"
              size="small"
              title="示例照片"
              extra={
                <Typography.Text type="secondary" className="control-hint">
                  公有领域馆藏原图
                </Typography.Text>
              }
            >
              <div className="example-list">
                {examples.map((item, index) => (
                  <div key={item.src} className="example-item">
                    <img src={item.src} alt={item.name} />
                    <div>
                      <Typography.Text>{item.name}</Typography.Text>
                      <Typography.Text
                        type="secondary"
                        className="control-hint"
                      >
                        {item.meta}
                      </Typography.Text>
                      <Button
                        size="small"
                        disabled={exampleLoading || uploading}
                        onClick={() => {
                          setExample(index);
                          setZoom(1);
                          setError("");
                        }}
                      >
                        查看原图
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          ) : (
            <div className="result-details">
              <Typography.Text type="secondary">
                {hasResult
                  ? "请重点检查人脸、字迹和纹理，再决定是否保存结果。"
                    : !canProcess
                      ? "当前模式所需的服务能力不可用。"
                      : params.mode === "enhance_only"
                        ? "仅增强调整整张照片的明暗。"
                        : canDetect ? "可先预览检测选区，也可直接提交修复。" : "可提交当前修复模式。"}
              </Typography.Text>
              {hasResult && (
                <Space wrap>
                  {task.stage1Url && (
                    <Button
                      type="link"
                      size="small"
                      onClick={() =>
                        setView(view === "stage" ? "compare" : "stage")
                      }
                    >
                      {view === "stage" ? "返回对比" : "增强前图"}
                    </Button>
                  )}
                  {task.maskUrl && (
                    <Button
                      type="link"
                      size="small"
                      disabled={!connected}
                      onClick={() => setMaskPreviewOpen(true)}
                    >
                      实际掩膜
                    </Button>
                  )}
                </Space>
              )}
            </div>
          )}
          <Typography.Paragraph type="secondary" className="workspace-footnote">
            照片和任务记录保存在服务所在机器。删除历史记录时，图片文件保留。
          </Typography.Paragraph>
        </section>
        <aside aria-label="修复设置">
          <Card title="处理设置" className="settings-card">
            <Typography.Text strong className="settings-section-title">
              处理模式
            </Typography.Text>
            <ModeSelector disabled={running || detecting || uploading} />
            <Divider />
            <ParameterPanel disabled={running || detecting || uploading} />
            <Divider />
            <div className="detection-panel">
              <Typography.Text strong>检测区域</Typography.Text>
              <Typography.Paragraph type="secondary" className="control-hint">
                {params.mode === "enhance_only"
                  ? "仅增强模式直接调整明暗，无需检测。"
                  : "预览系统选中的疑似划痕，可隐藏选区。"}
              </Typography.Paragraph>
              <Button
                block
                icon={<ScanOutlined />}
                loading={detecting}
                disabled={
                  !task ||
                  running ||
                  uploading ||
                  !canDetect ||
                  params.mode === "enhance_only"
                }
                onClick={detect}
              >
                {mask ? "重新检测区域" : "预览检测区域"}
              </Button>
              {mask?.taskId === task?.id && mask && (
                <div className="coverage">
                  <Typography.Text>
                    候选面积占比：{mask.coverage.toFixed(2)}%
                  </Typography.Text>
                  <Typography.Text type="secondary" className="control-hint">
                    占比表示选区大小，质量以结果对比为准。
                  </Typography.Text>
                </div>
              )}
            </div>
            <Divider />
            <Space orientation="vertical" className="settings-actions">
              <Button
                type="primary"
                block
                icon={<PlayCircleOutlined />}
                loading={running}
                disabled={!task || running || detecting || uploading || !canProcess}
                onClick={restore}
              >
                {hasResult
                  ? "重新处理"
                  : task?.status === "error"
                    ? "重新发起修复"
                    : params.mode === "enhance_only"
                      ? "开始增强"
                      : "开始修复"}
              </Button>
              <Button
                block
                icon={<DownloadOutlined />}
                disabled={!connected || !hasResult}
                loading={downloading}
                onClick={download}
              >
                下载结果 PNG
              </Button>
              <Typography.Text type="secondary" className="control-hint">
                {!canProcess
                  ? "当前模式所需的服务能力不可用。"
                  : !task
                  ? "上传照片后即可开始。"
                  : hasResult
                    ? "下载文件保持原图尺寸。"
                    : "处理完成后可对比原图与结果。"}
              </Typography.Text>
            </Space>
          </Card>
        </aside>
      </div>
      <Modal
        title="实际掩膜"
        open={maskPreviewOpen && !!task?.maskUrl}
        onCancel={() => setMaskPreviewOpen(false)}
        width={900}
        footer={
          <Space>
            <Button href={task?.maskUrl} download="实际掩膜.png" icon={<DownloadOutlined />} disabled={!connected}>
              下载掩膜 PNG
            </Button>
            <Button type="primary" onClick={() => setMaskPreviewOpen(false)}>
              返回工作台
            </Button>
          </Space>
        }
      >
        {task?.maskUrl && (
          <img
            src={task.maskUrl}
            alt={`${task.filename}的实际掩膜`}
            style={{ display: "block", maxWidth: "100%", maxHeight: "65vh", margin: "0 auto" }}
            onError={() => { setMaskPreviewOpen(false); setError("实际掩膜图片无法读取，请检查服务。"); }}
          />
        )}
      </Modal>
    </div>
  );
}
