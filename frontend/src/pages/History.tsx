import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Alert,
  Button,
  Card,
  Empty,
  Grid,
  Image,
  Input,
  Modal,
  Select,
  Space,
  Table,
  Tag,
  Tooltip,
  Typography,
} from "antd";
import type { TableProps } from "antd";
import {
  ArrowLeftOutlined,
  DeleteOutlined,
  DownloadOutlined,
  PictureOutlined,
  PlusOutlined,
  ReloadOutlined,
} from "@ant-design/icons";
import { useAppStore, type TaskInfo } from "@/store/useAppStore";
import { api } from "@/utils/api";
import { mapTask, isTaskRunning } from "@/utils/task";
import { downloadImage } from "@/utils/download";
import { useTaskPolling } from "@/hooks/useApi";
import "./History.css";

type Filter = "all" | "completed" | "active" | "error" | "idle";
type DeleteSelection = { tasks: TaskInfo[]; retained: number };
const modeLabels = {
  quick: "快速修复",
  fine: "自定义修复",
  enhance_only: "仅增强",
};
const statusLabels = {
  idle: "未处理",
  uploading: "上传中",
  pending: "等待处理",
  detecting: "检测中",
  processing: "处理中",
  completed: "已完成",
  error: "处理失败",
};
const isActive = (task: TaskInfo) =>
  isTaskRunning(task.status) || task.status === "uploading";
const errorMessage = (error: unknown) =>
  error instanceof Error ? error.message : "请求失败，请重试。";

function dateLabel(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "时间未提供"
    : date.toLocaleString("zh-CN", {
        timeZone: "Asia/Shanghai",
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      });
}

function PhotoThumbnail({ task }: { task: TaskInfo }) {
  const [failed, setFailed] = useState(false);
  const source = task.restoredUrl || task.originalUrl;
  useEffect(() => setFailed(false), [source]);
  return source && !failed ? (
    <Image
      src={source}
      alt={task.filename}
      width={64}
      height={52}
      preview={false}
      onError={() => setFailed(true)}
      className="history-thumbnail"
    />
  ) : (
    <div className="history-thumbnail-fallback" aria-label="无法读取照片">
      <PictureOutlined />
    </div>
  );
}

export default function History() {
  const {
    history,
    setHistory,
    setCurrentTask,
    setParams,
    removeFromHistory,
    upsertTask,
  } = useAppStore();
  const navigate = useNavigate();
  const screens = Grid.useBreakpoint();
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [refreshKey, setRefreshKey] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [actionError, setActionError] = useState("");
  const [pollingErrors, setPollingErrors] = useState<Record<string, string>>(
    {},
  );
  const [notice, setNotice] = useState("");
  const [selection, setSelection] = useState<DeleteSelection | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [downloading, setDownloading] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    const load = async () => {
      try {
        const { tasks } = await api.getHistory();
        if (!active) return;
        setHistory(tasks.map(mapTask));
        setLoadError("");
        setPollingErrors({});
      } catch (cause) {
        if (active) setLoadError(errorMessage(cause));
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, [setHistory, refreshKey]);

  useTaskPolling(
    history.filter((task) => isTaskRunning(task.status)).map((task) => task.id),
    (task) => {
      upsertTask(mapTask(task));
      setPollingErrors((previous) => {
        if (!(task.id in previous)) return previous;
        const next = { ...previous };
        delete next[task.id];
        return next;
      });
    },
    (message, id) =>
      setPollingErrors((previous) => ({ ...previous, [id]: message })),
  );

  const matchesStatus = (task: TaskInfo) =>
    filter === "all" ||
    (filter === "active" ? isActive(task) : task.status === filter);
  const filtered = history.filter(
    (task) =>
      task.filename.toLowerCase().includes(search.trim().toLowerCase()) &&
      matchesStatus(task),
  );
  const removable = filtered.filter((task) => !isActive(task));
  const activeCount = history.filter(isActive).length;
  const pollingError = [...new Set(Object.values(pollingErrors))].join("；");

  const openTask = (task: TaskInfo) => {
    setCurrentTask(task);
    setParams(task.params);
    navigate("/");
  };

  const download = async (task: TaskInfo) => {
    if (!task.restoredUrl || downloading) return;
    setDownloading(task.id);
    setActionError("");
    try {
      await downloadImage(task.restoredUrl, task.filename);
    } catch (cause) {
      setActionError(errorMessage(cause));
    } finally {
      setDownloading(null);
    }
  };

  const deleteSelected = async () => {
    if (!selection || deleting) return;
    setDeleting(true);
    setNotice("");
    setActionError("");
    const results = await Promise.allSettled(
      selection.tasks.map((task) => api.deleteHistory(task.id)),
    );
    let deletedCount = 0;
    const failures: string[] = [];
    results.forEach((result, index) => {
      if (result.status === "fulfilled") {
        removeFromHistory(selection.tasks[index].id);
        deletedCount++;
      } else failures.push(errorMessage(result.reason));
    });
    if (deletedCount)
      setNotice(`已删除 ${deletedCount} 条记录，图片文件保留在本地。`);
    if (failures.length)
      setActionError(
        `${failures.length} 条记录无法删除：${[...new Set(failures)].join("；")}`,
      );
    setDeleting(false);
    setSelection(null);
  };

  const taskStatus = (task: TaskInfo) => (
    <Space orientation="vertical" size={4}>
      <Tag
        color={
          task.status === "completed"
            ? "success"
            : task.status === "error"
              ? "error"
              : isActive(task)
                ? "processing"
                : "default"
        }
      >
        {statusLabels[task.status]}
      </Tag>
      {isActive(task) && (
        <Typography.Text type="secondary">
          {Math.round(task.progress)}%
        </Typography.Text>
      )}
    </Space>
  );

  const taskActions = (task: TaskInfo) => (
    <Space size={4}>
      <Button
        type="link"
        className="history-open-button"
        onClick={() => openTask(task)}
      >
        {task.status === "error"
          ? "重新处理"
          : task.status === "idle"
            ? "开始修复"
            : "查看"}
      </Button>
      {task.status === "completed" && task.restoredUrl && (
        <Tooltip title="下载原尺寸 PNG">
          <Button
            type="text"
            aria-label={`下载 ${task.filename}`}
            icon={<DownloadOutlined />}
            loading={downloading === task.id}
            disabled={!!downloading && downloading !== task.id}
            onClick={() => void download(task)}
          />
        </Tooltip>
      )}
      <Tooltip
        title={isActive(task) ? "等待或处理中的任务不可删除" : "删除记录"}
      >
        <Button
          type="text"
          danger
          aria-label={`删除 ${task.filename} 的记录`}
          icon={<DeleteOutlined />}
          disabled={isActive(task) || deleting || loading}
          onClick={() => setSelection({ tasks: [task], retained: 0 })}
        />
      </Tooltip>
    </Space>
  );

  const columns: TableProps<TaskInfo>["columns"] = [
    {
      title: "照片",
      dataIndex: "filename",
      key: "photo",
      width: screens.sm ? 300 : undefined,
      render: (_, task) => (
        <Space align="start" size={12} className="history-photo-cell">
          <PhotoThumbnail task={task} />
          <div className="history-photo-details">
            <Typography.Link
              onClick={() => openTask(task)}
              ellipsis
              title={task.filename}
            >
              {task.filename}
            </Typography.Link>
            <Typography.Text type="secondary">
              {task.width && task.height
                ? `${task.width} × ${task.height} px`
                : "原尺寸照片"}
            </Typography.Text>
            <div className="history-mobile-details">
              <Typography.Text type="secondary">
                {modeLabels[task.mode]}
              </Typography.Text>
              <Typography.Text type="secondary">
                {dateLabel(task.createdAt)}
              </Typography.Text>
            </div>
            {task.status === "error" && task.error && (
              <Tooltip title={task.error}>
                <Typography.Text
                  type="danger"
                  ellipsis
                  className="history-task-error"
                >
                  {task.error}
                </Typography.Text>
              </Tooltip>
            )}
            {!screens.sm && (
              <Space orientation="vertical" size={4}>
                {taskStatus(task)}
                {taskActions(task)}
              </Space>
            )}
          </div>
        </Space>
      ),
    },
    {
      title: "处理模式",
      dataIndex: "mode",
      key: "mode",
      width: 120,
      responsive: ["lg"],
      render: (mode) => modeLabels[mode as TaskInfo["mode"]],
    },
    {
      title: "创建时间",
      dataIndex: "createdAt",
      key: "createdAt",
      width: 175,
      responsive: ["lg"],
      render: (value) => dateLabel(value),
    },
    {
      title: "任务状态",
      dataIndex: "status",
      key: "status",
      width: 120,
      responsive: ["sm"],
      render: (_, task) => taskStatus(task),
    },
    {
      title: "操作",
      key: "actions",
      width: 180,
      responsive: ["sm"],
      render: (_, task) => taskActions(task),
    },
  ];

  return (
    <div className="history-page">
      <Button
        type="link"
        className="page-back"
        icon={<ArrowLeftOutlined />}
        onClick={() => navigate("/")}
      >
        返回工作台
      </Button>
      <div className="history-page-header">
        <div>
          <Typography.Title level={3}>历史记录</Typography.Title>
          <Typography.Text type="secondary">
            查看处理状态，对比照片并下载修复结果。
          </Typography.Text>
        </div>
        <Button
          type="primary"
          icon={<PlusOutlined />}
          onClick={() => {
            setCurrentTask(null);
            navigate("/");
          }}
        >
          修复新照片
        </Button>
      </div>

      <Space orientation="vertical" size={16} className="history-content">
        {loadError && (
          <Alert
            type="error"
            showIcon
            title="读取历史记录失败"
            description={loadError}
            action={
              <Button
                size="small"
                onClick={() => setRefreshKey((key) => key + 1)}
              >
                重新读取
              </Button>
            }
          />
        )}
        {pollingError && (
          <Alert
            type="warning"
            showIcon
            title="任务状态暂时无法刷新"
            description={pollingError}
          />
        )}
        {actionError && (
          <Alert
            type="error"
            showIcon
            title={actionError}
            closable
            onClose={() => setActionError("")}
          />
        )}
        {notice && (
          <Alert
            type="success"
            showIcon
            title={notice}
            closable
            onClose={() => setNotice("")}
          />
        )}

        <Card className="history-card">
          <div className="history-toolbar">
            <Space wrap size={12} className="history-filters">
              <Input.Search
                aria-label="按文件名搜索"
                allowClear
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="搜索照片文件名"
                className="history-search"
              />
              <Select<Filter>
                aria-label="按任务状态筛选"
                value={filter}
                onChange={setFilter}
                className="history-status-filter"
                options={[
                  { value: "all", label: "全部状态" },
                  { value: "completed", label: "已完成" },
                  { value: "active", label: "进行中" },
                  { value: "error", label: "处理失败" },
                  { value: "idle", label: "未处理" },
                ]}
              />
            </Space>
            <Space wrap size={8}>
              <Button
                icon={<ReloadOutlined />}
                loading={loading}
                onClick={() => setRefreshKey((key) => key + 1)}
              >
                刷新
              </Button>
              <Button
                danger
                icon={<DeleteOutlined />}
                disabled={!removable.length || deleting || loading}
                onClick={() =>
                  setSelection({
                    tasks: removable,
                    retained: filtered.length - removable.length,
                  })
                }
              >
                清空当前列表
              </Button>
            </Space>
          </div>
          <Table<TaskInfo>
            rowKey="id"
            columns={columns}
            dataSource={filtered}
            loading={loading}
            pagination={false}
            tableLayout="fixed"
            scroll={screens.sm ? { x: 600 } : undefined}
            locale={{
              emptyText: (
                <Empty
                  image={Empty.PRESENTED_IMAGE_SIMPLE}
                  description={
                    loadError
                      ? "无法读取修复记录"
                      : history.length
                        ? "没有符合条件的记录"
                        : "暂无修复记录"
                  }
                >
                  {history.length ? (
                    <Button
                      onClick={() => {
                        setSearch("");
                        setFilter("all");
                      }}
                    >
                      查看全部记录
                    </Button>
                  ) : (
                    !loadError && (
                      <Button
                        type="primary"
                        onClick={() => {
                          setCurrentTask(null);
                          navigate("/");
                        }}
                      >
                        上传照片
                      </Button>
                    )
                  )}
                </Empty>
              ),
            }}
          />
          <div className="history-table-footer">
            <Typography.Text type="secondary">
              共 {filtered.length} 条记录，显示最近 50 条
            </Typography.Text>
            <Typography.Text type="secondary">
              {activeCount
                ? "进行中的任务自动刷新，结束后可删除。"
                : "删除记录时，原图和结果文件保留在本地。"}
            </Typography.Text>
          </div>
        </Card>
      </Space>

      <Modal
        title={
          selection?.tasks.length === 1
            ? "删除这条记录？"
            : "清空当前列表中的记录？"
        }
        open={!!selection}
        onCancel={() => {
          if (!deleting) setSelection(null);
        }}
        onOk={() => void deleteSelected()}
        okText="删除记录"
        cancelText="保留记录"
        okButtonProps={{ danger: true }}
        confirmLoading={deleting}
        cancelButtonProps={{ disabled: deleting }}
        closable={!deleting}
        keyboard={!deleting}
        mask={{ closable: !deleting }}
        footer={(_, { OkBtn, CancelBtn }) => (
          <Space wrap>
            <Button
              disabled={deleting}
              onClick={() => {
                setSelection(null);
                navigate("/");
              }}
            >
              返回工作台
            </Button>
            <CancelBtn />
            <OkBtn />
          </Space>
        )}
      >
        <Typography.Paragraph>
          {selection?.tasks.length === 1
            ? `「${selection.tasks[0].filename}」的任务记录从历史列表中删除。`
            : `当前筛选列表中的 ${selection?.tasks.length || 0} 条可删除记录从历史列表中移除。`}
        </Typography.Paragraph>
        <Typography.Paragraph>原图和结果图片保留在本地。</Typography.Paragraph>
        {!!selection?.retained && (
          <Alert
            type="info"
            showIcon
            title={`${selection.retained} 个等待或处理中的任务保留。`}
          />
        )}
      </Modal>
    </div>
  );
}
