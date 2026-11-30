import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import {
  Alert,
  Badge,
  Button,
  Descriptions,
  Layout,
  Menu,
  Modal,
  Space,
  Steps,
  Typography,
} from "antd";
import {
  CameraOutlined,
  HistoryOutlined,
  InfoCircleOutlined,
  PictureOutlined,
  QuestionCircleOutlined,
  ReloadOutlined,
} from "@ant-design/icons";
import { useServiceStatus } from "@/hooks/useServiceStatus";
const { Text, Paragraph } = Typography;
export default function Header() {
  const location = useLocation();
  const navigate = useNavigate();
  const { status, connected, checking, checked, capabilitiesKnown, canEnhance, canDetect, canRestore, refresh } = useServiceStatus();
  const [panel, setPanel] = useState<"help" | "status" | null>(null);
  const allCapabilities = canEnhance && canDetect && canRestore;
  const connectionLabel = connected ? "已连接" : !checked && checking ? "检查中" : "未连接";
  const serviceLabel = !connected
    ? !checked && checking ? "检查服务连接" : "服务未连接"
    : !capabilitiesKnown ? "能力状态未知"
      : allCapabilities ? "服务已连接"
        : canEnhance && !canDetect && !canRestore ? "仅增强可用"
          : canEnhance || canDetect || canRestore ? "部分功能可用" : "处理功能不可用";
  return (
    <>
      <Layout.Header className="app-header">
        <Link to="/" className="app-brand">
          <CameraOutlined />
          <strong>尘拂光回</strong>
          <Text type="secondary" className="brand-description">
            老照片修复
          </Text>
        </Link>
        <Menu
          mode="horizontal"
          className="app-menu"
          selectedKeys={[location.pathname.replace(/[/]+$/, "") === "/history" ? "/history" : "/"]}
          onClick={({ key }) => navigate(key)}
          items={[
            { key: "/", icon: <PictureOutlined />, label: "修复工作台" },
            { key: "/history", icon: <HistoryOutlined />, label: "历史记录" },
          ]}
        />
        <Space size={4} className="header-tools">
          <Button
            type="text"
            icon={<QuestionCircleOutlined />}
            onClick={() => setPanel("help")}
            aria-label="使用指南"
          >
            <span className="header-tool-label">使用指南</span>
          </Button>
          <Button
            type="text"
            onClick={() => setPanel("status")}
            aria-label="服务状态"
          >
            <Badge
              status={!checked && checking ? "processing" : connected ? allCapabilities ? "success" : "warning" : "default"}
            />
            <span className="header-tool-label">
              {serviceLabel}
            </span>
            <InfoCircleOutlined />
          </Button>
        </Space>
      </Layout.Header>
      <Modal
        title={panel === "help" ? "使用指南" : "服务状态"}
        open={panel !== null}
        onCancel={() => setPanel(null)}
        footer={
          <Space>
            <Button onClick={() => setPanel(null)}>关闭</Button>
            <Button type="primary" onClick={() => { setPanel(null); navigate("/"); }}>
              返回工作台
            </Button>
          </Space>
        }
        width={560}
      >
        {panel === "help" ? (
          <>
            <Paragraph type="secondary">
              上传一张照片，检查处理结果后下载。
            </Paragraph>
            <Steps
              orientation="vertical"
              current={-1}
              items={[
                {
                  title: "上传照片",
                  content:
                    "支持 JPG、JPEG、PNG 和 BMP。预览使用校正方向后的工作副本。",
                },
                {
                  title: "选择处理方式",
                  content:
                    "快速修复采用默认设置；自定义修复可调整温和增强和效果比例；仅增强调整整张照片的明暗。",
                },
                {
                  title: "对比与下载",
                  content:
                    "拖动对比滑块，在相同位置检查人脸、字迹和纹理，结果以原尺寸 PNG 下载。",
                },
              ]}
            />
            <Paragraph className="dialog-note">
              局部修复仅写入检测选区。开启温和增强时，亮度与反差调整同时影响选区外区域。
            </Paragraph>
          </>
        ) : (
          <>
            <Descriptions
              column={1}
              bordered
              size="small"
              items={[
                {
                  key: "connection",
                  label: "服务连接",
                  children: connectionLabel,
                },
                {
                  key: "active",
                  label: "活动任务",
                  children: status?.active_tasks ?? "—",
                },
                {
                  key: "cuda",
                  label: "CUDA 可用性",
                  children: status
                    ? status.cuda_available
                      ? "可用"
                      : "不可用"
                    : "—",
                },
                { key: "queue", label: "执行方式", children: "单进程串行处理" },
                { key: "enhancement", label: "照片增强", children: capabilitiesKnown ? canEnhance ? "可用" : "不可用" : "未知" },
                { key: "detection", label: "自动检测文件", children: capabilitiesKnown ? canDetect ? "齐全" : "未就绪" : "未知" },
                { key: "restoration", label: "自动修复文件", children: capabilitiesKnown ? canRestore ? "齐全" : "未就绪" : "未知" },
                {
                  key: "storage",
                  label: "图片与记录",
                  children: "保存在服务所在机器",
                },
              ]}
            />
            {status?.model_issues?.length ? <Alert type="warning" showIcon title="模型文件检查" description={<ul>{status.model_issues.map(issue => <li key={issue}>{issue}</li>)}</ul>} style={{ marginTop: 16, overflowWrap: "anywhere" }} /> : null}
            <Paragraph type="secondary" className="dialog-note">
              {connected
                ? capabilitiesKnown
                  ? "文件状态仅表示运行文件就绪，处理质量以实际结果为准。"
                  : "服务未返回完整能力信息，检测、增强和修复不可用。请检查服务接口。"
                : !checked && checking
                  ? "服务连接与处理能力尚未确认。"
                  : "当前无法连接处理服务。开发环境通过 /api 连接本地 5000 端口。"}
            </Paragraph>
            <Button
              icon={<ReloadOutlined />}
              loading={checking}
              onClick={refresh}
            >
              检查连接
            </Button>
          </>
        )}
      </Modal>
    </>
  );
}
