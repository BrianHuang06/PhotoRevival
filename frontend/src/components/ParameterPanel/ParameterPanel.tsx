import {
  Button,
  Descriptions,
  Flex,
  Form,
  Slider,
  Switch,
  Typography,
} from "antd";
import { ReloadOutlined } from "@ant-design/icons";
import { useAppStore } from "@/store/useAppStore";
export default function ParameterPanel({
  disabled = false,
}: {
  disabled?: boolean;
}) {
  const { params, setParams } = useAppStore();
  if (params.mode !== "fine")
    return (
      <div className="parameter-panel">
        <Descriptions
          column={1}
          size="small"
          items={[
            { key: "enhance", label: "温和增强", children: "开启" },
            { key: "blend", label: "效果比例", children: "100%" },
          ]}
        />
        <Typography.Paragraph type="secondary" className="control-hint">
          {params.mode === "enhance_only"
            ? "调整整张照片的亮度与反差。"
            : "自定义修复可调节以上设置。"}
        </Typography.Paragraph>
      </div>
    );
  return (
    <Form layout="vertical" className="parameter-panel" disabled={disabled}>
      <Flex
        justify="space-between"
        align="center"
        className="settings-section-title"
      >
        <Typography.Text strong>效果设置</Typography.Text>
        <Button
          type="link"
          size="small"
          icon={<ReloadOutlined />}
          disabled={disabled}
          onClick={() => setParams({ mildEnhancement: true, blendFactor: 1 })}
        >
          重置
        </Button>
      </Flex>
      <Form.Item label="温和增强">
        <Switch
          aria-label="温和增强"
          checked={params.mildEnhancement}
          onChange={(mildEnhancement) => setParams({ mildEnhancement })}
          checkedChildren="开"
          unCheckedChildren="关"
          disabled={disabled}
        />
        <Typography.Text type="secondary" className="switch-description">
          调整整张照片的明暗
        </Typography.Text>
      </Form.Item>
      <Form.Item
        label={
          <Flex justify="space-between" className="slider-label">
            <span>效果比例</span>
            <Typography.Text>
              {Math.round(params.blendFactor * 100)}%
            </Typography.Text>
          </Flex>
        }
      >
        <Slider
          min={0}
          max={100}
          step={1}
          value={Math.round(params.blendFactor * 100)}
          onChange={(value) => setParams({ blendFactor: value / 100 })}
          tooltip={{ formatter: (value) => `${value}%` }}
          disabled={disabled}
        />
        <Flex justify="space-between">
          <Typography.Text type="secondary" className="control-hint">
            保留原图
          </Typography.Text>
          <Typography.Text type="secondary" className="control-hint">
            完整效果
          </Typography.Text>
        </Flex>
      </Form.Item>
      <Typography.Paragraph type="secondary" className="control-hint">
        {params.blendFactor === 0
          ? "效果比例为 0%，输出与工作副本逐像素一致。"
          : params.mildEnhancement
            ? "温和增强同时影响检测选区外的明暗。"
            : "增强已关闭，局部修复仅写入检测选区。"}
      </Typography.Paragraph>
    </Form>
  );
}
