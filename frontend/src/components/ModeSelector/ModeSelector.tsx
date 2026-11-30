import { Radio, Typography } from "antd";
import { useAppStore, type RestoreMode } from "@/store/useAppStore";
const modes = [
  {
    value: "quick",
    label: "快速修复",
    description: "自动检测与修复，使用默认设置。",
  },
  {
    value: "fine",
    label: "自定义修复",
    description: "调整温和增强开关与效果比例。",
  },
  {
    value: "enhance_only",
    label: "仅增强",
    description: "调整全图明暗，保留照片原尺寸。",
  },
] as const;
export default function ModeSelector({
  disabled = false,
}: {
  disabled?: boolean;
}) {
  const { params, setParams } = useAppStore();
  const choose = (mode: RestoreMode) =>
    setParams(
      mode === "fine"
        ? { mode }
        : { mode, mildEnhancement: true, blendFactor: 1 },
    );
  return (
    <Radio.Group
      className="mode-options"
      value={params.mode}
      onChange={(e) => choose(e.target.value)}
      disabled={disabled}
    >
      {modes.map((mode) => (
        <Radio key={mode.value} value={mode.value}>
          <span className="mode-label">{mode.label}</span>
          <Typography.Text type="secondary" className="mode-description">
            {mode.description}
          </Typography.Text>
        </Radio>
      ))}
    </Radio.Group>
  );
}
