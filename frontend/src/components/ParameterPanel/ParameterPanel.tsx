import { useAppStore } from "@/store/useAppStore";
import { RotateCcw } from "lucide-react";

const sliders = [
  { key: "blendFactor" as const, label: "效果比例", min: 0, max: 1, step: 0.01 },
];

export default function ParameterPanel() {
  const { params, setParams, resetParams } = useAppStore();

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-ivory">参数调节</h3>
        <button
          onClick={resetParams}
          className="flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-ivory-dim transition-colors hover:bg-dark-700 hover:text-ivory"
        >
          <RotateCcw className="h-3 w-3" />
          重置
        </button>
      </div>

      <div className="space-y-4">
        {sliders.map(({ key, label, min, max, step }) => (
          <div key={key}>
            <div className="mb-1.5 flex items-center justify-between">
              <label className="text-xs font-medium text-ivory-muted">
                {label}
              </label>
              <span className="rounded bg-dark-700 px-1.5 py-0.5 font-mono text-xs text-amber-accent">
                {params[key]}
              </span>
            </div>
            <input
              type="range"
              min={min}
              max={max}
              step={step}
              value={params[key]}
              onChange={(e) =>
                setParams({ [key]: parseFloat(e.target.value) })
              }
            />
          </div>
        ))}

        <label className="flex items-center gap-2 text-sm text-ivory-muted">
          <input type="checkbox" checked={params.mildEnhancement}
            disabled={params.mode === "enhance_only"}
            onChange={(event) => setParams({ mildEnhancement: event.target.checked })} />
          修复后温和增强
        </label>
        <p className="text-xs text-ivory-dim">仅增强模式只调整亮度与反差。效果比例为 0 时保留原图。</p>
      </div>
    </div>
  );
}
