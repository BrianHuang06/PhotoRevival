import { useRef, useState } from "react";
import { SwapOutlined } from "@ant-design/icons";
interface Props {
  beforeSrc: string;
  afterSrc: string;
  beforeLabel?: string;
  afterLabel?: string;
  onError?: () => void;
}
export default function CompareSlider({
  beforeSrc,
  afterSrc,
  beforeLabel = "原图",
  afterLabel = "修复结果",
  onError,
}: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState(50);
  const update = (clientX: number) => {
    const bounds = ref.current?.getBoundingClientRect();
    if (bounds)
      setPosition(
        Math.max(
          0,
          Math.min(100, ((clientX - bounds.left) / bounds.width) * 100),
        ),
      );
  };
  return (
    <div className="compare-slider" ref={ref}>
      <img
        src={afterSrc}
        alt={afterLabel}
        draggable={false}
        onError={onError}
      />
      <div
        className="compare-before"
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
      >
        <img
          src={beforeSrc}
          alt={beforeLabel}
          draggable={false}
          onError={onError}
        />
      </div>
      <div className="comparison-line" style={{ left: `${position}%` }}>
        <span>
          <SwapOutlined />
        </span>
      </div>
      <div className="comparison-label before">{beforeLabel}</div>
      <div className="comparison-label after">{afterLabel}</div>
      <div
        className="comparison-hitarea"
        role="slider"
        tabIndex={0}
        aria-label="原图与修复结果对比位置"
        aria-valuenow={Math.round(position)}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuetext={`原图显示 ${Math.round(position)}%`}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          update(e.clientX);
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) update(e.clientX);
        }}
        onPointerUp={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId))
            e.currentTarget.releasePointerCapture(e.pointerId);
        }}
        onKeyDown={(e) => {
          if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) {
            e.preventDefault();
            setPosition((v) =>
              e.key === "Home"
                ? 0
                : e.key === "End"
                  ? 100
                  : Math.max(
                      0,
                      Math.min(100, v + (e.key === "ArrowRight" ? 2 : -2)),
                    ),
            );
          }
        }}
      />
    </div>
  );
}
