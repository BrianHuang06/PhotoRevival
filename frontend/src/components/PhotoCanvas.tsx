import { useEffect, useRef, useState } from "react";
import { Empty } from "antd";
import CompareSlider from "@/components/CompareSlider/CompareSlider";
interface Props {
  original: string;
  result?: string;
  mask?: string;
  showMask?: boolean;
  compare?: boolean;
  width?: number;
  height?: number;
  zoom: number | "native";
  onMaskError?: () => void;
}
export default function PhotoCanvas({
  original,
  result,
  mask,
  showMask,
  compare,
  width,
  height,
  zoom,
  onMaskError,
}: Props) {
  const viewport = useRef<HTMLDivElement>(null);
  const [bounds, setBounds] = useState({ width: 800, height: 540 });
  const [natural, setNatural] = useState({
    width: width || 1400,
    height: height || 1016,
  });
  const [overlay, setOverlay] = useState<string>();
  const [imageError, setImageError] = useState(false);
  const maskError = useRef(onMaskError);
  useEffect(() => {
    maskError.current = onMaskError;
  }, [onMaskError]);
  useEffect(() => setImageError(false), [result, compare]);
  useEffect(() => {
    const element = viewport.current;
    if (!element) return;
    const observer = new ResizeObserver((entries) =>
      setBounds({
        width: entries[0].contentRect.width,
        height: entries[0].contentRect.height,
      }),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    setImageError(false);
    const image = new Image();
    image.onload = () =>
      setNatural({ width: image.naturalWidth, height: image.naturalHeight });
    image.onerror = () => setImageError(true);
    image.src = original;
    return () => {
      image.onload = null;
      image.onerror = null;
    };
  }, [original]);
  useEffect(() => {
    setOverlay(undefined);
    if (!mask || !showMask) return;
    let cancelled = false;
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.onload = () => {
      if (cancelled) return;
      try {
        const canvas = document.createElement("canvas");
        canvas.width = image.width;
        canvas.height = image.height;
        const context = canvas.getContext("2d");
        if (!context) throw new Error("Canvas unavailable");
        context.drawImage(image, 0, 0);
        const pixels = context.getImageData(0, 0, image.width, image.height);
        for (let i = 0; i < pixels.data.length; i += 4) {
          const alpha = pixels.data[i] > 127 ? 155 : 0;
          pixels.data[i] = 226;
          pixels.data[i + 1] = 111;
          pixels.data[i + 2] = 72;
          pixels.data[i + 3] = alpha;
        }
        context.putImageData(pixels, 0, 0);
        setOverlay(canvas.toDataURL());
      } catch {
        maskError.current?.();
      }
    };
    image.onerror = () => {
      if (!cancelled) maskError.current?.();
    };
    image.src = mask;
    return () => {
      cancelled = true;
      image.onload = null;
      image.onerror = null;
    };
  }, [mask, showMask]);
  const fit = Math.min(
    bounds.width - 48,
    ((bounds.height - 48) * natural.width) / natural.height,
  );
  const imageWidth =
    zoom === "native" ? natural.width : Math.max(80, fit * zoom);
  return (
    <div ref={viewport} className="photo-viewport">
      <div className="photo-scroll-area">
        {imageError ? (
          <div className="image-error">
            <Empty description="图片无法读取，请检查文件或服务连接。" />
          </div>
        ) : (
          <div
            className="image-surface"
            style={{
              width: imageWidth,
              aspectRatio: `${natural.width} / ${natural.height}`,
            }}
          >
            {compare && result ? (
              <CompareSlider
                beforeSrc={original}
                afterSrc={result}
                onError={() => setImageError(true)}
              />
            ) : (
              <img
                className="canvas-photo"
                src={result || original}
                alt={result ? "处理后的照片" : "照片原图"}
                draggable={false}
                onError={() => setImageError(true)}
              />
            )}
            {overlay && showMask && (
              <img
                className="mask-overlay"
                src={overlay}
                alt="橙色标记为系统选择的疑似划痕区域"
              />
            )}
          </div>
        )}
      </div>
    </div>
  );
}
