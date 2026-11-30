import { useEffect, useRef, useState } from "react";
import { Alert, Button, Upload, type UploadProps } from "antd";
import { InboxOutlined, UploadOutlined } from "@ant-design/icons";
import { useAppStore } from "@/store/useAppStore";
import { api } from "@/utils/api";
import { mapTask } from "@/utils/task";
export default function UploadArea({
  compact = false,
  disabled = false,
  onUploaded,
  onBusy,
}: {
  compact?: boolean;
  disabled?: boolean;
  onUploaded?: () => void;
  onBusy?: (busy: boolean) => void;
}) {
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const props: UploadProps = {
    name: "file",
    accept: ".jpg,.jpeg,.png,.bmp",
    multiple: false,
    maxCount: 1,
    showUploadList: false,
    disabled: disabled || uploading,
    beforeUpload: (file, files) => {
      if (files.length > 1) {
        setError("请每次选择一张照片。");
        return Upload.LIST_IGNORE;
      }
      if (!/\.(jpe?g|png|bmp)$/i.test(file.name)) {
        setError("请选择 JPG、JPEG、PNG 或 BMP 图片。");
        return Upload.LIST_IGNORE;
      }
      return true;
    },
    customRequest: (options) => {
      if (controller.current) return;
      const request = new AbortController();
      controller.current = request;
      setUploading(true);
      setError("");
      onBusy?.(true);
      void api
        .upload(options.file as File, request.signal)
        .then((task) => {
          if (request.signal.aborted) return;
          useAppStore.getState().setCurrentTask(mapTask(task));
          options.onSuccess?.(task);
          onUploaded?.();
        })
        .catch((cause) => {
          if (request.signal.aborted) return;
          const message =
            cause instanceof Error ? cause.message : "上传失败，请重试。";
          setError(message);
          options.onError?.(new Error(message));
        })
        .finally(() => {
          controller.current = null;
          if (!request.signal.aborted) {
            setUploading(false);
            onBusy?.(false);
          }
        });
      return { abort: () => request.abort() };
    },
  };
  return (
    <div className={compact ? "upload-compact" : "upload-main"}>
      {compact ? (
        <Upload {...props}>
          <Button
            icon={<UploadOutlined />}
            loading={uploading}
            disabled={disabled}
          >
            {uploading ? "正在上传" : "更换照片"}
          </Button>
        </Upload>
      ) : (
        <Upload.Dragger {...props}>
          <p className="ant-upload-drag-icon">
            <InboxOutlined />
          </p>
          <p className="ant-upload-text">
            {uploading ? "正在上传照片" : "点击选择照片，或将照片拖入此处"}
          </p>
          <p className="ant-upload-hint">
            支持 JPG、JPEG、PNG、BMP，每次处理一张照片。
          </p>
          <p className="ant-upload-hint">
            照片方向自动校正，预览与处理保持一致。
          </p>
        </Upload.Dragger>
      )}
      {error && (
        <Alert type="error" title={error} showIcon className="upload-alert" />
      )}
    </div>
  );
}
