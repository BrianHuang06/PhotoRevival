import {
  DEFAULT_PARAMS,
  type RestoreMode,
  type TaskInfo,
  type TaskStatus,
} from "@/store/useAppStore";
import type { TaskInfo as ApiTaskInfo } from "@/utils/api";

const modes: RestoreMode[] = ["quick", "fine", "enhance_only"];
const statuses: TaskStatus[] = [
  "idle",
  "uploading",
  "pending",
  "detecting",
  "processing",
  "completed",
  "error",
];

export function isTaskRunning(status: string): boolean {
  return (
    status === "pending" || status === "detecting" || status === "processing"
  );
}

export function mapTask(task: ApiTaskInfo): TaskInfo {
  const mode = modes.includes(task.mode as RestoreMode)
    ? (task.mode as RestoreMode)
    : DEFAULT_PARAMS.mode;
  const status = statuses.includes(task.status as TaskStatus)
    ? (task.status as TaskStatus)
    : "error";
  return {
    id: task.id,
    filename: task.filename,
    originalUrl: task.original_url,
    restoredUrl: task.restored_url || task.result_url || undefined,
    maskUrl: task.mask_url || undefined,
    stage1Url: task.stage1_url || undefined,
    mode,
    status,
    progress: Number.isFinite(task.progress)
      ? Math.min(100, Math.max(0, task.progress))
      : 0,
    createdAt: task.created_at,
    params: {
      mode,
      mildEnhancement:
        task.params?.mildEnhancement ?? DEFAULT_PARAMS.mildEnhancement,
      strength: task.params?.strength ?? DEFAULT_PARAMS.strength,
      guidanceScale: task.params?.guidanceScale ?? DEFAULT_PARAMS.guidanceScale,
      steps: task.params?.steps ?? DEFAULT_PARAMS.steps,
      seed: task.params?.seed ?? DEFAULT_PARAMS.seed,
      blendFactor: task.params?.blendFactor ?? DEFAULT_PARAMS.blendFactor,
    },
    width: task.width,
    height: task.height,
    fileSize: task.file_size,
    error: task.error,
  };
}
