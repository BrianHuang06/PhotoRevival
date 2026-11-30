const API_BASE = "/api";

export interface TaskInfo {
  id: string;
  filename: string;
  original_url: string;
  restored_url?: string;
  result_url?: string;
  mask_url?: string;
  stage1_url?: string;
  mode: string;
  status: string;
  progress: number;
  created_at: string;
  width?: number;
  height?: number;
  file_size?: number;
  error?: string;
  params?: Partial<RestoreParams>;
}

export interface RestoreParams {
  mode: string;
  mildEnhancement: boolean;
  strength: number;
  guidanceScale: number;
  steps: number;
  seed: number;
  blendFactor: number;
}

export interface ServerStatus {
  status: string;
  pipeline_loaded: boolean;
  active_tasks: number;
  cuda_available: boolean;
  capabilities?: { enhancement: boolean; detection: boolean; restoration: boolean };
  model_issues?: string[];
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const headers = new Headers(options?.headers);
  headers.set("Accept", "application/json");
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  const content = await res.text();
  let body: unknown;
  try {
    body = JSON.parse(content);
  } catch {
    throw new ApiError(
      res.ok
        ? "服务未返回有效数据，请检查修复服务连接。"
        : `服务请求失败（HTTP ${res.status}），请检查修复服务连接。`,
      res.status,
    );
  }
  if (!res.ok) {
    const message =
      body && typeof body === "object" && "error" in body
        ? String(body.error)
        : `服务请求失败（HTTP ${res.status}）`;
    throw new ApiError(message, res.status);
  }
  return body as T;
}

export const api = {
  upload(file: File, signal?: AbortSignal): Promise<TaskInfo> {
    const form = new FormData();
    form.append("file", file);
    return request("/upload", { method: "POST", body: form, signal });
  },

  detect(
    taskId: string,
    sensitivity = 0.5,
    signal?: AbortSignal,
  ): Promise<{ mask_url: string; coverage: number }> {
    return request("/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_id: taskId, sensitivity }),
      signal,
    });
  },

  restore(
    taskId: string,
    params: RestoreParams,
    signal?: AbortSignal,
  ): Promise<{ task_id: string; status: string }> {
    return request("/restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_id: taskId, ...params }),
      signal,
    });
  },

  getTask(taskId: string, signal?: AbortSignal): Promise<TaskInfo> {
    return request(`/task/${encodeURIComponent(taskId)}`, { signal });
  },

  getHistory(signal?: AbortSignal): Promise<{ tasks: TaskInfo[] }> {
    return request("/history", { signal });
  },

  deleteHistory(
    taskId: string,
    signal?: AbortSignal,
  ): Promise<{ success: boolean }> {
    return request(`/history/${encodeURIComponent(taskId)}`, {
      method: "DELETE",
      signal,
    });
  },

  getStatus(signal?: AbortSignal): Promise<ServerStatus> {
    return request("/status", { signal });
  },
};
