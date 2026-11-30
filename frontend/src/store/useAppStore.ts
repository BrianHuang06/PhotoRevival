import { create } from "zustand";

export type RestoreMode = "quick" | "fine" | "enhance_only";
export type TaskStatus =
  | "idle"
  | "uploading"
  | "pending"
  | "detecting"
  | "processing"
  | "completed"
  | "error";

export interface RestoreParams {
  mode: RestoreMode;
  mildEnhancement: boolean;
  strength: number;
  guidanceScale: number;
  steps: number;
  seed: number;
  blendFactor: number;
}

export interface TaskInfo {
  id: string;
  filename: string;
  originalUrl: string;
  restoredUrl?: string;
  maskUrl?: string;
  stage1Url?: string;
  mode: RestoreMode;
  status: TaskStatus;
  progress: number;
  createdAt: string;
  params: RestoreParams;
  width?: number;
  height?: number;
  fileSize?: number;
  error?: string;
}

interface AppState {
  currentTask: TaskInfo | null;
  history: TaskInfo[];
  params: RestoreParams;
  activeTab: "workshop" | "history";
  setActiveTab: (tab: "workshop" | "history") => void;
  setParams: (params: Partial<RestoreParams>) => void;
  setCurrentTask: (task: TaskInfo | null) => void;
  setHistory: (tasks: TaskInfo[]) => void;
  updateTaskStatus: (
    status: TaskStatus,
    progress?: number,
    taskId?: string,
  ) => void;
  updateTaskById: (taskId: string, changes: Partial<TaskInfo>) => void;
  clearTaskResult: (taskId: string) => void;
  upsertTask: (task: TaskInfo) => void;
  setRestoredResult: (
    restoredUrl: string,
    maskUrl?: string,
    stage1Url?: string,
    taskId?: string,
  ) => void;
  addToHistory: (task: TaskInfo) => void;
  removeFromHistory: (id: string) => void;
  clearHistory: () => void;
  resetParams: () => void;
}

export const DEFAULT_PARAMS: RestoreParams = {
  mode: "quick",
  mildEnhancement: true,
  strength: 0.35,
  guidanceScale: 7.5,
  steps: 25,
  seed: 42,
  blendFactor: 1,
};

function mergeTask(history: TaskInfo[], task: TaskInfo): TaskInfo[] {
  const exists = history.some((item) => item.id === task.id);
  return exists
    ? history.map((item) => (item.id === task.id ? task : item))
    : [task, ...history];
}

export const useAppStore = create<AppState>((set, get) => ({
  currentTask: null,
  history: [],
  params: { ...DEFAULT_PARAMS },
  activeTab: "workshop",
  setActiveTab: (tab) => set({ activeTab: tab }),
  setParams: (partial) =>
    set((state) => ({ params: { ...state.params, ...partial } })),
  setCurrentTask: (task) => set({ currentTask: task }),
  setHistory: (tasks) =>
    set({
      history: Array.from(
        new Map(tasks.map((task) => [task.id, task])).values(),
      ),
    }),

  updateTaskById: (taskId, changes) =>
    set((state) => ({
      currentTask:
        state.currentTask?.id === taskId
          ? { ...state.currentTask, ...changes, id: taskId }
          : state.currentTask,
      history: state.history.map((task) =>
        task.id === taskId ? { ...task, ...changes, id: taskId } : task,
      ),
    })),

  updateTaskStatus: (status, progress, taskId) => {
    const id = taskId ?? get().currentTask?.id;
    if (id)
      get().updateTaskById(id, {
        status,
        ...(progress === undefined ? {} : { progress }),
      });
  },

  clearTaskResult: (taskId) =>
    get().updateTaskById(taskId, {
      restoredUrl: undefined,
      maskUrl: undefined,
      stage1Url: undefined,
      error: undefined,
    }),

  upsertTask: (task) =>
    set((state) => ({
      currentTask: state.currentTask?.id === task.id ? task : state.currentTask,
      history: mergeTask(state.history, task),
    })),

  setRestoredResult: (restoredUrl, maskUrl, stage1Url, taskId) => {
    const state = get();
    const id = taskId ?? state.currentTask?.id;
    const task =
      state.currentTask?.id === id
        ? state.currentTask
        : state.history.find((item) => item.id === id);
    if (task)
      state.upsertTask({
        ...task,
        restoredUrl,
        maskUrl,
        stage1Url,
        status: "completed",
        progress: 100,
        error: undefined,
      });
  },

  addToHistory: (task) =>
    set((state) => ({ history: mergeTask(state.history, task) })),
  removeFromHistory: (id) =>
    set((state) => ({
      history: state.history.filter((task) => task.id !== id),
      currentTask: state.currentTask?.id === id ? null : state.currentTask,
    })),
  clearHistory: () => set({ history: [], currentTask: null }),
  resetParams: () => set({ params: { ...DEFAULT_PARAMS } }),
}));
