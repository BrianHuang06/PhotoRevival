import { useCallback, useEffect, useRef } from "react";
import { api, ApiError, type TaskInfo, type RestoreParams } from "@/utils/api";
import { useAppStore, type RestoreMode } from "@/store/useAppStore";
import { isTaskRunning, mapTask } from "@/utils/task";

type TaskUpdate = (task: TaskInfo) => void;
type TaskError = (error: string) => void;

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "服务请求失败，请重试。";
}

export function useRestore() {
  const pollingRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const generationRef = useRef(0);

  const stopPolling = useCallback(() => {
    generationRef.current += 1;
    if (pollingRef.current) clearTimeout(pollingRef.current);
    pollingRef.current = null;
    controllerRef.current?.abort();
    controllerRef.current = null;
  }, []);

  useEffect(() => stopPolling, [stopPolling]);

  const pollTask = useCallback(
    (
      taskId: string,
      generation: number,
      onUpdate: TaskUpdate,
      onError: TaskError,
      syncParams = false,
    ) => {
      const tick = async () => {
        if (generation !== generationRef.current) return;
        const controller = new AbortController();
        controllerRef.current = controller;
        try {
          const task = await api.getTask(taskId, controller.signal);
          if (generation !== generationRef.current) return;
          const mapped = mapTask(task);
          useAppStore.getState().upsertTask(mapped);
          if (useAppStore.getState().currentTask?.id === taskId) {
            if (syncParams) useAppStore.getState().setParams(mapped.params);
            onUpdate(task);
            if (task.status === "error")
              onError(task.error || "修复失败，请重试。");
          }
          if (isTaskRunning(task.status)) {
            pollingRef.current = setTimeout(tick, 1500);
          } else {
            stopPolling();
          }
        } catch (error) {
          if (generation !== generationRef.current || controller.signal.aborted)
            return;
          if (error instanceof ApiError && error.status === 404) {
            useAppStore
              .getState()
              .updateTaskById(taskId, {
                status: "error",
                error: "任务记录不存在，请重新上传照片。",
              });
          }
          if (useAppStore.getState().currentTask?.id === taskId)
            onError(errorMessage(error));
          stopPolling();
        }
      };
      void tick();
    },
    [stopPolling],
  );

  const resumeTask = useCallback(
    (taskId: string, onUpdate: TaskUpdate, onError: TaskError) => {
      stopPolling();
      pollTask(taskId, generationRef.current, onUpdate, onError, true);
    },
    [pollTask, stopPolling],
  );

  const startRestore = useCallback(
    async (
      taskId: string,
      params: RestoreParams,
      onUpdate: TaskUpdate,
      onError: TaskError,
    ) => {
      const existing = useAppStore.getState();
      const selectedTask =
        existing.currentTask?.id === taskId
          ? existing.currentTask
          : existing.history.find((task) => task.id === taskId);
      if (selectedTask && isTaskRunning(selectedTask.status)) return;
      stopPolling();
      const generation = generationRef.current;
      const controller = new AbortController();
      controllerRef.current = controller;
      const state = useAppStore.getState();
      state.clearTaskResult(taskId);
      const mode = ["quick", "fine", "enhance_only"].includes(params.mode)
        ? (params.mode as RestoreMode)
        : state.params.mode;
      state.updateTaskById(taskId, {
        status: "pending",
        progress: 5,
        mode,
        params: { ...params, mode },
      });
      try {
        await api.restore(taskId, params, controller.signal);
        if (generation === generationRef.current)
          pollTask(taskId, generation, onUpdate, onError);
      } catch (error) {
        if (generation !== generationRef.current || controller.signal.aborted)
          return;
        if (error instanceof ApiError && error.status === 409) {
          pollTask(taskId, generation, onUpdate, onError, true);
          return;
        }
        const message = errorMessage(error);
        useAppStore
          .getState()
          .updateTaskById(taskId, { status: "error", error: message });
        if (useAppStore.getState().currentTask?.id === taskId) onError(message);
        stopPolling();
      }
    },
    [pollTask, stopPolling],
  );

  return { startRestore, resumeTask, stopPolling };
}

export function useTaskPolling(
  taskIds: string[],
  onUpdate: TaskUpdate,
  onError?: (error: string, taskId: string) => void,
) {
  const callbacks = useRef({ onUpdate, onError });
  useEffect(() => {
    callbacks.current = { onUpdate, onError };
  }, [onUpdate, onError]);
  const taskKey = JSON.stringify([...new Set(taskIds)].sort());

  useEffect(() => {
    const pending = new Set<string>(JSON.parse(taskKey));
    if (pending.size === 0) return;
    const controller = new AbortController();
    const errors = new Map<string, string>();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let retryDelay = 1500;

    const tick = async () => {
      await Promise.all(
        [...pending].map(async (taskId) => {
          try {
            const task = await api.getTask(taskId, controller.signal);
            if (controller.signal.aborted) return;
            errors.delete(taskId);
            callbacks.current.onUpdate(task);
            if (!isTaskRunning(task.status)) pending.delete(taskId);
          } catch (error) {
            if (controller.signal.aborted) return;
            const message = errorMessage(error);
            if (errors.get(taskId) !== message)
              callbacks.current.onError?.(message, taskId);
            errors.set(taskId, message);
          }
        }),
      );
      if (controller.signal.aborted || pending.size === 0) return;
      retryDelay = errors.size ? Math.min(retryDelay * 2, 10_000) : 1500;
      timer = setTimeout(tick, retryDelay);
    };
    void tick();
    return () => {
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [taskKey]);
}
