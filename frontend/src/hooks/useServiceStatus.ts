import { useSyncExternalStore } from "react";
import { api, type ServerStatus } from "@/utils/api";

interface ServiceSnapshot {
  status: ServerStatus | null;
  connected: boolean;
  checking: boolean;
  checked: boolean;
}

interface StatusRequest {
  controller: AbortController;
  promise: Promise<void>;
  timeout: ReturnType<typeof setTimeout>;
}

const initialSnapshot: ServiceSnapshot = {
  status: null,
  connected: false,
  checking: true,
  checked: false,
};
let snapshot = initialSnapshot;
let activeRequest: StatusRequest | null = null;
let pollTimer: ReturnType<typeof setTimeout> | null = null;
const listeners = new Set<() => void>();

function publish(next: ServiceSnapshot) {
  snapshot = next;
  listeners.forEach((listener) => listener());
}

function clearPollTimer() {
  if (pollTimer !== null) clearTimeout(pollTimer);
  pollTimer = null;
}

function refresh(): Promise<void> {
  if (activeRequest) return activeRequest.promise;
  clearPollTimer();
  const controller = new AbortController();
  const request: StatusRequest = {
    controller,
    promise: Promise.resolve(),
    timeout: setTimeout(() => controller.abort(), 10_000),
  };
  activeRequest = request;
  publish({ ...snapshot, checking: true });
  request.promise = (async () => {
    try {
      const status = await api.getStatus(controller.signal);
      if (activeRequest !== request) return;
      if (controller.signal.aborted || status?.status !== "ok") {
        throw new Error("Service status is unavailable");
      }
      publish({ status, connected: true, checking: true, checked: true });
    } catch {
      if (activeRequest === request) {
        publish({ status: null, connected: false, checking: true, checked: true });
      }
    } finally {
      clearTimeout(request.timeout);
      if (activeRequest === request) {
        activeRequest = null;
        publish({ ...snapshot, checking: false });
        if (listeners.size > 0) pollTimer = setTimeout(() => void refresh(), 30_000);
      }
    }
  })();
  return request.promise;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  if (listeners.size === 1) void refresh();
  return () => {
    listeners.delete(listener);
    if (listeners.size > 0) return;
    clearPollTimer();
    if (activeRequest) {
      clearTimeout(activeRequest.timeout);
      activeRequest.controller.abort();
      activeRequest = null;
    }
    snapshot = initialSnapshot;
  };
}

const getSnapshot = () => snapshot;

export function useServiceStatus() {
  const state = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  const capabilities = state.status?.capabilities;
  const capabilitiesKnown = state.connected &&
    typeof capabilities?.enhancement === "boolean" &&
    typeof capabilities?.detection === "boolean" &&
    typeof capabilities?.restoration === "boolean";
  return {
    ...state,
    capabilitiesKnown,
    canEnhance: capabilitiesKnown && capabilities?.enhancement === true,
    canDetect: capabilitiesKnown && capabilities?.detection === true,
    canRestore: capabilitiesKnown && capabilities?.restoration === true,
    refresh,
  };
}
