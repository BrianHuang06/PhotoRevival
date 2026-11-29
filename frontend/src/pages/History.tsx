import { useEffect, useState } from "react";
import { useAppStore, type RestoreMode, type TaskInfo as AppTaskInfo, type TaskStatus } from "@/store/useAppStore";
import TaskCard from "@/components/TaskCard/TaskCard";
import { Search, Trash2, Inbox } from "lucide-react";
import { AnimatePresence, motion } from "framer-motion";
import { api, type TaskInfo as ApiTaskInfo } from "@/utils/api";

function toAppTask(task: ApiTaskInfo): AppTaskInfo {
  const mode: RestoreMode = ["quick", "fine", "enhance_only"].includes(task.mode)
    ? (task.mode as RestoreMode)
    : "quick";
  const status: TaskStatus = ["idle", "uploading", "pending", "detecting", "processing", "completed", "error"].includes(task.status)
    ? (task.status as TaskStatus)
    : "error";
  return {
    id: task.id,
    filename: task.filename,
    originalUrl: task.original_url,
    restoredUrl: task.restored_url || task.result_url,
    maskUrl: task.mask_url,
    stage1Url: task.stage1_url,
    mode,
    status,
    progress: task.progress ?? 0,
    createdAt: task.created_at,
    params: {
      mode,
      mildEnhancement: task.params?.mildEnhancement ?? true,
      strength: task.params?.strength ?? 0.35,
      guidanceScale: task.params?.guidanceScale ?? 7.5,
      steps: task.params?.steps ?? 25,
      seed: task.params?.seed ?? 42,
      blendFactor: task.params?.blendFactor ?? 0.8,
    },
    width: task.width,
    height: task.height,
    fileSize: task.file_size,
  };
}

export default function History() {
  const { history, clearHistory, setHistory } = useAppStore();
  const [search, setSearch] = useState("");

  useEffect(() => {
    let active = true;
    api.getHistory()
      .then(({ tasks }) => {
        if (active) setHistory(tasks.map(toAppTask));
      })
      .catch((error) => console.error("Load history error:", error));
    return () => {
      active = false;
    };
  }, [setHistory]);

  const handleClear = async () => {
    const results = await Promise.allSettled(history.map((task) => api.deleteHistory(task.id)));
    if (results.every((result) => result.status === "fulfilled")) {
      clearHistory();
    } else {
      const { tasks } = await api.getHistory();
      setHistory(tasks.map(toAppTask));
    }
  };

  const filtered = history.filter((t) =>
    t.filename.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="mx-auto h-[calc(100vh-3.5rem)] max-w-6xl overflow-auto p-6">
      <div className="mb-6 flex items-center justify-between">
        <div>
          <h2 className="font-display text-2xl font-semibold text-ivory">
            历史记录
          </h2>
          <p className="mt-1 text-sm text-ivory-dim">
            共 {history.length} 条修复记录
          </p>
        </div>
        {history.length > 0 && (
          <button
            onClick={handleClear}
            className="flex items-center gap-1.5 rounded-lg border border-dark-600 bg-dark-800 px-3 py-2 text-xs font-medium text-ivory-dim transition-colors hover:border-red-500/30 hover:bg-red-500/10 hover:text-red-400"
          >
            <Trash2 className="h-3.5 w-3.5" />
            清空全部
          </button>
        )}
      </div>

      {history.length > 0 && (
        <div className="relative mb-6">
          <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ivory-dim" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="搜索文件名..."
            className="w-full rounded-xl border border-dark-700/50 bg-dark-800/50 py-2.5 pl-10 pr-4 text-sm text-ivory outline-none transition-colors placeholder:text-ivory-dim focus:border-amber-accent/30"
          />
        </div>
      )}

      {filtered.length > 0 ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          <AnimatePresence>
            {filtered.map((task) => (
              <TaskCard key={task.id} task={task} />
            ))}
          </AnimatePresence>
        </div>
      ) : (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="flex flex-col items-center justify-center py-32"
        >
          <Inbox className="mb-4 h-16 w-16 text-dark-600" />
          <p className="text-lg font-medium text-ivory-muted">暂无修复记录</p>
          <p className="mt-1 text-sm text-ivory-dim">
            前往工作台上传照片并开始修复
          </p>
        </motion.div>
      )}
    </div>
  );
}
