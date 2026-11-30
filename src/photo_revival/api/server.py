# -*- coding: utf-8 -*-
"""
PhotoRevival Backend API Server
Flask REST API for old photo restoration
"""

import os
import sys
import uuid
import json
import math
import time
import threading
import traceback
from datetime import datetime
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np

from photo_revival.paths import (
    API_DATA_DIR,
    PROJECT_ROOT,
)

BASE_DIR = str(PROJECT_ROOT)
UPLOAD_DIR = str(API_DATA_DIR / "uploads")
RESULT_DIR = str(API_DATA_DIR / "results")
HISTORY_FILE = str(API_DATA_DIR / "history.json")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app = Flask(__name__, static_folder=None)
CORS(app, origins=["http://localhost:5173"])

pipeline = None
pipeline_lock = threading.RLock()
history_lock = threading.RLock()
task_lock = threading.RLock()
task_status = {}
ACTIVE_STATUSES = {"pending", "detecting", "processing"}

def load_history():
    with history_lock:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return []
    return []


def save_history(history):
    with history_lock:
        temporary = HISTORY_FILE + ".tmp"
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        os.replace(temporary, HISTORY_FILE)


def restore_history_tasks():
    """Restore saved tasks and persist interrupted work as an error."""
    with task_lock:
        history = load_history()
        interrupted = False
        for task in history:
            if task.get("status") in ACTIVE_STATUSES:
                task["status"] = "error"
                task["error"] = "服务重启，任务已中断，请重新提交。"
                interrupted = True
            task_status[task["id"]] = task
        if interrupted:
            save_history(history)
        return len(history)


def get_pipeline():
    global pipeline
    with pipeline_lock:
        if pipeline is None:
            from photo_revival.current_restoration import CurrentRestorationPipeline
            pipeline = CurrentRestorationPipeline()
        return pipeline


def public_task(task):
    """Keep task polling and history responses on the same result contract."""
    result = dict(task)
    url = result.get("restored_url") or result.get("result_url")
    if url:
        result["restored_url"] = url
        result["result_url"] = url  # Existing API clients may still use this alias.
    return result


def number(data, key, default, minimum, maximum, integer=False):
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    # Check the bounded range before isfinite: converting an arbitrarily large
    # JSON integer to float inside isfinite can otherwise raise OverflowError.
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise ValueError(f"{key} must be between {minimum} and {maximum}")
    if integer and value != int(value):
        raise ValueError(f"{key} must be an integer")
    return int(value) if integer else float(value)


def restoration_params(data, task):
    mode = data.get("mode", task.get("params", {}).get("mode", "quick"))
    if not isinstance(mode, str) or mode not in {"quick", "fine", "enhance_only"}:
        raise ValueError("mode must be quick, fine, or enhance_only")
    mild = data.get("mildEnhancement", True)
    if not isinstance(mild, bool):
        raise ValueError("mildEnhancement must be a boolean")
    return {
        "mildEnhancement": mild,
        "mode": mode,
        "strength": number(data, "strength", 0.35, 0, 1),
        "guidanceScale": number(data, "guidanceScale", 7.5, 1, 20),
        "steps": number(data, "steps", 25, 1, 100, integer=True),
        "seed": number(data, "seed", 42, 0, 2**32 - 1, integer=True),
        "blendFactor": number(data, "blendFactor", 1.0, 0, 1),
        "detectionSensitivity": number(data, "detectionSensitivity", task.get("detection_sensitivity", 0.5), 0, 1),
    }


def request_task_id(data):
    task_id = data.get("task_id", "")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a nonempty string")
    return task_id


def update_task(task_id, **changes):
    """Publish one coherent task state and persist the same snapshot."""
    with task_lock:
        task = task_status[task_id]
        task.update(changes)
        save_task_to_history(task)


def run_restore_task(task_id, image_path, params):
    # Serialize shared GPU inference.
    with pipeline_lock:
        _run_restore_task(task_id, image_path, params)


def _run_restore_task(task_id, image_path, params):
    try:
        update_task(task_id, status="detecting", progress=10)

        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        p = get_pipeline()
        update_task(task_id, status="processing", progress=30)
        results = p.run(
            image,
            mode="enhance_only" if params["mode"] == "enhance_only" else "restore",
            mild_enhancement=params["mildEnhancement"],
            blend_factor=params["blendFactor"],
        )

        update_task(task_id, progress=90)

        result_img = results.get("final", results.get("stage2_enhanced", image))
        mask_img = results.get("scratch_mask", None)
        stage1_img = results.get("stage1_repaired", None)

        # New names prevent browser caches showing an earlier run of this task.
        run_id = uuid.uuid4().hex[:8]
        result_filename = f"{task_id}_{run_id}_restored.png"
        result_path = os.path.join(RESULT_DIR, result_filename)
        result_img.save(result_path, "PNG")

        mask_filename = None
        if mask_img:
            mask_filename = f"{task_id}_{run_id}_mask.png"
            mask_img.save(os.path.join(RESULT_DIR, mask_filename))

        stage1_filename = None
        if stage1_img:
            stage1_filename = f"{task_id}_{run_id}_stage1.png"
            stage1_img.save(os.path.join(RESULT_DIR, stage1_filename), "PNG")

        update_task(
            task_id, status="completed", progress=100,
            result_url=f"/api/images/{result_filename}",
            restored_url=f"/api/images/{result_filename}",
            mask_url=f"/api/images/{mask_filename}" if mask_filename else None,
            stage1_url=f"/api/images/{stage1_filename}" if stage1_filename else None,
            completed_at=datetime.now().isoformat(),
        )

    except Exception as e:
        print(f"[API] Error in task {task_id}: {traceback.format_exc()}")
        update_task(task_id, status="error", error=str(e))


def save_task_to_history(task_data):
    with history_lock:
        _save_task_to_history(dict(task_data))


def _save_task_to_history(task_data):
    history = load_history()
    found = False
    for i, h in enumerate(history):
        if h.get("id") == task_data.get("id"):
            history[i] = task_data
            found = True
            break
    if not found:
        history.insert(0, task_data)
    history = history[:100]
    save_history(history)


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]
    if not f.filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        return jsonify({"error": "Unsupported file type"}), 400

    task_id = f"task_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    filename = f"{task_id}.png"
    filepath = os.path.join(UPLOAD_DIR, filename)
    try:
        with Image.open(f.stream) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
            img.load()
        w, h = img.size
        img.save(filepath, "PNG")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return jsonify({"error": f"Cannot decode image: {exc}"}), 400

    task_info = {
        "id": task_id,
        "filename": f.filename,
        "original_url": f"/api/images/{filename}",
        "mode": "quick",
        "status": "idle",
        "progress": 0,
        "created_at": datetime.now().isoformat(),
        "width": w,
        "height": h,
        "file_size": os.path.getsize(filepath),
        "params": {
            "mode": "quick",
            "mildEnhancement": True,
            "strength": 0.35,
            "guidanceScale": 7.5,
            "steps": 25,
            "seed": 42,
            "blendFactor": 1.0,
        },
    }

    with task_lock:
        task_status[task_id] = task_info
        save_task_to_history(task_info)

    return jsonify(task_info)


@app.route("/api/detect", methods=["POST"])
def detect():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Expected a JSON object"}), 400
    try:
        task_id = request_task_id(data)
        sensitivity = number(data, "sensitivity", 0.5, 0, 1)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    with task_lock:
        task = dict(task_status[task_id]) if task_id in task_status else None
    if task is None:
        return jsonify({"error": "Task not found"}), 404
    original_url = task.get("original_url", "")
    filename = original_url.split("/")[-1]
    image_path = os.path.join(UPLOAD_DIR, filename)

    if not os.path.exists(image_path):
        return jsonify({"error": "Image file not found"}), 404

    try:
        from photo_revival.current_restoration import VERSION
        with Image.open(image_path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
        mask = get_pipeline().detect_preview(img)
        mask_filename = f"{task_id}_{uuid.uuid4().hex[:8]}_detect_mask.png"
        mask_path = os.path.join(RESULT_DIR, mask_filename)
        mask.save(mask_path)

        coverage = float(np.mean(np.asarray(mask)) / 255 * 100)

        with task_lock:
            if task_id in task_status:
                update_task(task_id, detection_sensitivity=sensitivity)

        return jsonify({
            "mask_url": f"/api/images/{mask_filename}",
            "coverage": round(coverage, 2),
            "detector": VERSION,
            "threshold": 0.1,
            "mask_origin": "automatic_algorithm",
            "scope": "thin_scratch_candidates",
        })

    except Exception as e:
        print(f"[API] Detection error: {traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/restore", methods=["POST"])
def restore():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Expected a JSON object"}), 400
    try:
        task_id = request_task_id(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    with task_lock:
        task = task_status.get(task_id)
        if task is None:
            return jsonify({"error": "Task not found"}), 404
        try:
            params = restoration_params(data, task)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if task["status"] in ACTIVE_STATUSES:
            return jsonify({"error": "Task already in progress"}), 409
        original_url = task.get("original_url", "")
        filename = original_url.split("/")[-1]
        image_path = os.path.join(UPLOAD_DIR, filename)
        if not os.path.isfile(image_path):
            return jsonify({"error": "Image file not found"}), 404
        task.update(params=params, mode=params["mode"], status="pending", progress=5)
        for key in ("result_url", "restored_url", "mask_url", "stage1_url", "error", "completed_at"):
            task.pop(key, None)
        save_task_to_history(task)

    try:
        thread = threading.Thread(
            target=run_restore_task,
            args=(task_id, image_path, params),
            daemon=True,
        )
        thread.start()
    except RuntimeError as exc:
        update_task(task_id, status="error", error=str(exc))
        return jsonify({"error": "Could not start restoration task"}), 500

    return jsonify({"task_id": task_id, "status": "pending"})


@app.route("/api/task/<task_id>", methods=["GET"])
def get_task(task_id):
    with task_lock:
        if task_id in task_status:
            return jsonify(public_task(task_status[task_id]))

    history = load_history()
    for h in history:
        if h.get("id") == task_id:
            return jsonify(public_task(h))

    return jsonify({"error": "Task not found"}), 404


@app.route("/api/history", methods=["GET"])
def get_history():
    with task_lock:
        history = load_history()
        tasks = {task_id: dict(task) for task_id, task in task_status.items()}
    for task_id, task in tasks.items():
        found = False
        for h in history:
            if h.get("id") == task_id:
                found = True
                break
        if not found:
            history.insert(0, task)

    result = []
    for h in history[:50]:
        result.append(public_task(h))

    return jsonify({"tasks": result})


@app.route("/api/history/<task_id>", methods=["DELETE"])
def delete_history(task_id):
    with task_lock, history_lock:
        if task_status.get(task_id, {}).get("status") in ACTIVE_STATUSES:
            return jsonify({"error": "Cannot delete a running task"}), 409
        history = [h for h in load_history() if h.get("id") != task_id]
        save_history(history)
        task_status.pop(task_id, None)

    return jsonify({"success": True})


@app.route("/api/images/<filename>", methods=["GET"])
def serve_image(filename):
    for d in [RESULT_DIR, UPLOAD_DIR]:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return send_file(path)

    return jsonify({"error": "Image not found"}), 404


def model_file_status():
    """Report required file readiness without loading models or checking quality."""
    from photo_revival.current_restoration import CONFIG, HEAD

    def display_path(path):
        resolved = path.resolve()
        try:
            return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return resolved.as_posix()

    issues = []
    config_path, head_path = Path(CONFIG), Path(HEAD)
    detection_ready = False
    if not config_path.is_file():
        issues.append(f"检测配置缺失：{display_path(config_path)}")
    else:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            issues.append(f"检测配置无法读取或解析：{display_path(config_path)}")
        else:
            if not isinstance(config, dict):
                issues.append(f"检测配置必须是 JSON 对象：{display_path(config_path)}")
            else:
                detection_ready = True
                for key, label in (("checkpoint", "检测权重"), ("protocol", "检测协议")):
                    value = config.get(key)
                    if not isinstance(value, str) or not value.strip():
                        detection_ready = False
                        issues.append(f"检测配置缺少有效的 {key} 路径：{display_path(config_path)}")
                        continue
                    # NativeZoo reads these paths relative to the process cwd.
                    dependency = Path(value)
                    if not dependency.is_file():
                        detection_ready = False
                        issues.append(f"{label}缺失：{display_path(dependency)}")

    head_ready = head_path.is_file()
    if not head_ready:
        issues.append(f"修复权重缺失：{display_path(head_path)}")
    return {
        "enhancement": True,
        "detection": detection_ready,
        "restoration": detection_ready and head_ready,
    }, issues


@app.route("/api/status", methods=["GET"])
def server_status():
    capabilities, model_issues = model_file_status()
    with task_lock:
        active_tasks = sum(
            1 for task in task_status.values() if task.get("status") in ACTIVE_STATUSES
        )
    return jsonify({
        "status": "ok",
        "pipeline_loaded": pipeline is not None,
        "active_tasks": active_tasks,
        "cuda_available": __import__("torch").cuda.is_available(),
        "capabilities": capabilities,
        "model_issues": model_issues,
    })


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    dist_dir = os.path.join(BASE_DIR, "frontend", "dist")
    if not os.path.exists(dist_dir):
        return jsonify({
            "message": "PhotoRevival API is running. Build frontend with: cd frontend && npm run build",
            "api_docs": "/api/status",
        })

    if path and os.path.exists(os.path.join(dist_dir, path)):
        return send_from_directory(dist_dir, path)

    return send_from_directory(dist_dir, "index.html")


if __name__ == "__main__":
    print("=" * 50)
    print("PhotoRevival API Server")
    print("=" * 50)

    restored_count = restore_history_tasks()
    print(f"[API] Loaded {restored_count} tasks from history")

    print("[API] Starting server on http://localhost:5000")
    print("[API] Frontend dev server should be on http://localhost:5173")
    print("[API] Models will be loaded on first restore request")
    print()

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
