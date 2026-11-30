"""Flask task contracts with temporary files and CPU-only fake pipelines."""

import inspect
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from photo_revival.api import server
from photo_revival.current_restoration import CurrentRestorationPipeline, VERSION


class FakePipeline:
    def __init__(self, failure=None):
        self.loads = []
        self.calls = []
        self.failure = failure
        self.cleaned = False

    def load(self, load_sdxl=True):
        self.loads.append(load_sdxl)
        return self

    def cleanup(self):
        self.cleaned = True

    def run(self, image, **params):
        # Binding to the real signature catches drift in the API integration.
        inspect.signature(CurrentRestorationPipeline.run).bind(self, image, **params)
        self.calls.append((image.copy(), params))
        if self.failure is not None:
            raise self.failure
        return {
            "final": Image.new("RGB", image.size, (170, 90, 30)),
            "scratch_mask": Image.new("L", image.size, 255),
            "stage1_repaired": Image.new("RGB", image.size, (70, 80, 90)),
        }


class ImmediateThread:
    def __init__(self, target, args, daemon):
        self.target = target
        self.args = args

    def start(self):
        self.target(*self.args)


class DeferredThread(ImmediateThread):
    def start(self):
        pass


class ApiServerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        for directory in (root / "uploads", root / "results"):
            directory.mkdir()
        for name, value in {
            "UPLOAD_DIR": str(root / "uploads"),
            "RESULT_DIR": str(root / "results"),
            "HISTORY_FILE": str(root / "history.json"),
            "task_status": {},
            "pipeline": None,
        }.items():
            patcher = patch.object(server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        server.app.config["TESTING"] = True
        self.client = server.app.test_client()

    def upload_image(self, image=None):
        image = image if image is not None else Image.new("RGB", (80, 40), (10, 20, 30))
        stream = io.BytesIO()
        image.save(stream, "PNG")
        stream.seek(0)
        response = self.client.post("/api/upload", data={"file": (stream, "photo.png")})
        self.assertEqual(response.status_code, 200)
        return response.get_json()

    def restore_now(self, task_id, **params):
        with patch.object(server.threading, "Thread", ImmediateThread):
            return self.client.post("/api/restore", json={"task_id": task_id, **params})

    def test_upload_normalizes_exif_orientation_and_serves_png(self):
        image = Image.new("RGB", (80, 40), (10, 20, 30))
        exif = image.getexif()
        exif[274] = 6
        stream = io.BytesIO()
        image.save(stream, "JPEG", exif=exif)
        stream.seek(0)
        response = self.client.post("/api/upload", data={"file": (stream, "rotated.jpg")})
        self.assertEqual(response.status_code, 200)
        task = response.get_json()
        self.assertEqual((task["width"], task["height"]), (40, 80))
        defaults = server.restoration_params({}, task)
        self.assertIs(task["params"]["mildEnhancement"], True)
        self.assertEqual(task["params"]["blendFactor"], 1.0)
        for key, value in task["params"].items():
            self.assertEqual(value, defaults[key])
        image_response = self.client.get(task["original_url"])
        self.addCleanup(image_response.close)
        self.assertEqual(image_response.mimetype, "image/png")
        with Image.open(io.BytesIO(image_response.data)) as normalized:
            self.assertEqual(normalized.size, (40, 80))
            self.assertIsNone(normalized.getexif().get(274))

    def test_invalid_upload_and_json_fields_return_400_without_models(self):
        self.assertEqual(self.client.post("/api/upload").status_code, 400)
        self.assertEqual(self.client.post(
            "/api/upload", data={"file": (io.BytesIO(b"invalid"), "bad.png")}
        ).status_code, 400)
        task = self.upload_image()
        with patch.object(server, "get_pipeline", side_effect=AssertionError("Models must not load")):
            for endpoint in ("/api/detect", "/api/restore"):
                for body in ([], "text", None, {"task_id": []}, {"task_id": {}}, {"task_id": 3}):
                    with self.subTest(endpoint=endpoint, body=body):
                        self.assertEqual(self.client.post(endpoint, json=body).status_code, 400)
            for params in (
                {"mode": []}, {"mode": {}}, {"mode": "unknown"},
                {"steps": 0}, {"steps": 1.5}, {"steps": True},
                {"strength": "0.5"}, {"strength": float("nan")},
                {"guidanceScale": 10**400}, {"blendFactor": 1.1}, {"mildEnhancement": "yes"},
            ):
                with self.subTest(params=params):
                    response = self.client.post("/api/restore", json={"task_id": task["id"], **params})
                    self.assertEqual(response.status_code, 400)
            response = self.client.post("/api/detect", json={"task_id": task["id"], "sensitivity": 10**400})
            self.assertEqual(response.status_code, 400)
        self.assertEqual(server.task_status[task["id"]]["status"], "idle")

    def test_preview_persists_sensitivity_used_by_restore_and_preserves_dimensions(self):
        task = self.upload_image()
        mask = np.zeros((40, 80), dtype=np.uint8)
        mask[:, :20] = 255
        with patch.object(CurrentRestorationPipeline, "detect_preview", return_value=Image.fromarray(mask)) as detect:
            response = self.client.post("/api/detect", json={"task_id": task["id"], "sensitivity": 0.7})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["coverage"], 25.0)
        self.assertEqual(response.get_json()["mask_origin"], "automatic_algorithm")
        self.assertEqual(response.get_json()["scope"], "thin_scratch_candidates")
        self.assertEqual(response.get_json()["detector"], VERSION)
        self.assertEqual(detect.call_args.args[0].size, (80, 40))
        self.assertEqual(detect.call_args.kwargs, {})
        self.assertEqual(response.get_json()["threshold"], 0.1)
        self.assertEqual(server.load_history()[0]["detection_sensitivity"], 0.7)
        pipeline = FakePipeline()
        server.pipeline = pipeline
        self.assertEqual(self.restore_now(task["id"]).status_code, 200)
        self.assertNotIn("detection_sensitivity", pipeline.calls[0][1])

    def test_fine_mode_parameters_and_result_aliases_work_end_to_end(self):
        task = self.upload_image()
        pipeline = FakePipeline()
        server.pipeline = pipeline
        response = self.restore_now(
            task["id"], mode="fine", strength=0.4, steps=37,
            guidanceScale=12.5, blendFactor=0.25, seed=123, detectionSensitivity=0.8,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(pipeline.loads, [])
        image, params = pipeline.calls[0]
        self.assertEqual(image.size, (80, 40))
        self.assertEqual(params["mode"], "restore")
        self.assertEqual(params["mild_enhancement"], True)
        self.assertEqual(params["blend_factor"], 0.25)
        self.assertNotIn("seed", params)
        completed = self.client.get(f"/api/task/{task['id']}").get_json()
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["progress"], 100)
        self.assertEqual(completed["restored_url"], completed["result_url"])
        self.assertNotEqual(completed["restored_url"], task["original_url"])
        historical = self.client.get("/api/history").get_json()["tasks"][0]
        self.assertEqual(historical["restored_url"], completed["restored_url"])
        for key in ("restored_url", "mask_url", "stage1_url"):
            asset = self.client.get(completed[key])
            self.addCleanup(asset.close)
            self.assertEqual(asset.mimetype, "image/png")
            with Image.open(io.BytesIO(asset.data)) as result:
                self.assertEqual(result.size, (80, 40))

    def test_enhance_only_and_optional_mild_map_to_current_pipeline(self):
        task = self.upload_image()
        pipeline = FakePipeline()
        server.pipeline = pipeline
        for mode, expected in (("enhance_only", "enhance_only"), ("fine", "restore")):
            self.restore_now(task["id"], mode=mode, mildEnhancement=False, blendFactor=0)
            self.assertEqual(pipeline.calls[-1][1], dict(mode=expected, mild_enhancement=False, blend_factor=0))

    def test_pending_tasks_reject_duplicate_submission_and_deletion(self):
        task = self.upload_image()
        with patch.object(server.threading, "Thread", DeferredThread):
            response = self.client.post("/api/restore", json={"task_id": task["id"]})
            self.assertEqual(response.get_json()["status"], "pending")
            self.assertEqual(self.client.post("/api/restore", json={"task_id": task["id"]}).status_code, 409)
            self.assertEqual(self.client.delete(f"/api/history/{task['id']}").status_code, 409)
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(self.client.get("/api/status").get_json()["active_tasks"], 1)
        self.assertEqual(server.load_history()[0]["status"], "pending")

    def test_status_reports_missing_model_files_without_loading_models(self):
        root = Path(self.temporary.name)
        with (
            patch("photo_revival.current_restoration.CONFIG", root / "config/detector.json"),
            patch("photo_revival.current_restoration.HEAD", root / "models/head.pt"),
            patch.object(server, "PROJECT_ROOT", root),
            patch.object(server, "get_pipeline") as get_pipeline,
            patch("photo_revival.current_restoration.CurrentRestorationPipeline") as construct,
            patch("torch.load") as load,
        ):
            response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        status = response.get_json()
        self.assertEqual(status["capabilities"], {
            "enhancement": True, "detection": False, "restoration": False,
        })
        self.assertEqual(status["model_issues"], [
            "检测配置缺失：config/detector.json", "修复权重缺失：models/head.pt",
        ])
        self.assertFalse(status["pipeline_loaded"])
        get_pipeline.assert_not_called()
        construct.assert_not_called()
        load.assert_not_called()

    def test_status_checks_config_dependencies_as_files_without_loading_or_hashing(self):
        root = Path(self.temporary.name)
        config = root / "config/detector.json"
        config.parent.mkdir()
        checkpoint, protocol, head = (root / name for name in ("detector.pt", "protocol.json", "head.pt"))
        checkpoint.write_bytes(b"file readiness only")
        protocol.write_text("{}", encoding="utf-8")
        head.write_bytes(b"file readiness only")
        previous_cwd = Path.cwd()
        self.addCleanup(os.chdir, previous_cwd)
        os.chdir(root)
        with (
            patch("photo_revival.current_restoration.CONFIG", config),
            patch("photo_revival.current_restoration.HEAD", head),
            patch.object(server, "PROJECT_ROOT", root),
            patch.object(server, "get_pipeline") as get_pipeline,
            patch("photo_revival.native_zoo_detection._load") as detector_load,
            patch("photo_revival.current_restoration.sha256") as head_hash,
            patch("photo_revival.detector_zoo_models.sha") as detector_hash,
            patch("torch.load") as load,
        ):
            for contents, detection, expected_issue in (
                ("invalid JSON", False, "检测配置无法读取或解析：config/detector.json"),
                ("[]", False, "检测配置必须是 JSON 对象：config/detector.json"),
                (json.dumps({"protocol": "protocol.json"}), False,
                 "检测配置缺少有效的 checkpoint 路径：config/detector.json"),
                (json.dumps({"checkpoint": "missing.pt", "protocol": "protocol.json"}), False,
                 "检测权重缺失：missing.pt"),
                (json.dumps({"checkpoint": "detector.pt", "protocol": "missing.json"}), False,
                 "检测协议缺失：missing.json"),
                (json.dumps({"checkpoint": "detector.pt", "protocol": "protocol.json"}), True, None),
            ):
                with self.subTest(contents=contents):
                    config.write_text(contents, encoding="utf-8")
                    response = self.client.get("/api/status")
                    self.assertEqual(response.status_code, 200)
                    status = response.get_json()
                    self.assertEqual(status["capabilities"], {
                        "enhancement": True, "detection": detection, "restoration": detection,
                    })
                    self.assertEqual(status["model_issues"], [expected_issue] if expected_issue else [])
            head.unlink()
            status = self.client.get("/api/status").get_json()
            self.assertEqual(status["capabilities"], {
                "enhancement": True, "detection": True, "restoration": False,
            })
            self.assertEqual(status["model_issues"], ["修复权重缺失：head.pt"])
        for operation in (get_pipeline, detector_load, head_hash, detector_hash, load):
            operation.assert_not_called()

    def test_rerun_clears_stale_results_and_generates_a_new_result_url(self):
        task = self.upload_image()
        server.pipeline = FakePipeline()
        self.restore_now(task["id"])
        first = self.client.get(f"/api/task/{task['id']}").get_json()["restored_url"]
        self.restore_now(task["id"])
        second = self.client.get(f"/api/task/{task['id']}").get_json()["restored_url"]
        self.assertNotEqual(first, second)
        with patch.object(server.threading, "Thread", DeferredThread):
            self.client.post("/api/restore", json={"task_id": task["id"]})
        pending = self.client.get(f"/api/task/{task['id']}").get_json()
        for key in ("restored_url", "result_url", "mask_url", "stage1_url", "completed_at", "error"):
            self.assertNotIn(key, pending)

    def test_worker_error_is_persisted_and_a_later_retry_can_complete(self):
        task = self.upload_image()
        server.pipeline = FakePipeline(failure=RuntimeError("fake inference failed"))
        self.restore_now(task["id"])
        failed = self.client.get(f"/api/task/{task['id']}").get_json()
        self.assertEqual(failed["status"], "error")
        self.assertEqual(failed["error"], "fake inference failed")
        self.assertEqual(server.load_history()[0]["status"], "error")
        server.pipeline = FakePipeline()
        self.restore_now(task["id"])
        completed = self.client.get(f"/api/task/{task['id']}").get_json()
        self.assertEqual(completed["status"], "completed")
        self.assertNotIn("error", completed)

    def test_missing_upload_fails_before_enqueuing_or_loading_models(self):
        task = self.upload_image()
        Path(server.UPLOAD_DIR, task["original_url"].split("/")[-1]).unlink()
        with patch.object(server.threading, "Thread") as thread, patch.object(server, "get_pipeline") as get_pipeline:
            response = self.client.post("/api/restore", json={"task_id": task["id"]})
        self.assertEqual(response.status_code, 404)
        thread.assert_not_called()
        get_pipeline.assert_not_called()
        self.assertEqual(server.task_status[task["id"]]["status"], "idle")

    def test_failed_pipeline_construction_can_be_retried(self):
        ready = Mock()
        with patch("photo_revival.current_restoration.CurrentRestorationPipeline", side_effect=[RuntimeError("fake loading failure"), ready]):
            with self.assertRaisesRegex(RuntimeError, "fake loading failure"):
                server.get_pipeline()
            self.assertIsNone(server.pipeline)
            self.assertIs(server.get_pipeline(), ready)

    def test_legacy_result_field_is_normalized_for_history_and_polling(self):
        legacy = {"id": "old", "status": "completed", "result_url": "/api/images/old.png"}
        server.save_history([legacy])
        for result in (
            self.client.get("/api/task/old").get_json(),
            self.client.get("/api/history").get_json()["tasks"][0],
        ):
            self.assertEqual(result["restored_url"], legacy["result_url"])
            self.assertEqual(result["result_url"], legacy["result_url"])

    def test_restart_marks_interrupted_tasks_as_errors_in_memory_and_history(self):
        saved = [
            {"id": status, "status": status, "progress": 30}
            for status in ("pending", "detecting", "processing", "completed")
        ]
        saved[-1]["restored_url"] = "/api/images/completed.png"
        server.save_history(saved)
        self.assertEqual(server.restore_history_tasks(), 4)
        persisted = {task["id"]: task for task in server.load_history()}
        historical = {task["id"]: task for task in self.client.get("/api/history").get_json()["tasks"]}
        for task_id in ("pending", "detecting", "processing"):
            polled = self.client.get(f"/api/task/{task_id}").get_json()
            for task in (server.task_status[task_id], persisted[task_id], historical[task_id], polled):
                self.assertEqual(task["status"], "error")
                self.assertIn("服务重启", task["error"])
        self.assertEqual(persisted["completed"], saved[-1])
        with patch.object(server, "save_history") as save_history:
            self.assertEqual(server.restore_history_tasks(), 4)
            save_history.assert_not_called()

    def test_gpu_task_wrapper_serializes_model_work(self):
        entered_first = threading.Event()
        entered_second = threading.Event()
        release_first = threading.Event()
        errors = []

        def work(task_id, *_):
            if task_id == "first":
                entered_first.set()
                if not release_first.wait(2):
                    errors.append("first task timed out")
            else:
                entered_second.set()

        with patch.object(server, "_run_restore_task", side_effect=work):
            first = threading.Thread(target=server.run_restore_task, args=("first", "", {}))
            second = threading.Thread(target=server.run_restore_task, args=("second", "", {}))
            first.start()
            self.assertTrue(entered_first.wait(1))
            second.start()
            try:
                self.assertFalse(entered_second.wait(0.05))
            finally:
                release_first.set()
                first.join(2)
                second.join(2)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertTrue(entered_second.is_set())
        self.assertFalse(errors)


if __name__ == "__main__":
    unittest.main()
