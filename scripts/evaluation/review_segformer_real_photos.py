"""Image-only native-size qualitative review after synthetic selections freeze."""
from __future__ import annotations
import argparse
import gc
import html
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image
from scripts.training import compare_segformer_scratch_lines as exp
from scripts.evaluation.confirm_segformer_scratch_lines import overlay, repair
from photo_revival import line_method_models as models
from photo_revival.native_line_method_detection import NativeLineMethodDetector, _load
import photo_revival.native_line_method_detection as adapter

OUT = exp.OUT


def prepare():
    assert not (OUT / "real_review_protocol.json").exists()
    old = exp.read(ROOT / "artifacts/evaluations/mixed_scratch_pilot_20260915/protocol.json")
    rows = [r for r in old["evaluation"] if r["kind"] == "real"]
    assert len(rows) == 7
    cohort = []
    for row in rows:
        asset = row["files"]["input"]
        assert exp.sha(asset["path"]) == asset["sha256"]
        cohort.append({"id": row["sample_id"], "path": asset["path"], "sha256": asset["sha256"]})
    exp.write(OUT / "real_review_protocol.json", {
        "cohort": cohort, "annotation_used": False, "pixel_truth_available": False,
        "adapter_sha256": exp.sha(adapter.__file__), "native_tile_size": 512, "stride": 384,
        "repair": "Predicted mask -> Telea radius3 -> preserve original outside mask",
        "selection": "Both weights/thresholds frozen on synthetic development; no real-photo tuning",
        "scope": "Previously observed real photos; qualitative only, not a new blind real accuracy test"})
    print("Frozen 7 real inputs for qualitative native-size review.")


def export_configs():
    p = exp.check()
    frozen = exp.read(OUT / "frozen_selections.json")
    for arm in models.ARMS:
        assert exp.sha(OUT / arm / "best.pt") == frozen[arm]["checkpoint_sha256"]
        config = {
            "schema": "native512_line_research_detector_v1", "arm": arm,
            "threshold": frozen[arm]["threshold"], "checkpoint": str(OUT / arm / "best.pt"),
            "checkpoint_sha256": frozen[arm]["checkpoint_sha256"],
            "protocol": str(OUT / "protocol.json"), "protocol_sha256": exp.sha(OUT / "protocol.json"),
            "model_implementation_sha256": p["model_implementation_sha256"],
            "status": "research_only", "real_photo_validation": "qualitative only; no real pixel truth",
            "resize": False, "tile_size": 512, "stride": 384}
        exp.write(OUT / f"{arm}_research_detector.json", config)
        points = exp.read(OUT / "high_precision_selections.json")
        if arm in points:
            exp.write(OUT / f"{arm}_precision95_research_detector.json",
                      {**config, "threshold": points[arm]["threshold"],
                       "operating_point": "supplementary development precision95; actual confirmation precision reported separately"})


def run():
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert (OUT / "confirmation.json").exists(), "Complete fixed synthetic confirmation first"
    assert not (OUT / "real_review/records.json").exists(), "Preserve completed review"
    protocol = exp.read(OUT / "real_review_protocol.json")
    assert exp.sha(adapter.__file__) == protocol["adapter_sha256"]
    export_configs()
    parity = {}
    native_case = exp.check()["evaluation"]["confirmation"][0]
    for arm in models.ARMS:
        detector = NativeLineMethodDetector(OUT / f"{arm}_research_detector.json", device="cuda")
        detail = detector.detect_with_details(exp.rgb(native_case["files"]["input"]["path"]))
        with np.load(OUT / arm / "confirmation/scores" / f'{native_case["id"]}.npz') as saved:
            reference = saved["score"]
        difference = float(np.max(np.abs(detail.score - reference)))
        assert difference <= 1e-6
        assert np.array_equal(detail.mask, (reference >= detail.metadata["threshold"]).astype(np.uint8) * 255)
        parity[arm] = {"score_difference": difference, "native512_mask_exact": True}
    exp.write(OUT / "real_review_adapter_parity.json", parity)
    results = []
    for row in protocol["cohort"]:
        sid = row["id"]
        assert exp.sha(row["path"]) == row["sha256"]
        original = exp.rgb(row["path"])
        folder = OUT / "real_review" / sid
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["path"], folder / "input.png")
        record = {"id": sid, "shape": list(original.shape), "input_sha256": row["sha256"], "methods": {}}
        for arm in models.ARMS:
            detector = NativeLineMethodDetector(OUT / f"{arm}_research_detector.json", device="cuda")
            detail = detector.detect_with_details(original)
            mask = detail.mask
            restored = repair(original, mask)
            Image.fromarray(mask).save(folder / f"{arm}_mask.png")
            Image.fromarray(restored).save(folder / f"{arm}_repair.png")
            Image.fromarray(overlay(original, mask)).save(folder / f"{arm}_overlay.png")
            np.savez_compressed(folder / f"{arm}_scores.npz", score=detail.score)
            assert mask.shape == original.shape[:2] and np.array_equal(restored[mask == 0], original[mask == 0])
            record["methods"][arm] = {"coverage": float((mask > 0).mean()), "metadata": detail.metadata,
                                       "mask_sha256": exp.sha(folder / f"{arm}_mask.png"),
                                       "repair_sha256": exp.sha(folder / f"{arm}_repair.png")}
        results.append(record)
        print("Reviewed native input", sid, original.shape, flush=True)
    exp.write(OUT / "real_review/records.json", results)
    report()
    verify()


def report():
    results = exp.read(OUT / "real_review/records.json")
    observation_path = OUT / "real_review/observations.json"
    observations = exp.read(observation_path) if observation_path.exists() else {"summary": "", "cases": {}}
    cards = []
    for row in results:
        sid = row["id"]
        panels = [("输入", "input.png"), ("U-Net 检测", "unet_rgb_overlay.png"),
                  ("SegFormer 检测", "segformer_b0_overlay.png"),
                  ("U-Net + Telea", "unet_rgb_repair.png"),
                  ("SegFormer + Telea", "segformer_b0_repair.png")]
        figures = "".join(f'<figure><figcaption>{label}</figcaption><a href="{sid}/{filename}" target="_blank"><img loading="lazy" src="{sid}/{filename}"></a></figure>' for label, filename in panels)
        note = html.escape(observations["cases"].get(sid, ""))
        cards.append(f'<article><h2>{html.escape(sid)}</h2><p>原尺寸 {row["shape"][1]}×{row["shape"][0]}；选中面积 U-Net {row["methods"]["unet_rgb"]["coverage"]:.2%}，SegFormer {row["methods"]["segformer_b0"]["coverage"]:.2%}。面积仅为描述，不能当准确率。</p><p>目视记录：{note}</p><div class="grid">{figures}</div></article>')
    summary = '<p style="background:#244652;padding:16px">助手目视结论：' + html.escape(observations["summary"]) + '</p>' if observations["summary"] else ""
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>真实照片：新旧检测器目视对照</title><style>body{font:17px system-ui,"Microsoft YaHei",sans-serif;background:#10202a;color:#edf6f7;margin:0}main{max-width:1600px;margin:auto;padding:28px}a{color:#8de3f7}p{line-height:1.7}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%}article{border-top:1px solid #435964;padding:24px 0}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style><main><h1>真实照片：自动检测 → Telea</h1><p>两种检测器的权重和阈值均在这批图像推理前固定；原生 512 重叠裁块、不缩放、没有手绘掩码。点击图片可查看原尺寸。7 张照片在历史研究中出现过，本页只有定性对照，没有真实像素标签，不能由选中面积断言召回或误检率。</p>''' + summary + '''<p><a href="../index.html">合成确认与学习曲线</a> · <a href="records.json">输入与模型记录</a> · <a href="observations.json">目视记录与限制</a></p>''' + "".join(cards) + "</main></html>"
    (OUT / "real_review/index.html").write_text(page, encoding="utf-8")


def verify():
    protocol = exp.read(OUT / "real_review_protocol.json")
    assert exp.sha(adapter.__file__) == protocol["adapter_sha256"]
    records = exp.read(OUT / "real_review/records.json")
    inputs = {r["id"]: r for r in protocol["cohort"]}
    for record in records:
        sid = record["id"]
        folder = OUT / "real_review" / sid
        original = exp.rgb(folder / "input.png")
        assert exp.sha(folder / "input.png") == inputs[sid]["sha256"]
        for arm, item in record["methods"].items():
            mask = exp.gray(folder / f"{arm}_mask.png")
            restored = exp.rgb(folder / f"{arm}_repair.png")
            with np.load(folder / f"{arm}_scores.npz") as saved:
                score = saved["score"]
            assert np.array_equal(mask, (score >= item["metadata"]["threshold"]).astype(np.uint8) * 255)
            assert np.array_equal(restored, repair(original, mask))
            assert np.array_equal(restored[mask == 0], original[mask == 0])
            assert exp.sha(folder / f"{arm}_mask.png") == item["mask_sha256"]
            assert exp.sha(folder / f"{arm}_repair.png") == item["repair_sha256"]
    exp.write(OUT / "real_review/verification.json", {"status": "passed", "real_inputs": 7,
                 "masks_and_repairs_replayed": 14, "native_sizes_preserved": True, "manual_masks": False})
    print("Verified 14 native-size real-photo repairs; outside masks unchanged.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "report", "verify"))
    {"prepare": prepare, "run": run, "report": report, "verify": verify}[parser.parse_args().action]()
