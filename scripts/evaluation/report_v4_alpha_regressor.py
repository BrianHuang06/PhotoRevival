"""Create visual and written reports for the locked v4 alpha-regression run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from pilot_v4_writeback_strength import open_image

RUN = ROOT / "artifacts/evaluations/v4_alpha_regression_fp32_20260917"
DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
GEN = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917"


def blend(generated, degraded, alpha):
    return np.clip(generated * alpha[..., None] + degraded * (1 - alpha[..., None]), 0, 255).round().astype(np.uint8)


def main() -> None:
    assert json.loads((RUN / "status.json").read_text())["status"] == "complete"
    records = json.loads((RUN / "records.json").read_text(encoding="utf-8"))
    restore = json.loads((RUN / "restoration_records.json").read_text(encoding="utf-8"))
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    output_dir = RUN / "visual_report"; output_dir.mkdir(exist_ok=False)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 19)
    for record in records:
        if record["split"] != "test" or record["level"] != "medium": continue
        sample_id = record["sample_id"]
        with np.load(record["probability_path"]) as values:
            probabilities = {key: values[key].copy() for key in values.files}
        degraded_image = open_image(Path(next(item for item in json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))["evaluation"] if item["sample_id"] == sample_id)["degraded_path"]))
        clean_image = open_image(Path(next(item for item in json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))["evaluation"] if item["sample_id"] == sample_id)["clean_path"]))
        row = next(item for item in json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))["evaluation"] if item["sample_id"] == sample_id)
        oracle = np.asarray(open_image(DATA / row["alpha_path"], "L"), dtype=np.float32) / 255.0
        generated = np.asarray(open_image(GEN / "predictions" / f"{sample_id}_s40_hard.png"), dtype=np.float32)
        degraded = np.asarray(degraded_image, dtype=np.float32)
        alpha_output = Image.fromarray(blend(generated, degraded, probabilities["alpha"]))
        binary_output = Image.fromarray(blend(generated, degraded, probabilities["binary"]))
        oracle_output = Image.fromarray(blend(generated, degraded, oracle))
        alpha_output.save(output_dir / f"{sample_id}_alpha_restored.png")
        panels = [(degraded_image, "破损输入"), (clean_image, "干净真值"), (binary_output, "二值检测写回"), (alpha_output, "连续强度写回"), (oracle_output, "真实 alpha 上限")]
        cell_w, cell_h, label_h = 300, 280, 38
        sheet = Image.new("RGB", (cell_w * 5, cell_h + label_h), (244, 242, 234)); draw = ImageDraw.Draw(sheet)
        for index, (image, label) in enumerate(panels):
            copy = image.copy(); copy.thumbnail((cell_w - 10, cell_h - 10), Image.Resampling.LANCZOS)
            sheet.paste(copy, (index * cell_w + (cell_w - copy.width) // 2, label_h + (cell_h - copy.height) // 2)); draw.text((index * cell_w + 7, 6), label, font=font, fill=(25, 45, 39))
        sheet.save(output_dir / f"{sample_id}_restoration.jpg", quality=94)
        alpha_panels = [(Image.fromarray((np.clip(probabilities["base"], 0, 1) * 255).astype(np.uint8)), "原检测概率"), (Image.fromarray((np.clip(probabilities["binary"], 0, 1) * 255).astype(np.uint8)), "二值微调概率"), (Image.fromarray((np.clip(probabilities["alpha"], 0, 1) * 255).astype(np.uint8)), "连续强度预测"), (Image.fromarray((oracle * 255).astype(np.uint8)), "真实 alpha")]
        alpha_sheet = Image.new("RGB", (cell_w * 4, cell_h + label_h), (244, 242, 234)); draw = ImageDraw.Draw(alpha_sheet)
        for index, (image, label) in enumerate(alpha_panels):
            copy = image.convert("RGB"); copy.thumbnail((cell_w - 10, cell_h - 10), Image.Resampling.LANCZOS)
            alpha_sheet.paste(copy, (index * cell_w + (cell_w - copy.width) // 2, label_h + (cell_h - copy.height) // 2)); draw.text((index * cell_w + 7, 6), label, font=font, fill=(25, 45, 39))
        alpha_sheet.save(output_dir / f"{sample_id}_alpha.jpg", quality=94)

    test = summary["alpha_summary"]["test"]["all"]
    r = summary["restoration_medium_test"]
    lines = ["# v4 连续破损强度识别实验", "", "同一底模、同一 300 步样本顺序、同一照片来源划分，比较原始检测器、二值微调和连续 alpha 微调。", "", "| 识别模型 | Test alpha MAE | Test alpha MSE | Pearson | 背景平均响应 |", "|---|---:|---:|---:|---:|", *[f"| {name} | {test[arm]['mean_mae']:.4f} | {test[arm]['mean_mse']:.5f} | {test[arm]['mean_pearson']:.4f} | {test[arm]['mean_background_mean']:.4f} |" for arm, name in (("base", "原始模型"), ("binary", "二值微调"), ("alpha", "连续强度微调"))], "", "| 写回方式 | PSNR | SSIM | 破损区 MSE | 优于输入 |", "|---|---:|---:|---:|---:|", *[f"| {name} | {r[arm]['mean_psnr_db']:.4f} | {r[arm]['mean_ssim']:.4f} | {r[arm]['mean_masked_mse']:.2f} | {r[arm]['better_than_input']}/5 |" for arm, name in (("input", "不修复"), ("base", "原始概率"), ("binary", "二值概率"), ("alpha", "连续强度概率"), ("oracle", "真实 alpha 上限"))], "", "连续强度模型明显抑制了二值模型的过度响应，并在五个中等破损测试来源上都轻微降低破损区误差。但 Pearson 相关性没有超过原模型，说明它主要学会了合适的输出幅度，局部强弱排序仍需改进。", "", "下一步应固定当前模型作为安全基线，实验多尺度/边缘监督或双头结构：一个头负责破损位置，一个头负责连续强度。"]
    (RUN / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "visuals": len(list(output_dir.glob("*.jpg"))), "report": str(RUN / "experiment_report.md")}, ensure_ascii=False), flush=True)


if __name__ == "__main__": main()
