"""Training-only visual audit; model responses are candidates, never truth labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.training import compare_detector_zoo as previous

OUT = ROOT / "artifacts/evaluations/segformer_data_ablation_20261024"
AUDIT = OUT / "training_audit"
FONT = "C:/Windows/Fonts/msyh.ttc"


def prepare():
    import torch
    previous.configure()
    protocol = previous.check()
    AUDIT.mkdir(parents=True, exist_ok=True)
    assert not (AUDIT / "manifest.json").exists(), "Do not replace a completed screening"
    model = previous.load("segformer_b0", previous.OUT / "segformer_b0/best.pt")
    threshold = previous.read(previous.OUT / "segformer_b0/selection.json")["threshold"]
    records = []
    with torch.inference_mode():
        for index, row in enumerate(protocol["train"]):
            assert previous.sha(row["clean_path"]) == row["clean_sha256"]
            image = previous.rgb(row["clean_path"])
            assert image.shape == (512, 512, 3)
            score = model(previous.models.tensor(image, "cuda")).sigmoid()[0, 0].cpu().numpy()
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            residue = np.abs(gray.astype(np.float32) - cv2.medianBlur(gray, 5).astype(np.float32))
            records.append({"audit_id": f"T{index:03d}", "train_index": index, **row,
                            "candidate_pixels": int((score >= threshold).sum()),
                            "candidate_mean": float(score.mean()), "residue_p99": float(np.quantile(residue, .99))})
            if index % 100 == 0:
                print("Training-only screening", index, "/", len(protocol["train"]), flush=True)
    font = ImageFont.truetype(FONT, 14)
    sheets = []
    for start in range(0, len(records), 48):
        subset = records[start:start + 48]
        board = Image.new("RGB", (6 * 170, 8 * 196), (20, 30, 40))
        draw = ImageDraw.Draw(board)
        for n, row in enumerate(subset):
            x, y = (n % 6) * 170, (n // 6) * 196
            draw.text((x + 3, y + 3), f'{row["audit_id"]}  候选{row["candidate_pixels"]}', fill="white", font=font)
            with Image.open(row["clean_path"]) as im:
                board.paste(im.convert("RGB").resize((170, 170), Image.Resampling.LANCZOS), (x, y + 26))
        path = AUDIT / f"overview_{start // 48 + 1:02d}.png"
        board.save(path)
        sheets.append(str(path))
    rng = np.random.default_rng(2026102401)
    old = [r["audit_id"] for r in records if not r["source_id"].startswith("image-")]
    risk = [r["audit_id"] for r in sorted(records, key=lambda r: (-r["candidate_pixels"], r["audit_id"]))[:20]]
    sample = [records[int(i)]["audit_id"] for i in rng.choice(len(records), 16, replace=False)]
    previous.write(AUDIT / "manifest.json", {
        "schema": "training_weak_negative_visual_audit_v1", "parent_protocol_sha256": previous.sha(previous.OUT / "protocol.json"),
        "screening_checkpoint_sha256": previous.sha(previous.OUT / "segformer_b0/best.pt"), "screening_threshold": threshold,
        "candidate_semantics": "Model response is only a visual-review locator; never an automatic ignore mask or truth label",
        "selection": "Overview all571; native detail initial historical26 + top20model responses +16seededrandom; further visual followups allowed before training freeze",
        "initial_native_ids": sorted(set(old + risk + sample)), "overview_sheets": sheets, "records": records})
    detail(sorted(set(old + risk + sample)), records)
    print("Prepared", len(records), "overview records; native initial", len(set(old + risk + sample)), flush=True)


def detail(ids, records=None):
    if records is None:
        records = previous.read(AUDIT / "manifest.json")["records"]
    by_id = {r["audit_id"]: r for r in records}
    font = ImageFont.truetype(FONT, 16)
    for start in range(0, len(ids), 6):
        group = ids[start:start + 6]
        name = "detail_" + "_".join(group)
        board = Image.new("RGB", (2 * 512, 3 * 540), (20, 30, 40))
        draw = ImageDraw.Draw(board)
        for n, aid in enumerate(group):
            row = by_id[aid]
            x, y = (n % 2) * 512, (n // 2) * 540
            draw.text((x + 3, y + 3), f'{aid}  {row["source_id"][:42]}', fill="white", font=font)
            with Image.open(row["clean_path"]) as im:
                board.paste(im.convert("RGB"), (x, y + 28))
        board.save(AUDIT / f"{name}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "detail"))
    ap.add_argument("ids", nargs="*")
    args = ap.parse_args()
    prepare() if args.stage == "prepare" else detail(args.ids)
