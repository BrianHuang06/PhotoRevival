"""Build review sheets for assistant labeling of clean-photo detector responses."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "artifacts/evaluations/combined_alpha_structural_hard_negative_20260919"
INPUT = EVAL / "selected_structure_negatives.csv"
OUT = ROOT / "data/work/structure_negative_labels_assistant_v1"
SHEETS = OUT / "review_sheets"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SHEETS.mkdir(exist_ok=True)

    with INPUT.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 160:
        raise RuntimeError(f"expected 160 candidates, found {len(rows)}")

    index_rows = []
    for index, row in enumerate(rows, start=1):
        index_rows.append({
            "review_index": f"{index:03d}",
            "source_id": row["source_id"],
            "source_dataset": row["source_dataset"],
            "clean_path": row["clean_path"],
            "mask_path": str((EVAL / row["mask_path"]).relative_to(ROOT)).replace("\\", "/"),
            "mask_coverage": row["mask_coverage"],
            "masked_probability_mean": row["masked_probability_mean"],
            "masked_probability_max": row["masked_probability_max"],
        })
    with (OUT / "candidate_index.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)

    font = ImageFont.load_default(size=18)
    for page_start in range(0, len(rows), 16):
        canvas = Image.new("RGB", (1600, 1600), "#eeeeea")
        draw = ImageDraw.Draw(canvas)
        for offset, row in enumerate(rows[page_start:page_start + 16]):
            index = page_start + offset + 1
            tile_x = (offset % 4) * 400
            tile_y = (offset // 4) * 400
            clean_path = ROOT / row["clean_path"]
            mask_path = EVAL / row["mask_path"]
            with Image.open(clean_path) as source:
                clean = ImageOps.contain(source.convert("RGB"), (370, 330))
            with Image.open(mask_path) as source:
                mask_full = source.convert("L")
            mask_full = mask_full.resize(clean.size, Image.Resampling.NEAREST)
            red = Image.new("RGB", clean.size, (255, 20, 20))
            alpha = mask_full.point(lambda value: 190 if value > 0 else 0)
            overlay = Image.composite(red, clean, alpha)
            x = tile_x + 15 + (370 - overlay.width) // 2
            y = tile_y + 52 + (330 - overlay.height) // 2
            canvas.paste(overlay, (x, y))
            draw.rectangle((tile_x + 4, tile_y + 4, tile_x + 396, tile_y + 396), outline="#333", width=2)
            draw.text((tile_x + 10, tile_y + 8), f"{index:03d}  {row['source_id'][:31]}", fill="black", font=font)
            draw.text((tile_x + 10, tile_y + 29), f"coverage={float(row['mask_coverage']):.4f}", fill="black", font=font)
        end = min(page_start + 16, len(rows))
        canvas.save(SHEETS / f"candidates_{page_start + 1:03d}_{end:03d}.jpg", quality=94)
    print(f"wrote {len(rows)} candidates and {(len(rows) + 15) // 16} sheets to {OUT}")


if __name__ == "__main__":
    main()
