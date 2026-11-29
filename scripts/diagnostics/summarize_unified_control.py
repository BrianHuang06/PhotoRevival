"""Post-run display and checks; never changes the frozen experiment or data."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/unified_training_control_20260921"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    assert read("status.json")["status"] == "complete"
    records, summary, protocol = read("records.json"), read("summary.json"), read("protocol.json")
    assert len(records) == 1704
    rows = {r["record_id"]: r for r in protocol["validation"]}
    assert len(rows) == 213
    for arm in ("legacy", "unified"):
        training = read(f"training_{arm}.json")["summary"]
        assert training["optimizer_steps"] == 429
        assert training["train_samples"] == 1713
        assert training["skipped_overflow_updates"] == 0
    assert read("initial_legacy.json") == read("initial_unified.json")
    assert read("stochastic_inputs_legacy.json") == read("stochastic_inputs_unified.json")
    class GalleryLinks(HTMLParser):
        images = 0

        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in {"src", "href"}:
                    assert (OUT / value).resolve().is_file(), value
            if tag == "img":
                self.images += 1

    gallery = GalleryLinks()
    gallery.feed((OUT / "index.html").read_text(encoding="utf-8"))
    assert gallery.images == 2130
    by_pair = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_pair[record["record_id"]][record["method"]].append(record["scores"]["masked_mse"])
        assert record["scores"]["outside_input_mae"] == 0
    for methods in by_pair.values():
        assert {k: len(v) for k, v in methods.items()} == {
            "input": 1, "telea": 1, "base": 2, "legacy": 2, "unified": 2}
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 23)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    details = {}
    for domain in summary["domains"]:
        ids = [rid for rid, row in rows.items() if row["source_dataset"] == domain]
        delta = {rid: statistics.mean(by_pair[rid]["unified"]) - statistics.mean(by_pair[rid]["legacy"]) for rid in ids}
        ordered = sorted(ids, key=lambda rid: (delta[rid], rid))
        chosen = [ordered[-1], ordered[len(ordered)//2], ordered[0]]
        selection = []
        canvas = Image.new("RGB", (1920, 1235), "#f5f3ee")
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 10), "统一规则 vs 旧规则：按两种子平均破损区域 MSE 差值排序", font=font, fill="#18382d")
        draw.text((16, 46), "依次展示最差、中位、最好单张样本；图片固定显示种子 42。完整结果见 index.html。", font=small, fill="#333333")
        for rank, (rid, label) in enumerate(zip(chosen, ("最差差值", "中位差值", "最好差值"))):
            row = rows[rid]
            top = 85 + rank * 380
            draw.text((16, top), f"{label}  |  {rid}  |  新减旧 MSE：{delta[rid]:+.3f}（负数为改善）", font=small, fill="#18382d")
            panels = [("干净参考", ROOT/row["clean_path"]), ("破损输入", ROOT/row["degraded_path"]),
                      ("Telea", OUT/"predictions"/rid/"telea.png"),
                      ("基础模型", OUT/"predictions"/rid/"base_42.png"),
                      ("旧规则重训", OUT/"predictions"/rid/"legacy_42.png"),
                      ("统一规则重训", OUT/"predictions"/rid/"unified_42.png")]
            for column, (title, path) in enumerate(panels):
                x = column * 320 + 8
                draw.text((x, top+32), title, font=font, fill="#18382d")
                with Image.open(path) as im:
                    tile = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (304, 304))
                canvas.paste(tile, (x+(304-tile.width)//2, top+70+(304-tile.height)//2))
            selection.append(dict(record_id=rid, rule=label, unified_minus_legacy=delta[rid]))
        suffix = "v3" if "v3" in domain else "v4"
        canvas.save(OUT/f"comparison_{suffix}.png")
        details[domain] = dict(pairs=len(ids), pair_wins=sum(d < 0 for d in delta.values()),
                               pair_ties=sum(d == 0 for d in delta.values()), selection=selection)
    details["checks"] = dict(records=1704, pairs=213, matched_stochastic_examples=1713,
                              outside_mask_unchanged=True, training_updates_each=429,
                              gallery_images=gallery.images, all_gallery_links_exist=True)
    (OUT/"display_audit.json").write_text(json.dumps(details, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
