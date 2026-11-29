"""Independent audit and visual report for the frozen 198-pair LoRA dev study."""
from __future__ import annotations

import hashlib
import html
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
OLD = ROOT / "artifacts/evaluations/diffusion_route_screen_20261007"
ARMS = ("plain", "masked")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def image(path: Path):
    with Image.open(path) as src:
        return src.convert("RGB")


def main() -> None:
    p_path = OUT / "evaluation_protocol.json"
    protocol = load(p_path)
    decision = load(OUT / "dev_decision.json")
    assert decision["selected_arm"] is None
    assert not (OUT / "predictions/test").exists(), "Locked blind test was opened"
    rows = protocol["dev"]
    assert len(rows) == 198 and len({r["source_id"] for r in rows}) == 66
    baseline = load(OLD / "records.json")
    old_by_key = {(r["record_id"], r["arm"], r["seed"]): r for r in baseline}
    source = defaultdict(lambda: defaultdict(list))
    level = defaultdict(lambda: defaultdict(list))
    checked = 0
    for row in rows:
        rid = row["record_id"]
        box = row["crop_box"]
        damaged = np.asarray(image(ROOT / row["degraded_path"]), dtype=np.int16)
        clean = np.asarray(image(ROOT / row["clean_path"]), dtype=np.int16)
        with Image.open(ROOT / row["mask_path"]) as src:
            mask = np.asarray(src.convert("L")) > 0
        assert damaged.shape == clean.shape == (512, 512, 3)
        assert mask.shape == (512, 512)
        assert np.array_equal(damaged[~mask], clean[~mask])
        x0, y0, x1, y1 = box
        local_mask = mask[y0:y1, x0:x1]
        assert local_mask.any()
        base = old_by_key[rid, "diffpir", 42]
        base_mse = base["scores"]["masked_mse"]
        for arm in ARMS:
            record_path = OUT / "predictions/dev" / arm / rid / "42.json"
            rec = load(record_path)
            assert rec["protocol_sha256"] == sha(p_path)
            assert rec["adapter_sha256"] == load(OUT / arm / "status.json")["adapter_sha256"]
            output_path = ROOT / rec["image_path"]
            assert sha(output_path) == rec["image_sha256"]
            output = np.asarray(image(output_path), dtype=np.int16)
            assert np.array_equal(output[~mask], damaged[~mask])
            delta = clean[y0:y1, x0:x1] - output[y0:y1, x0:x1]
            independent_mse = float(np.sum(np.square(delta[local_mask].astype(np.int64)), dtype=np.int64)
                                    / (3 * int(local_mask.sum())))
            assert math.isclose(independent_mse, rec["scores"]["masked_mse"], abs_tol=1e-9)
            source[row["source_id"]][arm].append(independent_mse - base_mse)
            level[row["level"]][arm].append(independent_mse - base_mse)
            checked += 1
    assert checked == 396 and len(source) == 66
    rng = np.random.default_rng(20261007)
    bootstrap = rng.integers(0, 66, size=(10000, 66))
    comparisons = {}
    for arm in ARMS:
        deltas = np.array([np.mean(source[sid][arm]) for sid in sorted(source)], dtype=np.float64)
        comparisons[arm] = {
            "mean_delta_mse": float(deltas.mean()),
            "relative_change_percent": float(100 * deltas.mean() /
                                             decision["source_equal_means"]["diffpir"]["masked_mse"]),
            "source_wins": int((deltas < 0).sum()),
            "source_count": 66,
            "bootstrap_ci95_for_delta": np.quantile(deltas[bootstrap].mean(axis=1), [.025, .975]).tolist(),
            "by_level": {kind: {"pairs": len(level[kind][arm]),
                                "mean_delta_mse": float(np.mean(level[kind][arm])),
                                "pair_wins": int((np.array(level[kind][arm]) < 0).sum())}
                         for kind in ("light", "medium", "heavy")},
        }
        assert math.isclose(comparisons[arm]["mean_delta_mse"],
                            decision["source_equal_means"][arm]["masked_mse"] -
                            decision["source_equal_means"]["diffpir"]["masked_mse"], abs_tol=1e-9)
    resources = {arm: {"training_seconds": load(OUT / arm / "progress.json")["elapsed_seconds"],
                       "training_peak_gpu_GiB": load(OUT / arm / "progress.json")["peak_gpu_GiB"],
                       "dev_inference_seconds": sum(load(OUT / "predictions/dev" / arm / row["record_id"] / "42.json")["stats"]["seconds"] for row in rows)}
                 for arm in ARMS}
    disk_bytes = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
    report = {"status": "stop_at_dev_gate", "tested_pairs": 198, "tested_sources": 66,
              "outputs_hashed_and_independently_rescored": checked,
              "outside_mask_pixels_unchanged": True,
              "blind_test_predictions": 0,
              "source_equal_means": decision["source_equal_means"],
              "comparisons_vs_frozen": comparisons,
              "selected_arm": None,
              "resources": resources, "experiment_disk_bytes": disk_bytes,
              "limitations": protocol["limitations"]}
    (OUT / "dev_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    review = OUT / "dev_review_sheets"
    review.mkdir(exist_ok=True)
    sheets = []
    for arm in ARMS:
        ordered = sorted(source, key=lambda sid: float(np.mean(source[sid][arm])))
        for tag, sid in (("best", ordered[0]), ("median", ordered[33]), ("worst", ordered[-1])):
            members = [r for r in rows if r["source_id"] == sid]
            member = min(members, key=lambda r: abs(
                load(OUT / "predictions/dev" / arm / r["record_id"] / "42.json")["scores"]["masked_mse"] -
                old_by_key[r["record_id"], "diffpir", 42]["scores"]["masked_mse"] -
                np.mean(source[sid][arm])))
            rid = member["record_id"]
            box = member["crop_box"]
            paths = [ROOT / member["degraded_path"], ROOT / member["clean_path"],
                     ROOT / old_by_key[rid, "telea", None]["image_path"],
                     ROOT / old_by_key[rid, "diffpir", 42]["image_path"],
                     ROOT / load(OUT / "predictions/dev" / arm / rid / "42.json")["image_path"]]
            labels = ("Damaged", "Clean", "Telea", "Frozen DiffPIR", arm)
            sheet = Image.new("RGB", (384 * len(paths), 430), "white")
            draw = ImageDraw.Draw(sheet)
            for col, (path, label) in enumerate(zip(paths, labels)):
                sheet.paste(image(path).crop(box), (col * 384, 0))
                draw.text((col * 384 + 6, 394), label, fill="black")
            d = float(np.mean(source[sid][arm]))
            draw.text((6, 413), f"source={sid}; level={member['level']}; source-mean MSE delta={d:+.3f}", fill="black")
            file = review / f"{arm}_vs_frozen_{tag}.png"
            sheet.save(file)
            sheets.append(file)
    links = "".join(f'<li><a href="{html.escape(path.relative_to(OUT).as_posix())}">{html.escape(path.name)}</a></li>' for path in sheets)
    table_rows = "".join(
        f'<tr><td>{label}</td><td>{decision["source_equal_means"][arm]["masked_mse"]:.3f}</td>'
        f'<td>{decision["source_equal_means"][arm]["damaged_edge_mae"]:.3f}</td></tr>'
        for arm, label in (("telea", "Telea"), ("diffpir", "冻结 DiffPIR"),
                           ("plain", "普通 LoRA"), ("masked", "破损区域 LoRA")))
    (OUT / "dev_index.html").write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>DiffPIR LoRA 开发集诊断</title>'
        '<style>body{font:16px sans-serif;max-width:1050px;margin:25px auto;line-height:1.6}img{max-width:100%;margin:12px 0}table{border-collapse:collapse}th,td{border:1px solid #bbb;padding:6px 12px}</style>'
        '<h1>DiffPIR LoRA 开发集诊断</h1><p>198 对、66 来源；两种 LoRA 均未通过预设门槛，独立测试集未运行。</p>'
        '<table><tr><th>方法</th><th>破损 MSE ↓</th><th>高梯度 MAE ↓</th></tr>' + table_rows + '</table>'
        '<p><a href="%E7%BB%93%E8%AE%BA.md">中文结论</a>；<a href="dev_audit.json">独立复核数据</a>；<a href="dev_source_metrics.json">逐来源指标</a>。</p>'
        f'<ul>{links}</ul>' + ''.join(f'<img src="{html.escape(path.relative_to(OUT).as_posix())}">' for path in sheets)
        + '</html>', encoding="utf-8")
    report["experiment_disk_bytes"] = sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())
    (OUT / "dev_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
