"""Version the sparse real-photo labels and audit the archived detector."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/work/real_scratch_assistant_v1_20261022"
AUTO = ROOT / "artifacts/evaluations/real_photo_auto_repair_20261022"
OUT = ROOT / "data/work/real_scratch_reviewed_v2_20261022"
REPORT = ROOT / "artifacts/evaluations/real_sparse_review_baseline_20261022"
R01_DISPUTED = [(420, 180), (442, 170), (477, 183), (480, 207), (452, 230), (410, 214)]
THRESHOLD = 0.4


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    return Path(os.path.relpath(path, ROOT)).as_posix()


def image(path, mode="RGB"):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode)).copy()


def stored_response(path):
    with np.load(path) as z:
        assert z.files == ["response"]
        response = z["response"].copy()
    assert response.dtype == np.float32 and response.ndim == 2 and np.isfinite(response).all()
    return response


def counts(label, prediction):
    positive, normal = label == 1, label == 0
    return {
        "core_pixels": int(positive.sum()),
        "core_detected": int((positive & prediction).sum()),
        "normal_pixels": int(normal.sum()),
        "normal_selected": int((normal & prediction).sum()),
        "unknown_pixels": int((label == 255).sum()),
        "crop_candidate_pixels": int(prediction.sum()),
        "crop_pixels": int(label.size),
    }


def overlay(original, labels, selected, mode):
    out = original.copy()
    if mode == "labels":
        normal = labels == 0
        out[normal] = np.rint(.50 * out[normal] + .50 * np.array([16, 202, 215])).astype(np.uint8)
        positive = labels == 1
        # Thicken the single-pixel core only for display.
        visible = cv2.dilate(positive.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out[visible] = np.rint(.25 * out[visible] + .75 * np.array([255, 58, 72])).astype(np.uint8)
    elif mode == "errors":
        normal_hit = (labels == 0) & selected
        missed_core = (labels == 1) & ~selected
        hit_core = (labels == 1) & selected
        for pixels, color in ((normal_hit, [255, 161, 31]),
                              (cv2.dilate(missed_core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0,
                               [247, 45, 235]),
                              (cv2.dilate(hit_core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0,
                               [80, 225, 102])):
            out[pixels] = np.rint(.25 * out[pixels] + .75 * np.array(color)).astype(np.uint8)
    else:
        out[selected] = np.rint(.40 * out[selected] + .60 * np.array([245, 60, 69])).astype(np.uint8)
    return out


def validate_inputs():
    dataset = read(BASE / "dataset.json")
    assert dataset["source_count"] == 30 and len(dataset["items"]) == 30
    assert {item["sample_id"] for item in dataset["items"]} == {f"R{i:02d}" for i in range(1, 31)}
    assert {item["partition"] for item in dataset["items"]} == {
        "train", "calibration", "heldout_current_round"}
    assert digest(BASE / "dataset.json") == read(BASE / "release.json")["file_hashes"][relative(BASE / "dataset.json")]
    return dataset


def build():
    assert not (OUT / "dataset.json").exists(), "New label version already exists"
    dataset = validate_inputs()
    rows = []
    for item in dataset["items"]:
        sid = item["sample_id"]
        x, y, w, h = item["roi"]
        crop_path = ROOT / item["crop_image_path"]
        label_path = ROOT / item["labels_path"]
        source_path = ROOT / item["image_path"]
        d = AUTO / "images" / sid
        original = image(crop_path)
        labels = image(label_path, "L")
        assert labels.shape == (h, w) and original.shape[:2] == (h, w)
        assert np.array_equal(image(source_path)[y:y + h, x:x + w], original)
        assert set(np.unique(labels)).issubset({0, 1, 255})
        if sid == "R01":
            polygon = np.zeros((h, w), np.uint8)
            cv2.fillPoly(polygon, [np.asarray(R01_DISPUTED, np.int32)], 1)
            labels[(polygon > 0) & (labels == 0)] = 255
        new_path = OUT / "labels" / f"{sid}.png"
        new_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels).save(new_path)
        response_path, mask_path = d / "response.npz", d / "mask.png"
        resp = stored_response(response_path)
        full_mask = image(mask_path, "L")
        assert resp.shape == full_mask.shape == image(source_path).shape[:2]
        assert np.array_equal(full_mask, (resp >= THRESHOLD).astype(np.uint8) * 255)
        selected = full_mask[y:y + h, x:x + w] > 0
        stats = counts(labels, selected)
        view = REPORT / "images" / sid
        view.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay(original, labels, selected, "labels")).save(view / "labels.png")
        Image.fromarray(overlay(original, labels, selected, "automatic")).save(view / "automatic.png")
        Image.fromarray(overlay(original, labels, selected, "errors")).save(view / "errors.png")
        rows.append({
            "id": sid, "partition": item["partition"], "source_id": item["source_id"],
            "roi": item["roi"], "source": relative(source_path), "source_sha256": item["export_sha256"],
            "image": relative(crop_path), "image_sha256": digest(crop_path),
            "label": relative(new_path), "label_sha256": digest(new_path),
            "response": relative(response_path), "response_sha256": digest(response_path),
            "automatic_mask": relative(mask_path), "automatic_mask_sha256": digest(mask_path),
            "stats": stats,
        })
        print(sid, item["partition"], stats["core_detected"], "/", stats["core_pixels"],
              stats["normal_selected"], "/", stats["normal_pixels"], flush=True)
    result = {
        "schema": "real_sparse_assistant_review_v2", "created_at": datetime.now(timezone.utc).isoformat(),
        "base_dataset_sha256": digest(BASE / "dataset.json"), "script_sha256": digest(__file__),
        "threshold": THRESHOLD, "items": rows,
        "revision": "R01 disputed bright chest cluster: previously labeled normal pixels inside its polygon become unknown (255). All other labels copy v1 exactly.",
        "label_origin": "assistant visual; not independent human ground truth",
        "label_semantics": {"0": "reviewed normal structure", "1": "scratch center core", "255": "unknown or unreviewed"},
        "use_limit": "Metrics cover only explicitly marked pixels; unknown pixels are excluded. Center cores are not complete repair masks.",
    }
    write(OUT / "dataset.json", result)
    render()
    verify()


def render():
    data = read(OUT / "dataset.json")
    cards = []
    for item in data["items"]:
        sid, s = item["id"], item["stats"]
        core = "—" if not s["core_pixels"] else f'{s["core_detected"]}/{s["core_pixels"]}'
        normal = "—" if not s["normal_pixels"] else f'{s["normal_selected"]}/{s["normal_pixels"]}'
        panels = []
        for name, title in (("labels", "修订标注：红划痕中心，青正常结构"),
                            ("automatic", "自动检测：红候选"), ("errors", "绿已检出，紫漏检，橙误选正常")):
            path = f"images/{sid}/{name}.png"
            panels.append(f'<figure><figcaption>{html.escape(title)}</figcaption><a href="{path}"><img loading="lazy" src="{path}" alt="{sid} {html.escape(title)}"></a></figure>')
        cards.append(f'<article id="{sid}"><h2>{sid} · {item["partition"]}</h2><p>已标中心检出 {core}；已标正常误选 {normal}。未标区域不计分。</p><div class="panels">{"".join(panels)}</div></article>')
    aggregate = {}
    for part in ("train", "calibration", "heldout_current_round"):
        stats = [r["stats"] for r in data["items"] if r["partition"] == part]
        aggregate[part] = {key: sum(r[key] for r in stats) for key in stats[0]}
    write(REPORT / "baseline.json", aggregate)
    rows = []
    for part, s in aggregate.items():
        rows.append(f'<tr><td>{part}</td><td>{s["core_detected"]}/{s["core_pixels"]} ({100*s["core_detected"]/s["core_pixels"]:.1f}%)</td><td>{s["normal_selected"]}/{s["normal_pixels"]} ({100*s["normal_selected"]/s["normal_pixels"]:.2f}%)</td></tr>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实划痕局部标注与基线错误</title><style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color-scheme:dark;background:#101a25;color:#e7f1f6}body{margin:0}main{max-width:1200px;margin:auto;padding:28px 22px 90px}a{color:#8ce2f5}p{line-height:1.7}h1{font-size:clamp(1.8rem,3vw,2.6rem)}
table{border-collapse:collapse;min-width:min(100%,750px)}td,th{padding:10px 13px;border-bottom:1px solid #455869;text-align:left}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px}figure{margin:0;background:#1b2e3e;padding:10px;border-radius:8px}img{display:block;width:100%;image-rendering:pixelated}
article{border-top:1px solid #43586a;padding:16px 0 20px;margin-top:20px}nav{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}nav a{padding:7px 10px;background:#263c4a;border-radius:6px}.notice{padding:14px;background:#1e3540;border-left:4px solid #65cbd8}@media(max-width:750px){.panels{grid-template-columns:1fr}}
</style><main><h1>真实划痕：局部标注与自动检测错误</h1>
<p>30 个按照片来源划分的原生裁块。R01 胸前身份不明亮斑由“正常”改为“未知”；其余像素沿用已查看的助手标注。自动检测复用保存的完整照片响应和固定阈值 0.4。</p>
<p class="notice">这些是助手标注的稀疏划痕中心与局部正常区域，尚无独立人工真值。绿色、紫色、橙色只针对已标像素；背景未标区域不得当作正常。图中细线为便于查看而加粗，计数仍使用原像素。</p>
<table><thead><tr><th>来源分组</th><th>已标划痕中心检出</th><th>已标正常误选</th></tr></thead><tbody>''' + ''.join(rows) + '''</tbody></table>
<p><a href="../../../data/work/real_scratch_reviewed_v2_20261022/dataset.json">版本化标签清单</a> · <a href="baseline.json">合计计数</a> · <a href="verification.json">核验</a></p>
<nav>''' + ''.join(f'<a href="#{r["id"]}">{r["id"]}</a>' for r in data["items"]) + '''</nav>''' + ''.join(cards) + '''</main></html>'''
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "index.html").write_text(page, encoding="utf-8")
    print("Rendered:", REPORT / "index.html")


def verify():
    data = read(OUT / "dataset.json")
    old = {r["sample_id"]: r for r in validate_inputs()["items"]}
    assert data["base_dataset_sha256"] == digest(BASE / "dataset.json")
    assert data["script_sha256"] == digest(__file__)
    assert len(data["items"]) == 30
    changed = 0
    for row in data["items"]:
        sid = row["id"]
        for key, sha_key in (("source", "source_sha256"), ("image", "image_sha256"),
                             ("label", "label_sha256"), ("response", "response_sha256"),
                             ("automatic_mask", "automatic_mask_sha256")):
            assert digest(ROOT / row[key]) == row[sha_key], (sid, key)
        a = image(ROOT / row["label"], "L")
        before = image(ROOT / old[sid]["labels_path"], "L")
        assert a.shape == before.shape and set(np.unique(a)).issubset({0, 1, 255})
        diff = a != before
        if sid == "R01":
            polygon = np.zeros(a.shape, np.uint8)
            cv2.fillPoly(polygon, [np.asarray(R01_DISPUTED, np.int32)], 1)
            assert np.all(diff <= ((polygon > 0) & (before == 0)))
            assert np.all(a[diff] == 255)
            changed += int(diff.sum())
        else:
            assert not diff.any(), sid
        x, y, w, h = row["roi"]
        resp = stored_response(ROOT / row["response"])
        full_mask = image(ROOT / row["automatic_mask"], "L")
        assert np.array_equal(full_mask, (resp >= THRESHOLD).astype(np.uint8) * 255)
        selected = full_mask[y:y + h, x:x + w] > 0
        assert row["stats"] == counts(a, selected)
        assert np.array_equal(image(ROOT / row["source"])[y:y + h, x:x + w], image(ROOT / row["image"]))
        for name in ("labels", "automatic", "errors"):
            assert np.array_equal(image(REPORT / "images" / sid / f"{name}.png"),
                                  overlay(image(ROOT / row["image"]), a, selected, name))
    assert changed > 0
    page = (REPORT / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"]+)"', page)
    for link in links:
        if link.startswith("#"):
            assert f'id="{link[1:]}"' in page
        elif link != "verification.json":
            assert (REPORT / link).is_file(), link
    result = {"status": "passed", "sources": 30, "r01_normal_to_unknown_pixels": changed,
              "baseline_reconstructed_from_archived_response": True,
              "all_other_labels_unchanged": True, "links_checked": len(links),
              "dataset_sha256": digest(OUT / "dataset.json"),
              "report_sha256": digest(REPORT / "index.html"),
              "assistant_labels_are_not_independent_truth": True}
    write(REPORT / "verification.json", result)
    print("Verified:", result["sources"], "sources; R01 revised", changed, "pixels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "render", "verify"))
    {"build": build, "render": render, "verify": verify}[parser.parse_args().action]()
