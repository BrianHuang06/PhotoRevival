"""Freeze explicit visual decisions before any data-ablation training."""
from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.data.audit_detector_training_negatives import AUDIT, OUT
from scripts.training import compare_detector_zoo as base

# Coordinates refer to the unmodified512x512training reference. Ignore regions
# are deliberately wider than sparse traces; they are not positive real masks.
DECISIONS = {
    "T011": {"kind": "native_photo_defect", "note": "天空中有独立黑色圆形底片/纸面缺损；不将缺损强行监督成正常", "boxes": [[65, 20, 155, 245]]},
    "T018": {"kind": "native_linear_defect", "note": "光滑背景中的短白色弯曲细痕，与器械和台面结构分离", "lines": [[[45, 89], [49, 85], [50, 79], [53, 75]]]},
    "T022": {"kind": "native_linear_defect", "note": "人物左上背景内有与人物轮廓无关的斜细白痕；只忽略局部，不把衣褶当损伤", "lines": [[[93, 26], [105, 34], [114, 44]], [[123, 70], [111, 82], [98, 92], [78, 107]], [[47, 166], [64, 153], [80, 139]]]},
    "T025": {"kind": "native_linear_defect", "note": "天空内短弯曲白痕；保留上方真实电线作为正常负例", "lines": [[[89, 145], [83, 154], [76, 165], [70, 181], [70, 193]]]},
    "T027": {"kind": "uncertain_surface_mark", "note": "天空有细弧线/发丝状痕迹，无法确定完整边界；忽略而不赋正标签，不用于纹理提取", "boxes": [[265, 0, 486, 145]]},
    "T033": {"kind": "native_photo_defect", "note": "浅色地面上的零散深色扫描/纸面斑痕；保留建筑栏杆和石狮结构", "boxes": [[157, 350, 181, 397], [188, 419, 213, 445], [318, 364, 354, 412]]},
    "T040": {"kind": "uncertain_surface_mark", "note": "空背景密集点状磨损与颗粒混杂，不能全部当正常或全部当划痕；局部忽略，不作正样本模板", "boxes": [[10, 5, 496, 122]]},
    "T185": {"kind": "native_linear_defect", "note": "天空上细弧线跨越空背景，保留树枝及建筑边缘；仅作保留样式挑战，训练不提取其纹理", "boxes": [[5, 0, 208, 79]]},
    "T223": {"kind": "native_photo_defect", "note": "右下照片边沿的局部缺口，不把缺口当正常", "boxes": [[488, 480, 512, 512]]},
    "T240": {"kind": "uncertain_surface_mark", "note": "左侧空背景与边沿有磨损，无法分离原始纸纹；小范围忽略", "boxes": [[3, 205, 66, 504]]},
    "T271": {"kind": "native_linear_defect", "note": "人物右侧背景中的纸面折裂曲线，与裤子轮廓分离", "lines": [[[348, 245], [368, 256], [390, 264], [411, 263], [435, 255], [460, 254], [482, 247]], [[391, 265], [401, 280], [403, 300], [405, 324]]]},
    "T274": {"kind": "native_linear_defect", "note": "空背景的短竖白痕和下部横白痕；脸部、首饰与衣物保持正常监督", "lines": [[[122, 171], [122, 180], [121, 189]], [[81, 334], [104, 335], [129, 335], [159, 334]]], "boxes": [[77, 201, 93, 216]]},
    "T314": {"kind": "uncertain_surface_mark", "note": "帽子上方空背景中的细斜线；帽子羽毛不忽略", "lines": [[[168, 2], [240, 22], [317, 40], [424, 61]]]},
    "T399": {"kind": "uncertain_surface_mark", "note": "地面竖向亮线可能为扫描损伤，也可能为场景细节；只局部忽略，不作纹理模板", "boxes": [[323, 391, 345, 512]]},
    "T417": {"kind": "uncertain_surface_mark", "note": "前景深色区域有少量细白线，无法确证全部为划痕，保守忽略小走廊", "boxes": [[180, 413, 207, 485]]},
    "T431": {"kind": "native_linear_defect", "note": "黑色底边内的短弯曲白痕，与船体结构分开；仅作保留样式挑战", "lines": [[[324, 439], [329, 440], [333, 446], [340, 447], [346, 445], [351, 442]]]},
    "T537": {"kind": "native_linear_defect", "note": "左侧自上而下的连续纸面折痕；保留右侧格纹衣服作为正常负例", "lines": [[[31, 0], [34, 60], [36, 111], [42, 160], [48, 228], [50, 285], [50, 337], [53, 383], [55, 430], [56, 505]]], "width": 17},
}

# Sparse native residual templates. These are appearance approximations against
# a local median estimate, not clean/real paired truth or full damage boundaries.
TEMPLATES = [
    ("train", "T022", "bright", [[93, 26], [105, 34], [114, 44]], 7),
    ("train", "T022", "bright", [[123, 70], [111, 82], [98, 92], [78, 107]], 7),
    ("train", "T025", "bright", [[89, 145], [83, 154], [76, 165], [70, 181], [70, 193]], 9),
    ("train", "T271", "dark", [[348, 245], [368, 256], [390, 264], [411, 263], [435, 255], [460, 254], [482, 247]], 11),
    ("train", "T271", "dark", [[391, 265], [401, 280], [403, 300], [405, 324]], 9),
    ("train", "T274", "bright", [[122, 171], [122, 180], [121, 189]], 7),
    ("train", "T274", "bright", [[81, 334], [104, 335], [129, 335], [159, 334]], 9),
    ("train", "T537", "mixed", [[31, 1], [33, 20], [33, 38], [34, 60], [35, 90]], 13),
    ("challenge", "T018", "bright", [[45, 89], [49, 85], [50, 79], [53, 75]], 7),
    ("challenge", "T185", "dark", [[23, 41], [42, 26], [60, 10], [75, 0]], 9),
    ("challenge", "T185", "dark", [[114, 1], [118, 22], [128, 41], [147, 57], [173, 68]], 11),
    ("challenge", "T431", "bright", [[324, 439], [329, 440], [333, 446], [340, 447], [346, 445], [351, 442]], 7),
]

REVIEWED_SHEETS = [
    "T000_T001_T002_T003_T004_T005", "T006_T007_T008_T009_T010_T011", "T012_T013_T014_T015_T016_T017", "T018_T019_T020_T021_T022_T023",
    "T024_T025_T027_T033_T040_T054", "T092_T093_T115_T142_T173_T185", "T270_T271_T272_T273_T274_T275",
    "T033_T040_T061_T145_T185_T223", "T233_T240_T259_T271_T274_T399", "T406_T416_T431_T432_T457_T518", "T537_T561_T569_T570_T202_T212",
    "T225_T229_T251_T299_T314_T336", "T363_T371_T413_T415_T417_T478", "T490_T522_T553_T223_T054_T027",
]


def freeze():
    assert not (AUDIT / "frozen_audit.json").exists(), "Preserve frozen audit"
    manifest = base.read(AUDIT / "manifest.json")
    # Correct the screening description: generating a native sheet is not review.
    manifest["selection"] = "Overview571; native sheets generated for all non-image- IDs plus top20responses and16seededrandom; only frozen_audit reviewed_sheets lists actual native inspection"
    base.write(AUDIT / "manifest.json", manifest)
    rows = {r["audit_id"]: r for r in manifest["records"]}
    reviewed_ids = sorted({aid for group in REVIEWED_SHEETS for aid in group.split("_")})
    result, template_rows = [], []
    (AUDIT / "ignore").mkdir(exist_ok=True)
    (AUDIT / "overlays").mkdir(exist_ok=True)
    (AUDIT / "templates").mkdir(exist_ok=True)
    for aid, decision in DECISIONS.items():
        assert aid in reviewed_ids
        mask = np.zeros((512, 512), np.uint8)
        for x0, y0, x1, y1 in decision.get("boxes", []):
            mask[y0:y1, x0:x1] = 255
        for line in decision.get("lines", []):
            cv2.polylines(mask, [np.array(line, np.int32)], False, 255, decision.get("width", 9))
        path = AUDIT / "ignore" / f"{aid}.png"
        Image.fromarray(mask).save(path)
        image = base.rgb(rows[aid]["clean_path"])
        painted = image.copy()
        painted[mask > 0] = np.rint(.55 * painted[mask > 0] + .45 * np.array([255, 180, 30])).astype(np.uint8)
        panel = Image.new("RGB", (1024, 540), (20, 30, 40))
        panel.paste(Image.fromarray(image), (0, 28))
        panel.paste(Image.fromarray(painted), (512, 28))
        draw = ImageDraw.Draw(panel)
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
        draw.text((5, 3), f"{aid} 原始训练参考", fill="white", font=font)
        draw.text((517, 3), "橙色：本轮忽略区；不是划痕正标签", fill="white", font=font)
        panel.save(AUDIT / "overlays" / f"{aid}.png")
        result.append({"audit_id": aid, "source_id": rows[aid]["source_id"], "clean_path": rows[aid]["clean_path"],
                       "clean_sha256": rows[aid]["clean_sha256"], **decision, "ignore_path": str(path),
                       "ignore_sha256": base.sha(path), "ignored_pixels": int((mask > 0).sum())})
    for n, (partition, aid, polarity, points, width) in enumerate(TEMPLATES):
        image = base.rgb(rows[aid]["clean_path"])
        corridor = np.zeros((512, 512), np.uint8)
        cv2.polylines(corridor, [np.array(points, np.int32)], False, 255, width)
        residual = image.astype(np.float32) - cv2.medianBlur(image, 9).astype(np.float32)
        if polarity == "bright":
            support = (corridor > 0) & (residual.mean(2) >= 2)
        elif polarity == "dark":
            support = (corridor > 0) & (residual.mean(2) <= -2)
        else:
            support = (corridor > 0) & (np.abs(residual).max(2) >= 2)
        assert int(support.sum()) >= 5, (aid, int(support.sum()))
        y, x = np.where(corridor > 0)
        box = [max(0, int(x.min()) - 2), max(0, int(y.min()) - 2), min(512, int(x.max()) + 3), min(512, int(y.max()) + 3)]
        x0, y0, x1, y1 = box
        delta = np.where(support[..., None], residual, 0)[y0:y1, x0:x1].copy()
        path = AUDIT / "templates" / f"{partition}_{n:02d}_{aid}.npz"
        np.savez_compressed(path, residual=delta.astype(np.float32), support=support[y0:y1, x0:x1])
        template_rows.append({"id": path.stem, "partition": partition, "audit_id": aid, "source_id": rows[aid]["source_id"],
                              "source_sha256": rows[aid]["clean_sha256"], "path": str(path), "sha256": base.sha(path), "box": box,
                              "polarity": polarity, "support_pixels": int(support.sum()),
                              "absolute_contrast_median": float(np.median(np.abs(residual[support]))), "points": points, "width": width})
    train_styles = {r["source_id"] for r in template_rows if r["partition"] == "train"}
    challenge_styles = {r["source_id"] for r in template_rows if r["partition"] == "challenge"}
    assert not train_styles & challenge_styles
    frozen = {"schema": "explicit_training_weak_negative_ignore_v1", "origin": "Assistant visual review; not independently adjudicated real ground truth",
              "overview_reviewed": 571, "native_reviewed": len(reviewed_ids), "native_reviewed_ids": reviewed_ids,
              "reviewed_sheets": [{"path": str(AUDIT / f"detail_{name}.png"), "sha256": base.sha(AUDIT / f"detail_{name}.png")} for name in REVIEWED_SHEETS],
              "overview_sheets": [{"path": p, "sha256": base.sha(p)} for p in manifest["overview_sheets"]],
              "screening_manifest_sha256": base.sha(AUDIT / "manifest.json"), "decisions": result, "templates": template_rows,
              "confirmed_native_linear_sources": sum(r["kind"] == "native_linear_defect" for r in result),
              "native_other_defect_sources": sum(r["kind"] == "native_photo_defect" for r in result),
              "uncertain_sources": sum(r["kind"] == "uncertain_surface_mark" for r in result),
              "total_ignored_pixels": sum(r["ignored_pixels"] for r in result),
              "all_training_pixels": 571 * 512 * 512, "positive_real_labels_added": False,
              "normal_examples_preserved": {"T061": "扫描中的文字/桅杆", "T093": "水面芦苇与倒影", "T251": "树根和枝条", "T363": "洞窟石材裂缝", "T537": "右侧格纹衣服；仅左侧纸折痕忽略"},
              "scope_limit": "Overview cannot clear subpixel defects. Unreviewed regions remain the original weak-negative supervision; this is a targeted conflict-removal experiment, not a certified clean dataset.",
              "template_limit": "Residuals against a local median are appearance approximations; they may retain local grain. They are used only to synthesize exact changed-pixel training/challenge labels, never real accuracy labels.",
              "challenge_limit": "Template source IDs are disjoint between train/challenge but all are historical training backgrounds; not fully unseen real photos.",
              "script_sha256": base.sha(__file__)}
    base.write(AUDIT / "frozen_audit.json", frozen)
    (AUDIT / "frozen_audit.sha256").write_text(base.sha(AUDIT / "frozen_audit.json"), encoding="ascii")
    print({k: frozen[k] for k in ("native_reviewed", "confirmed_native_linear_sources", "native_other_defect_sources", "uncertain_sources", "total_ignored_pixels")}, flush=True)
    print("Residual templates", [(r["id"], r["support_pixels"]) for r in template_rows], flush=True)


if __name__ == "__main__":
    freeze()
