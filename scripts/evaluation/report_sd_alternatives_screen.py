"""Read-only verification and HTML report for the fixed 10+1 SD screen.

Only this screen's records.json, summary.json and index.html are written.
No model imports, image modifications, GPU work or network access are needed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import html
import json
import math
import os
from pathlib import Path
import struct
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "artifacts/evaluations/osediff_screen_20261016"
OUT = ROOT / "artifacts/evaluations/sd_alternatives_screen_20261016"
PROTOCOL = OLD / "protocol.json"
PROTOCOL_SHA = "35974b0033413a3870ba2865927ed1fe19906eac7e84ba3a42147e37d8e0eccb"
LABELS = {
    "input": "破损输入（不处理）",
    "telea": "Telea（真值掩码）",
    "sdxl_lora_full": "现有 SDXL＋LoRA（整图重测）",
    "osediff": "OSEDiff（原生整图）",
    "sd15_inpaint_native_s1": "SD1.5 Inpaint · 标准掩码 · strength 1.0",
    "diffbir_v21": "DiffBIR v2.1（原生整图）",
    "sd15_inpaint_s1": "SD1.5 Inpaint · 8×8 扩张 · strength 1.0（工程次臂）",
    "sd15_inpaint_s04": "SD1.5 Inpaint · 8×8 扩张 · strength 0.4（工程次臂）",
    "osediff_oracle_writeback": "OSEDiff＋真值区域写回（诊断）",
    "osediff_no_color_fix": "OSEDiff 无颜色校正（诊断）",
    "diffbir_v21_oracle_writeback": "DiffBIR＋真值区域写回（诊断）",
    "diffbir_stage1_diagnostic": "DiffBIR 第一阶段（诊断）",
}
PRIMARY = ("input", "telea", "sdxl_lora_full", "osediff", "sd15_inpaint_native_s1", "diffbir_v21")
SECONDARY = ("sd15_inpaint_s1", "sd15_inpaint_s04")
REQUIRED_NEW = ("sd15_inpaint_native_s1", "sd15_inpaint_s1", "sd15_inpaint_s04", "diffbir_v21")
METRICS = ("full_mse", "full_psnr_db", "masked_mse", "masked_psnr_db", "full_ssim",
           "outside_change_mae", "outside_reference_mae", "mask_fraction")


def read(path: Path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON value in {path}: {value}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=invalid)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local(value: str) -> Path:
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Path leaves project: {value}")
    return path


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Not a valid PNG header: {path}")
    return struct.unpack(">II", header[16:24])


def put(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def href(path: Path) -> str:
    return html.escape(quote(Path(os.path.relpath(path, OUT)).as_posix(), safe="/"), quote=True)


def label(method: str) -> str:
    if method in LABELS:
        return LABELS[method]
    if method.startswith("sd15_inpaint_") and "raw" in method:
        base = method.removesuffix("_raw")
        return LABELS.get(base, base) + " · 写回前输出（诊断）"
    return method + "（附加诊断）"


def category(method: str) -> str:
    return "primary" if method in PRIMARY else "secondary" if method in SECONDARY else "diagnostic"


def normalized_runtime(stats: dict) -> dict:
    """Normalize stored timing/VRAM units without changing inference records."""
    result = {}
    for target, alternatives in {
        "seconds": (("seconds", 1), ("elapsed_seconds", 1)),
        "peak_allocated_bytes": (("peak_allocated_bytes", 1), ("peak_gpu_allocated_mib", 1024**2)),
        "peak_reserved_bytes": (("peak_reserved_bytes", 1), ("peak_gpu_reserved_mib", 1024**2)),
    }.items():
        result[target] = None
        for source, factor in alternatives:
            value = stats.get(source)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid runtime value: {source}={value}")
                result[target] = value * factor
                break
    return result


def verified_record(path: Path, sample: dict) -> dict:
    record = read(path)
    for key in ("id", "source_id", "group"):
        if record[key] != sample[key]:
            raise ValueError(f"Wrong {key} in {path}")
    if path.stem != record["method"]:
        raise ValueError(f"Method/filename mismatch: {path}")
    image_path = local(record["image_path"])
    if sha(image_path) != record["image_sha256"]:
        raise ValueError(f"Output hash mismatch: {image_path}")
    if png_size(image_path) != tuple(sample["original_size"]):
        raise ValueError(f"Output is not native size: {image_path}")
    pixels = sample["original_size"][0] * sample["original_size"][1]
    if record["damaged_pixels"] + record["outside_pixels"] != pixels:
        raise ValueError(f"Pixel counts mismatch: {path}")
    if not 0 < record["damaged_pixels"] <= pixels:
        raise ValueError(f"Empty or invalid mask: {path}")
    if abs(record["mask_fraction"] - record["damaged_pixels"] / pixels) > 1e-10:
        raise ValueError(f"Mask fraction mismatch: {path}")
    for name in METRICS:
        value = record[name]
        if value is not None and (not isinstance(value, (float, int)) or not math.isfinite(value)):
            raise ValueError(f"Invalid {name}: {path}")
    for prefix in ("full", "masked"):
        mse, psnr = record[prefix + "_mse"], record[prefix + "_psnr_db"]
        if not 0 <= mse <= 255**2:
            raise ValueError(f"Invalid MSE: {path}")
        if mse == 0:
            if psnr is not None or not record["perfect_" + prefix]:
                raise ValueError(f"Invalid perfect PSNR encoding: {path}")
        elif psnr is None or abs(psnr - 10 * math.log10(255**2 / mse)) > 1e-7:
            raise ValueError(f"MSE/PSNR mismatch: {path}")
    if not -1.000001 <= record["full_ssim"] <= 1.000001:
        raise ValueError(f"Invalid SSIM: {path}")
    signature = record.get("stats", {}).get("inference_signature")
    if isinstance(signature, dict) and signature.get("protocol_sha256", PROTOCOL_SHA) != PROTOCOL_SHA:
        raise ValueError(f"Wrong source protocol: {path}")
    return {**record, "record_path": path.relative_to(ROOT).as_posix(),
            "record_sha256": sha(path), "category": category(record["method"])}


def collect():
    if sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("The fixed 10+1 protocol changed")
    protocol = read(PROTOCOL)
    samples = protocol["samples"]
    if len(samples) != 10 or len({row["id"] for row in samples}) != 10:
        raise ValueError("Expected exactly the fixed ten samples")
    records = []
    for sample in samples:
        for stem in ("degraded", "clean", "mask"):
            path = local(sample[stem + "_path"])
            if sha(path) != sample[stem + "_sha256"]:
                raise ValueError(f"Source hash mismatch: {path}")
            if png_size(path) != tuple(sample["original_size"]):
                raise ValueError(f"Source dimensions changed: {path}")
        old_dir = OLD / "predictions" / sample["id"]
        for method in ("input", "telea", "sdxl_lora_full", "osediff", "osediff_oracle_writeback", "osediff_no_color_fix"):
            path = old_dir / (method + ".json")
            if path.exists():
                records.append(verified_record(path, sample))
            elif method in PRIMARY:
                raise FileNotFoundError(f"Missing frozen baseline: {path}")
        for model_dir, prefix in (("sd15", "sd15_"), ("diffbir", "diffbir_")):
            for path in sorted((OUT / model_dir / "predictions" / sample["id"]).glob("*.json")):
                if not path.stem.startswith(prefix):
                    continue
                records.append(verified_record(path, sample))
    lookup = {(r["id"], r["method"]): r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate sample/method records")
    for sample in samples:
        baseline = lookup[(sample["id"], "input")]
        for record in (r for r in records if r["id"] == sample["id"]):
            for key in ("damaged_pixels", "outside_pixels", "mask_fraction"):
                if record[key] != baseline[key]:
                    raise ValueError(f"Evaluation support changed for {record['id']}/{record['method']}")
    return protocol, records, lookup


def means(records, lookup):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["group"], record["method"])].append(record)
    rows = []
    for (group, method), members in grouped.items():
        row = dict(group=group, method=method, label=label(method), category=category(method), n=len(members))
        for key in METRICS:
            values = [r[key] for r in members if r[key] is not None]
            row[key] = sum(values) / len(values) if values else None
        row["perfect_full_count"] = sum(r["perfect_full"] for r in members)
        row["perfect_masked_count"] = sum(r["perfect_masked"] for r in members)
        for comparator in ("input", "telea", "sdxl_lora_full", "osediff"):
            row["full_wins_over_" + comparator] = sum(
                r["full_mse"] < lookup[(r["id"], comparator)]["full_mse"] for r in members)
            row["mask_wins_over_" + comparator] = sum(
                r["masked_mse"] < lookup[(r["id"], comparator)]["masked_mse"] for r in members)
        stats = [normalized_runtime(r.get("stats", {})) for r in members]
        seconds = [s["seconds"] for s in stats if isinstance(s.get("seconds"), (float, int))]
        row["runtime"] = {"n": len(seconds), "mean_seconds": sum(seconds) / len(seconds) if seconds else None,
                          "min_seconds": min(seconds) if seconds else None, "max_seconds": max(seconds) if seconds else None}
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            values = [s[key] for s in stats if isinstance(s.get(key), (float, int))]
            row["runtime"][key] = max(values) if values else None
        rows.append(row)
    order = {method: i for i, method in enumerate(LABELS)}
    return sorted(rows, key=lambda r: (r["group"] != "thin", order.get(r["method"], 99), r["method"]))


def collect_real(protocol):
    records = []
    for sample in protocol.get("real_samples", []):
        source = local(sample["degraded_path"])
        source_hash = sha(source)
        if sample.get("degraded_sha256", source_hash) != source_hash:
            raise ValueError(f"Real source changed: {source}")
        size = png_size(source)
        records.append(dict(id=sample["id"], method="input", image_path=sample["degraded_path"],
                            image_sha256=source_hash, source="fixed_protocol"))
        old_record = OLD / "real" / (sample["id"] + ".json")
        paths = [(old_record, "osediff")] if old_record.exists() else []
        for model in ("sd15", "diffbir"):
            paths.extend((path, None) for path in sorted((OUT / model / "real").glob(sample["id"] + "*.json")))
        paths.extend((path, None) for path in sorted(
            (OUT / "sd15" / "predictions" / sample["id"]).glob("sd15_*.json")))
        for path, method in paths:
            record = read(path)
            if record["id"] != sample["id"]:
                raise ValueError(f"Wrong real sample: {path}")
            output = local(record.get("image_path") or record["output_path"])
            output_hash = sha(output)
            if record.get("image_sha256", output_hash) != output_hash:
                raise ValueError(f"Real output hash mismatch: {path}")
            if png_size(output) != size:
                raise ValueError(f"Real output is not native size: {output}")
            if record.get("input_path") and sha(local(record["input_path"])) != source_hash:
                raise ValueError(f"Real input mismatch: {path}")
            records.append({**record, "method": method or record["method"],
                            "image_path": output.relative_to(ROOT).as_posix(), "image_sha256": output_hash,
                            "hash_verified_against_record": "image_sha256" in record,
                            "runtime_normalized": normalized_runtime(record.get("stats", {})),
                            "record_path": path.relative_to(ROOT).as_posix(), "record_sha256": sha(path)})
    keys = [(r["id"], r["method"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate real sample/method")
    return records


def figure(path: Path, title: str) -> str:
    return (f'<figure><a href="{href(path)}" target="_blank"><img loading="lazy" src="{href(path)}" '
            f'alt="{html.escape(title, quote=True)}"></a><figcaption>{html.escape(title)}</figcaption></figure>')


def table(rows) -> str:
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"
    result = ['<div class="scroll"><table><thead><tr><th>方法</th><th>n / 5</th><th>PSNR ↑</th>'
              '<th>损伤区 MSE ↓</th><th>SSIM ↑</th><th>正常区改动 MAE ↓</th>'
              '<th>整图胜输入</th><th>损伤区胜输入</th><th>损伤区胜 Telea</th></tr></thead><tbody>']
    for row in rows:
        n = row["n"]
        cells = [row["label"], f"{n}/5", fmt(row["full_psnr_db"]), fmt(row["masked_mse"]),
                 fmt(row["full_ssim"]), fmt(row["outside_change_mae"]),
                 f'{row["full_wins_over_input"]}/{n}', f'{row["mask_wins_over_input"]}/{n}',
                 f'{row["mask_wins_over_telea"]}/{n}']
        result.append("<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in cells) + "</tr>")
    return "".join(result) + "</tbody></table></div>"


def render(protocol, records, lookup, summary, real):
    status = "结果完整" if summary["complete"] else "尚未完成：下表仅展示已核验的结果"
    body = [f'<h1>SD 系修复起点：固定样本对照</h1><p class="status">{status}</p>',
            '<p>同一批 5 张局部破损、5 张大范围做旧开发样本，另加 1 张无参考真实照片。'
            '本轮不训练。结果用于筛选后续起点，不是独立测试集或论文复现分数。</p>',
            '<p>各方法最终都回原尺寸评价。参考图是叠加本次纹理前的源图，可能保留原有颗粒、模糊和小缺陷。'
            '两组单独汇总，每张图同权；n 不足 5 时是部分结果，不据此排序。</p>',
            '<p class="note">Telea、SDXL 和 SD1.5 Inpaint 使用已知合成破损掩码；Inpaint/SDXL 的正常区域保护来自写回。'
            'OSEDiff、DiffBIR 主结果是无掩码整图输出。各模型工作分辨率与计算量不同。'
            '这比较的是可用修复流程，不是等条件架构优劣。区域写回和写回前输出只列为诊断。</p>',
            '<p>SD1.5 的主设置是未经 8×8 扩张的标准工作掩码、strength 1.0；扩张掩码的 1.0 与 0.4 均完整保留为工程次臂，不逐图挑最好结果。'
            '几何审查发现扩张会额外遮掉正常上下文，因此在首次候选输出产生前加入标准掩码主臂。'
            'SDXL 工作长边 1024，SD1.5 为 512；相同 8×8 扩张对应不同的原图覆盖尺度，不能视为相同掩码条件。'
            '这里 strength 控制去噪强度；DiffBIR 配置中的 strength 控制 ControlNet 条件强度，两者不能按同一参数比较。'
            'SD1.5、DiffBIR 本轮直接使用公开预训练权重，没有训练本项目 LoRA；旧 SDXL 使用已有实验 LoRA。'
            '“胜输入”和“胜 Telea”均按同一张图严格比较，平局不计胜。PSNR 为 RGB 全图分数，不能与论文 Y 通道超分分数直接对照。</p>']
    if summary["missing"]:
        body.append('<details open><summary>待完成项目</summary><ul>' + ''.join('<li>' + html.escape(x) + '</li>' for x in summary["missing"]) + '</ul></details>')
    for group, name in (("thin", "局部破损 · 5 个来源"), ("aging", "大范围做旧 · 5 个来源")):
        body.append('<section><h2>' + name + '</h2>')
        body.append(table([r for r in summary["summary"] if r["group"] == group and r["category"] == "primary"]))
        other = [r for r in summary["summary"] if r["group"] == group and r["category"] != "primary"]
        if other:
            body.append('<details><summary>扩张掩码工程次臂与诊断结果</summary>' + table(other) + '</details>')
        body.append('</section>')
    body.append('<section><h2>已加载模型的推理耗时与显存</h2><p>汇总已记录的 seconds / elapsed_seconds；显存统一从 bytes 或 MiB 换算为 GiB。'
                '是否包含预处理、文字条件、阶段一由各方法 stats/config 确定；不是端到端部署延迟对比。</p>'
                '<div class="scroll"><table><tr><th>组 / 方法</th><th>已计时张数</th><th>均值 / 范围（秒）</th><th>峰值 allocated / reserved（GiB）</th></tr>')
    for row in summary["summary"]:
        runtime = row["runtime"]
        if row["category"] == "diagnostic" or not runtime["n"]:
            continue
        memory = lambda key: '—' if runtime[key] is None else f'{runtime[key] / 2**30:.2f}'
        body.append(f'<tr><td>{html.escape(row["group"] + " / " + row["label"])}</td><td>{runtime["n"]}</td>'
                    f'<td>{runtime["mean_seconds"]:.2f} / {runtime["min_seconds"]:.2f}–{runtime["max_seconds"]:.2f}</td>'
                    f'<td>{memory("peak_allocated_bytes")} / {memory("peak_reserved_bytes")}</td></tr>')
    body.append('</table></div></section>')
    for sample in protocol["samples"]:
        body.append('<article><h2>' + html.escape(sample["id"]) + '</h2><div class="gallery">')
        body.append(figure(local(sample["clean_path"]), '参考源图'))
        for method in PRIMARY:
            record = lookup.get((sample["id"], method))
            if record:
                body.append(figure(local(record["image_path"]), label(method)))
        body.append('</div><p>全部已核验输出：' + ' · '.join(
            f'<a href="{href(local(r["image_path"]))}">{html.escape(label(r["method"]))}</a>'
            for r in records if r["id"] == sample["id"]) + '</p></article>')
    for sample in protocol.get("real_samples", []):
        body.append('<article><h2>真实照片：' + html.escape(sample["id"]) + '</h2>'
                    '<p>无对齐干净参考，不报 PSNR/SSIM；检查白色破损是否消除，以及建筑、文字、人物等可见细节是否改写。'
                    '若 Inpaint 使用已有人工辅助掩码，它只覆盖部分已知破损，条件不同于无掩码复原模型。</p><div class="gallery">')
        for method in (*PRIMARY, *SECONDARY):
            for r in real:
                if r["id"] == sample["id"] and r["method"] == method:
                    body.append(figure(local(r["image_path"]), label(method)))
        body.append('</div><p>真实图全部输出：' + ' · '.join(
            f'<a href="{href(local(r["image_path"]))}">{html.escape(label(r["method"]))}</a>' for r in real if r["id"] == sample["id"]) + '</p></article>')
    body.append('<p>核验范围：固定输入/参考/mask SHA256、输出 SHA256、原尺寸、记录身份、mask 像素数、MSE/PSNR 数值一致性。'
                '该汇总器不再次运行模型，也不重新计算 SSIM。旧真实图记录没有预存输出哈希，本报告记录当前文件哈希。</p>'
                f'<p><a href="{href(PROTOCOL)}">固定选样协议</a> · <a href="records.json">逐图记录</a> · '
                '<a href="summary.json">汇总及完整性</a></p>')
    style = ('body{max-width:1600px;margin:32px auto;padding:0 24px;background:#f4f5f7;color:#182c3a;'
             'font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:30px}h2{font-size:20px}'
             'p{max-width:1250px}section,article{margin:26px 0;background:white;padding:22px;border-radius:12px}'
             'table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:10px;border-bottom:1px solid #dce3e9;text-align:left;white-space:nowrap}'
             '.scroll{overflow:auto}.note,.status{background:#fff1c9;padding:14px;border-radius:8px}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}'
             'figure{margin:0}img{width:100%;height:300px;object-fit:contain;background:#e8ebee}figcaption{margin:6px 0 12px}a{color:#0865a0}details{margin:16px 0}summary{cursor:pointer;font-weight:600}')
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SD 修复起点对照</title><style>' + style + '</style>' + ''.join(body) + '</html>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    protocol, records, lookup = collect()
    real = collect_real(protocol)
    missing = [f'{s["id"]} / {method}' for s in protocol["samples"] for method in REQUIRED_NEW if (s["id"], method) not in lookup]
    real_keys = {(r["id"], r["method"]) for r in real}
    missing += [f'real {s["id"]} / {method}' for s in protocol.get("real_samples", [])
                for method in REQUIRED_NEW if (s["id"], method) not in real_keys]
    summary = dict(at=datetime.now().astimezone().isoformat(timespec="seconds"), complete=not missing,
                   status="incomplete" if missing else "complete", missing=missing,
                   protocol_path=PROTOCOL.relative_to(ROOT).as_posix(), protocol_sha256=PROTOCOL_SHA,
                   report_script_sha256=sha(Path(__file__)), expected_paired_samples=10, expected_groups={"thin": 5, "aging": 5},
                   expected_required_new_paired_records=40, expected_required_new_real_records=4,
                   required_new_methods=list(REQUIRED_NEW), required_real_methods=list(REQUIRED_NEW),
                   summary=means(records, lookup), real_samples=real,
                   caveats=["Previously observed development photos; not a fresh independent test.",
                            "Known-mask inpainting versus blind restoration; different working sizes and compute.",
                            "Writeback is explicit image composition, not learned normal-region preservation.",
                            "Raw and oracle variants are diagnostics; no per-image best-setting selection.",
                            "Standard-mask SD1.5 primary arm was added after geometry review and before any candidate output; both expanded-mask arms remain complete secondary arms.",
                            "8x8 mask expansion at SDXL work size 1024 and SD1.5 work size 512 covers different native-image regions.",
                            "SD1.5 denoising strength is not DiffBIR ControlNet conditioning strength.",
                            "SD1.5 and DiffBIR use released pretrained weights with no project LoRA training; existing SDXL uses its earlier LoRA.",
                            "Reference sources can retain native grain, blur and small old defects.",
                            "Partial rows describe only available images; do not compare incomplete means as full results."])
    put(OUT / "records.json", records)
    put(OUT / "summary.json", summary)
    (OUT / "index.html").write_text(render(protocol, records, lookup, summary, real), encoding="utf-8")
    print(json.dumps(dict(status=summary["status"], verified_paired_records=len(records), missing=len(missing),
                          report=str(OUT / "index.html")), ensure_ascii=False))
    if args.require_complete and missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
