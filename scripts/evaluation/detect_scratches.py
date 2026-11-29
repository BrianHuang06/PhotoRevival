"""Batch automatic scratch detection, original-size masks and a local viewer."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.scratch_detection import ScratchDetector
import photo_revival.scratch_detection as implementation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_viewer(output, records):
    cards = []
    for r in records:
        prefix = r["output_prefix"]
        cards.append(f'''<article><h2>{html.escape(r['source_name'])}</h2>
        <p>自动候选覆盖 {r['coverage']*100:.2f}% · {r['seconds']:.2f} 秒 · {r['components']} 段
        · 原图 {r['original_size'][0]} × {r['original_size'][1]}</p>
        <div class="pair"><figure><figcaption>原图</figcaption><img src="{prefix}_original.jpg"></figure>
        <figure><figcaption>自动检测叠加（红色）</figcaption><div class="stack">
        <img src="{prefix}_original.jpg"><img class="overlay" src="{prefix}_overlay.png"></div></figure>
        <figure><figcaption>程序输出掩码（白色为候选）</figcaption><img src="{prefix}_mask.png"></figure></div>
        <p><a href="{prefix}_mask.png" download>下载原尺寸掩码</a> ·
        <a href="{prefix}_score.png">查看响应强度（不是概率）</a></p></article>''')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>自动划痕检测</title>
    <style>body{font:16px/1.65 system-ui;background:#11151a;color:#e7edf2;margin:0;padding:24px}
    main{max-width:1800px;margin:auto}header{position:sticky;top:0;background:#11151af2;padding:10px;z-index:2}
    h1{font-size:26px;margin:0}h2{font-size:19px}.note,p{color:#bdc8d0}a{color:#81caff}
    article{border-top:1px solid #39414b;padding:18px 0}.pair{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
    figure{margin:0;min-width:0}figcaption{padding:6px 0}img{width:100%;display:block}
    .stack{position:relative}.stack .overlay{position:absolute;top:0;left:0;opacity:.6}
    @media(max-width:780px){.pair{grid-template-columns:1fr}}</style><main><header>
    <h1>自动划痕检测 · 算法输出</h1><label>红色叠加透明度 <input id="opacity" type="range" min="0" max="100" value="60"></label>
    </header><p class="note">全部掩码由同一套固定参数的程序生成，未使用助手标注、人工框选或逐图修正。
    检测细长亮／暗划痕；头发、文字、衣缝和建筑线条仍可能误检，大片磨损可能漏检。
    覆盖率是候选面积，不能当作准确率。点击下载可以查看原尺寸掩码。</p>''' + "".join(cards) + '''
    <script>document.querySelector('#opacity').oninput=e=>document.querySelectorAll('.overlay').forEach(x=>x.style.opacity=e.target.value/100)</script></main></html>'''
    (output / "index.html").write_text(page, encoding="utf-8")


def render_comparisons(output, records):
    for r in records:
        prefix = r["output_prefix"]
        with Image.open(r["source"]) as image:
            original = ImageOps.exif_transpose(image).convert("RGB")
        mask_path = output / f"{prefix}_mask.png"
        assert sha(mask_path) == r["mask_sha256"]
        mask = np.asarray(Image.open(mask_path))
        assert mask.shape == (original.height, original.width)
        assert set(np.unique(mask)).issubset({0, 255})
        rgb = np.asarray(original).copy()
        rgb[mask > 0] = (rgb[mask > 0]*.45 + np.array([255, 0, 0])*.55).astype(np.uint8)
        panels = [original, Image.fromarray(rgb), Image.fromarray(mask).convert("RGB")]
        size = ImageOps.contain(original, (600, 720)).size
        board = Image.new("RGB", (size[0]*3, size[1]+28), "#22272e")
        draw = ImageDraw.Draw(board)
        for i, (panel, label) in enumerate(zip(panels, ["Source", "Automatic candidates", "Binary mask"])):
            board.paste(panel.resize(size), (i*size[0], 28))
            draw.text((i*size[0]+6, 6), label, fill="white")
        board.save(output / f"{prefix}_comparison.jpg", quality=94)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", help="Images or directories (non-recursive)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sensitivity", type=float, default=0.5)
    p.add_argument("--max-side", type=int, default=1600)
    p.add_argument("--backend", choices=["ridge", "learned"], default="learned")
    p.add_argument("--render-only", action="store_true", help="Render existing masks without rerunning detection")
    args = p.parse_args()
    if args.render_only:
        records = json.loads((args.output / "records.json").read_text(encoding="utf-8"))
        render_comparisons(args.output, records)
        build_viewer(args.output, records)
        return
    if not args.input:
        p.error("--input is required for detection")
    detector_class, module = ScratchDetector, implementation
    if args.backend == "learned":
        import torch
        torch.set_num_threads(4)
        from photo_revival.learned_scratch_detection import LearnedScratchDetector
        import photo_revival.learned_scratch_detection as learned_implementation
        detector_class, module = LearnedScratchDetector, learned_implementation
    detector = detector_class(args.sensitivity, args.max_side)
    files = []
    for path in args.input:
        if path.is_dir():
            files.extend(sorted(f for f in path.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}))
        else:
            if not path.is_file():
                p.error(f"Image does not exist: {path}")
            files.append(path)
    files = list(dict.fromkeys(f.resolve() for f in files))
    if not files:
        p.error("No input images found")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "records.json").exists():
        p.error("Output already has results. Choose a new directory to preserve provenance.")
    module_hash = sha(module.__file__)
    (output / "detector_source.py.txt").write_bytes(Path(module.__file__).read_bytes())
    records = []
    for source in files:
        with Image.open(source) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        result = detector.detect_with_details(np.asarray(rgb))
        prefix = source.stem + "_" + sha(source)[:8]
        Image.fromarray(result.mask).save(output / f"{prefix}_mask.png")
        Image.fromarray(np.rint(result.score * 255).astype(np.uint8)).save(output / f"{prefix}_score.png")
        # Display source independently of the transparent overlay; no editing.
        rgb.save(output / f"{prefix}_original.jpg", quality=95)
        overlay = np.zeros((*result.mask.shape, 4), np.uint8)
        overlay[..., 0] = 255
        overlay[..., 3] = result.mask
        Image.fromarray(overlay).save(output / f"{prefix}_overlay.png")
        row = dict(result.metadata, source=str(source), source_name=source.name,
                   source_sha256=sha(source), detector_sha256=module_hash, output_prefix=prefix,
                   mask_sha256=sha(output / f"{prefix}_mask.png"))
        records.append(row)
        print(f"{source.name}: {row['coverage']:.2%}, {row['components']} components, {row['seconds']:.2f}s", flush=True)
        (output / "records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    build_viewer(output, records)
    print(f"Viewer: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
