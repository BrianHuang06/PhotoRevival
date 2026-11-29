"""Build contact sheets for assistant review of the unchanged 250 texture assets."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/textures/Resource-Boy-Grunge-Textures/Resource Boy - Grunge Textures"
OUT = ROOT / "data/work/texture_damage_labels_assistant_v1/review_sheets"

files = sorted(SOURCE.glob("*.jpg"))
if len(files) != 250:
    raise RuntimeError(f"expected 250 textures, found {len(files)}")
OUT.mkdir(parents=True, exist_ok=False)
font = ImageFont.load_default(size=18)
for page in range(10):
    canvas = Image.new("RGB", (1500, 1100), "#eeeeea")
    draw = ImageDraw.Draw(canvas)
    for offset, path in enumerate(files[page * 25:(page + 1) * 25]):
        row, col = divmod(offset, 5); x, y = col * 300, row * 220
        with Image.open(path) as source:
            tile = ImageOps.contain(source.convert("RGB"), (286, 184))
        canvas.paste(tile, (x + 7 + (286 - tile.width) // 2, y + 28 + (184 - tile.height) // 2))
        draw.rectangle((x + 4, y + 4, x + 296, y + 216), outline="#333333", width=2)
        draw.text((x + 10, y + 7), path.stem, fill="black", font=font)
    canvas.save(OUT / f"textures_{page * 25 + 1:03d}_{(page + 1) * 25:03d}.jpg", quality=92)
print(OUT)
