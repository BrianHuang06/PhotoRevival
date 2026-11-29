"""Extract original encoded photo bytes and author label PNGs, without relabeling."""
from pathlib import Path
import collections, hashlib, io, json, time, argparse
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'data/datasets/artefact'
Image.MAX_IMAGE_PIXELS = 250_000_000
CLASSES = ['Clean', 'Material loss', 'Peel', 'Dust', 'Scratch', 'Hair', 'Dirt', 'Fold', 'Writing', 'Cracks', 'Staining', 'Stamp', 'Sticker', 'Puncture', 'Burn marks', 'Lightleak']
META = ['id', 'material', 'content', 'type', 'damage_description', 'llava_description', 'verified_description']

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def extract(shard):
    dest = BASE/'photo_inventory_parts'/f'{shard.stem}.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists(): return
    parquet = pq.ParquetFile(shard)
    metadata = parquet.read(columns=META).to_pylist()
    selected = {i for i, row in enumerate(metadata) if row['type'].strip().lower() == 'photo'}
    photos = []
    if selected:
        for index, batch in enumerate(parquet.iter_batches(batch_size=1, columns=['image','annotation'])):
            if index not in selected: continue
            row = metadata[index].copy()
            encoded = batch.to_pylist()[0]
            photo_bytes = encoded['image']['bytes']
            label_bytes = encoded['annotation']['bytes']
            image = Image.open(io.BytesIO(photo_bytes))
            annotation = Image.open(io.BytesIO(label_bytes))
            assert image.size == annotation.size, (row['id'], image.size, annotation.size)
            labels = np.asarray(annotation)
            assert labels.ndim == 2, (row['id'], labels.shape)
            counts = np.bincount(labels.ravel(), minlength=256)
            assert set(np.flatnonzero(counts)).issubset(set(range(16))|{255})
            folder = BASE/'photos'/row['id']; folder.mkdir(parents=True, exist_ok=True)
            extension = {'JPEG':'.jpg', 'PNG':'.png', 'TIFF':'.tif', 'WEBP':'.webp'}.get(image.format)
            assert extension, image.format
            photo = folder/('original'+extension)
            label_extension = {'PNG':'.png', 'TIFF':'.tif'}.get(annotation.format)
            assert label_extension, annotation.format
            label = folder/('annotation'+label_extension)
            photo.write_bytes(photo_bytes); label.write_bytes(label_bytes)
            row.update(image=str(photo.relative_to(ROOT)), annotation=str(label.relative_to(ROOT)), width=image.width, height=image.height,
                image_sha256=hashlib.sha256(photo_bytes).hexdigest(), annotation_sha256=hashlib.sha256(label_bytes).hexdigest(),
                counts={str(i):int(c) for i,c in enumerate(counts) if c}, shard=shard.name, row_in_shard=index,
                annotation_format=annotation.format, annotation_mode=annotation.mode,
                exif_orientation=image.getexif().get(274), damage_fraction=float(counts[1:16].sum()/max(1,counts[:16].sum())))
            photos.append(row)
    write(dest, dict(shard=shard.name, metadata=metadata, photos=photos))
    print(f'Extracted {shard.name}: {len(metadata)} records / {len(photos)} photos', flush=True)

def consolidate():
    parts=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((BASE/'photo_inventory_parts').glob('*.json'))]
    all_rows=[r for part in parts for r in part['metadata']]
    photos=[r for part in parts for r in part['photos']]
    assert len({r['id'] for r in all_rows}) == len(all_rows)
    photos.sort(key=lambda r:r['id'])
    for i,row in enumerate(photos,1):row['review_id']=f'AF{i:03d}'
    write(BASE/'photo_inventory.json',dict(class_ids=dict(enumerate(CLASSES))|{255:'Background (ignore)'}, shard_count=len(parts),
        total_records=len(all_rows), type_counts=dict(collections.Counter(r['type'] for r in all_rows)),
        photo_count=len(photos), photo_material_counts=dict(collections.Counter(r['material'] for r in photos)),photos=photos))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    for start in range(0,len(photos),24):
        canvas=Image.new('RGB',(1440,1440),'#f7f5f0');draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(photos[start:start+24]):
            x,y=j%6*240,j//6*360
            with Image.open(ROOT/row['image']) as im:
                preview=ImageOps.contain(im.convert('RGB'),(230,300));canvas.paste(preview,(x+(240-preview.width)//2,y+40))
            draw.text((x+5,y+3),row['review_id']+' '+row['material'],font=font,fill='#1e302d')
            draw.text((x+5,y+24),f'{row["width"]}x{row["height"]}  {row["damage_fraction"]:.1%}',font=font,fill='#1e302d')
        canvas.save(BASE/f'photos_overview_{start//24+1:02d}.jpg',quality=90)
    print(json.dumps(dict(total=len(all_rows),photos=len(photos),materials=collections.Counter(r['material'] for r in photos)),ensure_ascii=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    while True:
        for shard in sorted((BASE/'data').glob('*.parquet')):extract(shard)
        if not args.watch or (BASE/'download_complete.json').exists():break
        time.sleep(10)
    consolidate()

if __name__=='__main__':main()
