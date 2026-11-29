"""Read-only early real-photo boards while the full material batch runs."""
from pathlib import Path
import json
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/eomt_full_repair_cfg1_20261115'
p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
for r in p['cases']:
    if r['group']!='real':continue
    d=OUT/r['id'];assert (d/'new.json').exists()
    canvas=Image.new('RGB',(1536,556),'white');draw=ImageDraw.Draw(canvas)
    for j,(label,path) in enumerate([('Input',r['input']),('Current detector',d/'old.png'),('EoMT full calibrated',d/'new.png')]):
        im=ImageOps.contain(Image.open(path).convert('RGB'),(504,512));canvas.paste(im,(j*512+(512-im.width)//2,0));draw.text((j*512+6,526),label,fill='black')
    canvas.save(d/'early_real_preview.png')
print('8 real previews ready; full-batch metrics pending')
