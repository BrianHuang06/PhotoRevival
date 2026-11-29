"""Full training-source review sheets; no model training or data relabeling."""
from pathlib import Path
from PIL import Image,ImageDraw
from scripts.data.prepare_sdxl_supervision_20261110 import ROOT,OUT as OLD,read,write,sha

OUT=ROOT/'artifacts/data/sdxl_supervision_v2_20261110'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    previous={r['id']:r for r in read(OLD/'review_decisions.json')}
    sources=sorted(read(OLD/'training_sources.json'),key=lambda r:r['id'])
    # Preserve every previous decision, including quarantine; finish all 535 remaining.
    todo=[r for r in sources if r['id'] not in previous]
    assert len(sources)==571 and len(todo)==535
    write(OUT/'review_queue.json',todo)
    write(OUT/'sources.json',sources)
    pages=[]
    for start in range(0,len(todo),12):
        batch=todo[start:start+12];canvas=Image.new('RGB',(1536,1248),'white');draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(batch):
            x,y=(i%4)*384,(i//4)*416
            with Image.open(r['target']) as im: canvas.paste(im.convert('RGB').resize((384,384),Image.Resampling.LANCZOS),(x,y))
            draw.text((x+5,y+386),r['id']+' | '+str(start+i+1),fill='black')
        dest=OUT/f'review_{start//12+1:02d}.jpg';canvas.save(dest,quality=96)
        pages.append(dict(page=start//12+1,ids=[r['id'] for r in batch],image=str(dest),sha256=sha(dest)))
    write(OUT/'review_pages.json',pages)
    print('Prepared',len(pages),'pages for',len(todo),'remaining sources')


if __name__=='__main__':main()
