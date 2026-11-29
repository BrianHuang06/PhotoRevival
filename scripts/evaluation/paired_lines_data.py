"""Native, train-only scratch/structure annotation crops. Coordinates refer to the displayed originals."""
import json
from pathlib import Path
import hashlib

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/paired_lines_20261125'
DATA = ROOT / 'data/work/paired_lines_20261125'
RED = ROOT / 'data/work/real_whole_red_20261118/v2/dataset.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def crops():
    rows = []
    panels = []
    for r in read(RED)['items']:
        if r['role'] != 'train' or not r['positive_pixels']:
            continue
        src = Image.open(r['source_path']).convert('RGB')
        m = np.asarray(Image.open(r['paths']['positive_mask'])) > 0
        gray = np.asarray(src.convert('L'))
        edges = cv2.Canny(gray, 55, 130) > 0
        choices = []
        for y in range(0, m.shape[0]-223, 80):
            for x in range(0, m.shape[1]-223, 80):
                sl = np.s_[y:y+224, x:x+224]
                p = m[sl].mean()
                if .001 < p < .12:
                    score = min(p,.025)*min(edges[sl].mean(),.22)
                    choices.append((score,x,y))
        if not choices:
            continue
        selected = []
        for _,x,y in sorted(choices,reverse=True):
            if any(abs(x-a)<224 and abs(y-b)<224 for a,b in selected):
                continue
            selected.append((x,y))
            key = r['id']+'_'+str(len(selected))
            rows.append(dict(key=key, id=r['id'], role='train', source=r['source_id'], input=r['source_path'], sha256=r['source_sha256'], origin=[x,y]))
            panel=Image.new('RGB',(224,243),'white')
            panel.paste(src.crop((x,y,x+224,y+224)),(0,19))
            ImageDraw.Draw(panel).text((2,2),key,fill='black')
            panels.append(panel)
            if len(selected)==2:
                break
    write(DATA/'crops.json',rows)
    OUT.mkdir(parents=True,exist_ok=True)
    for k in range(0,len(panels),8):
        board=Image.new('RGB',(896,486),'white')
        for i,p in enumerate(panels[k:k+8]):
            board.paste(p,((i%4)*224,i//4*243))
        board.save(OUT/f'train_original_{k}.png')


# Native-pixel points picked on the numbered, original-only contact sheets.
# First path is damage, second is a distinct photographed structure.
TRACES = {
    'R01_1': ('bright', [(12,239),(27,227),(46,211)], [(8,153),(24,138),(39,129),(51,122)], 'diagonal coat mark / shoulder silhouette'),
    'R02_1': ('bright', [(568,189),(591,168),(616,147),(642,125),(659,111)], [(467,192),(508,192),(546,191)], 'diagonal glass damage / horizontal plate edge'),
    'R02_2': ('bright', [(828,23),(847,40),(865,55),(876,67)], [(878,86),(879,116),(879,152),(880,179)], 'diagonal crack / vertical plate margin'),
    'R03_1': ('bright', [(79,339),(111,317),(142,296),(168,280)], [(12,478),(46,480),(82,481),(122,480)], 'raking mark / mount edge'),
    'R04_2': ('dark', [(706,317),(728,324),(749,326),(775,323),(791,320)], [(755,390),(777,375),(801,359),(825,344)], 'background scored line / jacket shoulder'),
    'R08_1': ('bright', [(567,194),(593,168),(620,141),(645,115),(668,90)], [(467,216),(497,216),(531,216)], 'diagonal crack / plate rim'),
    'R09_1': ('bright', [(136,461),(159,442),(184,421),(203,405),(219,392)], [(13,465),(50,465),(85,465),(113,465)], 'diagonal glass line / mount margin'),
    'R11_2': ('bright', [(835,405),(850,415),(866,427),(881,438)], [(782,301),(788,315),(795,335),(801,353),(807,375)], 'parallel abrasion / coat outline'),
    'R13_1': ('bright', [(55,78),(63,61),(73,44),(82,31)], [(21,147),(28,134),(34,122),(36,110)], 'curved abrasion / sleeve silhouette'),
    'R15_1': ('bright', [(597,89),(605,83),(615,77),(627,68)], [(517,135),(532,128),(550,119),(564,113)], 'oblique scuff / waistband'),
    'R16_1': ('bright', [(17,366),(47,369),(77,373),(103,378),(131,385),(154,392),(174,399)], [(93,389),(93,400),(93,414)], 'long horizontal scratch / chair post'),
    'R16_2': ('bright', [(228,440),(234,448),(245,450),(255,448),(266,442),(276,440),(291,442),(310,445),(330,445)], [(252,393),(253,376),(255,355),(257,334)], 'white scratch / curtain fold'),
    'R20_2': ('bright', [(802,287),(816,296),(830,307),(848,321),(863,335)], [(778,285),(780,312),(782,343),(784,370)], 'oblique hairline / window upright'),
    'R21_1': ('bright', [(51,60),(53,49),(55,37),(61,31)], [(94,139),(107,132),(126,125),(149,118),(168,111)], 'kinked background scratch / epaulette'),
    'R21_2': ('bright', [(347,185),(360,184),(376,182),(393,181),(406,182),(420,179),(432,175)], [(341,132),(344,145),(345,162),(343,180)], 'fine horizontal scratch / head outline'),
    'R28_1': ('bright', [(589,200),(601,198),(614,199),(628,200),(641,201),(652,201)], [(591,128),(590,147),(590,163),(589,178)], 'short horizontal scratch / timber edge')
}


def align(gray, pts, kind):
    out=np.zeros(gray.shape,np.uint8)
    for a,b in zip(pts,pts[1:]):
        v=np.asarray(b)-a
        n=np.array([-v[1],v[0]])/np.linalg.norm(v)
        for center in np.linspace(a,b,int(np.linalg.norm(v)*1.5)+1):
            def value(t):
                x,y=np.rint(center+n*t).astype(int)
                return float(gray[np.clip(y,0,223),np.clip(x,0,223)])
            def score(t):
                if kind=='edge':
                    return abs(value(t+1)-value(t-1))
                delta=value(t)-(value(t-3)+value(t+3))/2
                return delta if kind=='bright' else -delta
            offsets=range(-2,3)
            t=max(offsets,key=lambda k:score(k)-abs(k)*.6)
            if score(t)<(4 if kind=='edge' else 2.5):
                continue
            x,y=np.rint(center+n*t).astype(int)
            out[y,x]=1
    return out.astype(bool)


def annotate():
    manifests=[];panels=[]
    for j,r in enumerate(read(DATA/'crops.json')):
        if r['key'] not in TRACES:continue
        mode,damage,structure,note=TRACES[r['key']]
        offset=np.array([j%4*224,(j%8)//4*243+19])
        a=np.asarray(Image.open(r['input']).convert('RGB'))
        assert sha(r['input'])==r['sha256']
        x,y=r['origin'];sl=np.s_[y:y+224,x:x+224];part=a[sl]
        gray=cv2.cvtColor(part,cv2.COLOR_RGB2GRAY)
        p=align(gray,np.asarray(damage)-offset,mode)
        n=align(gray,np.asarray(structure)-offset,'edge')
        assert p.sum()>8 and n.sum()>8 and not (p&n).any(),r['key']
        xx=int(np.clip(x-144,0,a.shape[1]-512));yy=int(np.clip(y-144,0,a.shape[0]-512))
        tile=a[yy:yy+512,xx:xx+512]
        labels=np.full(tile.shape[:2],255,np.uint8)
        local=labels[y-yy:y-yy+224,x-xx:x-xx+224];local[p]=1;local[n]=0
        d=DATA/r['key'];d.mkdir(exist_ok=True)
        Image.fromarray(tile).save(d/'input.png');Image.fromarray(labels).save(d/'labels.png')
        overlay=part.copy()
        overlay[p]=[255,24,24];overlay[n]=[0,230,255]
        panel=Image.new('RGB',(448,243),'white');panel.paste(Image.fromarray(part),(0,19));panel.paste(Image.fromarray(overlay),(224,19));ImageDraw.Draw(panel).text((2,2),r['key']+' '+note,fill='black');panels.append(panel)
        manifests.append(dict(r,window=[xx,yy],positive=int(p.sum()),normal=int(n.sum()),note=note,polarity=mode,hashes={k:sha(d/(k+'.png')) for k in ('input','labels')}))
    write(DATA/'annotations.json',manifests)
    for k in range(0,len(panels),4):
        b=Image.new('RGB',(896,486),'white')
        for j,p in enumerate(panels[k:k+4]):b.paste(p,(j%2*448,j//2*243))
        b.save(OUT/f'labels_{k}.png')


if __name__=='__main__':
    import sys
    (annotate if 'annotate' in sys.argv else crops)()
