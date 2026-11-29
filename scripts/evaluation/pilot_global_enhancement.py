"""Fixed-parameter, no-training global enhancement after existing own-A repair."""
from pathlib import Path
import hashlib
import json
import html
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'artifacts/evaluations'
OUT = BASE/'global_enhancement24_20261102'
CASES = [
('P027','褪色坐姿人物'),('P033','褪色女孩'),('P015','暗淡框装肖像'),
('N063','坐姿女性'),('N089','双人旧照与大片缺损'),('P154','密集磨损肖像'),
('E034','磨损与白斑'),('P048','厚白斑'),('P235','褐色裂痕肖像'),
('E047','多人合照'),('N052','坐姿男性'),('N025','黑衣男性'),
('E060','山地与天空'),('E063','瀑布'),('N009','林间鹿群'),
('N073','果园采摘'),('P028','海岸动物'),('E135','路边树木'),
('E108','雪地建筑'),('E109','廊柱建筑'),('E003','建筑工地'),
('E094','工业设备'),('N084','城市街景'),('E009','室内家庭聚会')]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def mild(a):
    # Luminance only; no sharpening, face reconstruction or color replacement.
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    l = lab[:,:,0].astype(np.float32)
    h,w = l.shape
    interior = l[h//20:h-h//20,w//20:w-w//20]
    lo,hi = np.percentile(interior,[1,99])
    gain = min(1.4, 245/max(float(hi-lo),1))
    target = np.clip((l-lo)*gain+5,0,255)
    toned = np.clip(.5*l+.5*target,0,255).astype(np.uint8)
    local = cv2.createCLAHE(clipLimit=1.4,tileGridSize=(8,8)).apply(toned)
    lab[:,:,0] = np.rint(.85*toned+.15*local).astype(np.uint8)
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB),dict(p01=float(lo),p99=float(hi),gain=float(gain))

def dehaze(a):
    x = a.astype(np.float32)/255
    dark = cv2.erode(x.min(2),np.ones((15,15),np.uint8))
    h,w = dark.shape
    valid = np.zeros((h,w),bool)
    valid[h//20:h-h//20,w//20:w-w//20] = True
    indices = np.flatnonzero(valid)
    n = max(1,len(indices)//1000)
    top = indices[np.argpartition(dark.ravel()[indices],-n)[-n:]]
    atmosphere = np.clip(x.reshape(-1,3)[top].mean(0),.6,1.)
    t = 1-.75*cv2.erode((x/atmosphere).min(2),np.ones((15,15),np.uint8))
    # Guided filtering, implemented explicitly for a grayscale guide.
    guide = cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    mean = lambda z: cv2.boxFilter(z,-1,(41,41),borderType=cv2.BORDER_REFLECT)
    mu,mt = mean(guide),mean(t)
    aa = (mean(guide*t)-mu*mt)/(mean(guide*guide)-mu*mu+.001)
    bb = mt-aa*mu
    t = np.clip(mean(aa)*guide+mean(bb),.3,1.)
    raw = (x-atmosphere)/t[:,:,None]+atmosphere
    clipped = float(np.mean((raw<0)|(raw>1)))
    restored = np.clip(raw,0,1)
    return np.rint(255*(.55*x+.45*restored)).astype(np.uint8),dict(atmosphere=atmosphere.tolist(),raw_out_of_range_channel_fraction=clipped)

def main():
    OUT.mkdir(exist_ok=True)
    rows = {}
    for src,dst in [('expanded_real150_20261102','expanded_real150_own_A_20261102'),('more150_own_A_20261102','more150_own_A_20261102'),('more200_own_A_20261102','more200_own_A_20261102')]:
        for r in json.loads((BASE/src/'protocol.json').read_text(encoding='utf-8-sig'))['items']:
            rows[r['review_id']] = (r,dst)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    protocol = dict(training=False,manual_masks=False,default_changed=False,stage='After cached Telea + trained A; detector not rerun',max_edge=1024,selection='24 illustrative existing cases; not blind test, not all confirmed fading',mild='Lab L: interior p1/p99 gain capped1.4, 50% tone blend; CLAHE1.4 grid8 blended15%',dehaze='DCP patch15 omega.75, RGB atmosphere clipped.6..1, guided radius20 eps.001, t floor.3, blend45%',reference='https://people.csail.mit.edu/kaiming/cvpr09/index.html',notes='Fixed parameters across cases; no manual regions; neither algorithm is a trained dehazing model. Contrast is not quality.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    records = []
    cards = []
    for rid,title in CASES:
        row,directory = rows[rid]
        source,result = ROOT/'MarkedImages'/row['export_path'],BASE/directory/rid/'own_A.png'
        source_hash,result_hash = digest(source),digest(result)
        original = Image.open(source).convert('RGB')
        repaired = Image.open(result).convert('RGB')
        assert original.size == repaired.size
        original.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        repaired = repaired.resize(original.size,Image.Resampling.LANCZOS)
        a = np.array(repaired)
        enhanced,params1 = mild(a)
        dehazed,params2 = dehaze(a)
        folder = OUT/rid
        folder.mkdir(exist_ok=True)
        arrays = [np.array(original),a,enhanced,dehazed]
        names = ['original','repair','mild','dehaze']
        labels = ['原图','现有修复 A','A + 温和增强','A + 保守去雾']
        stats = {}
        for name,im in zip(names,arrays):
            assert im.shape == a.shape and im.dtype == np.uint8
            Image.fromarray(im).save(folder/f'{name}.png')
            lum = cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
            stats[name] = dict(near_black_fraction=float(np.mean(lum<=3)),near_white_fraction=float(np.mean(lum>=252)),mean_absolute_change_from_repair=float(np.abs(im.astype(float)-a).mean()))
        # Two by two, full frame, same display size in every cell.
        cw,ch = 660, min(850,round(original.height*660/original.width))
        canvas = Image.new('RGB',(2*cw+30,2*(ch+48)+20),'#f6f4ef')
        draw = ImageDraw.Draw(canvas)
        for k,(im,label) in enumerate(zip(arrays,labels)):
            xx,yy = 10+(k%2)*(cw+10),10+(k//2)*(ch+48)
            draw.text((xx,yy),label,font=font,fill='#23362c')
            thumb = ImageOps.contain(Image.fromarray(im),(cw,ch),Image.Resampling.LANCZOS)
            canvas.paste(thumb,(xx+(cw-thumb.width)//2,yy+38+(ch-thumb.height)//2))
        canvas.save(folder/'comparison.jpg',quality=94)
        assert digest(source)==source_hash and digest(result)==result_hash
        records.append(dict(id=rid,title=title,source=str(source),source_sha256=source_hash,repair=str(result),repair_sha256=result_hash,working_size=original.size,mild=params1,dehaze=params2,statistics_not_quality=stats))
        links = ' · '.join(f'<a href="{rid}/{n}.png">{l}</a>' for n,l in zip(names,labels))
        cards.append(f'<article id="{rid}"><h2>{rid} · {title}</h2><p>{links}</p><a href="{rid}/comparison.jpg"><img loading="lazy" src="{rid}/comparison.jpg" alt="四种完整照片对比"></a></article>')
        print(rid,flush=True)
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>24张全图增强与去雾对照</title><style>body{max-width:1400px;margin:20px auto;padding:18px;background:#f6f4ef;font:18px/1.7 sans-serif;color:#23362c}img{width:100%;height:auto}article{background:white;margin:28px 0;padding:18px}a{color:#18654d}nav{display:flex;gap:12px;flex-wrap:wrap}</style><h1>24张全图增强与去雾对照</h1><p>每张上排：原图 / 现有修复；下排：修复后温和增强 / 修复后保守去雾。完整画面，统一缩放到最长边1024进行试验。没有新增训练、人工补标或更改默认模型。这是固定参数的算法基线，不代表模型已学会去雾。</p><p>检查重点：泛灰是否减轻；脸、手、白衣和天空层次是否保留；划痕与噪点是否放大。更黑、更鲜艳不等于恢复更准确。厚白斑、缺损无法靠去雾补回；真实照片缺少干净参考，不能计算真实修复准确率。</p><nav>'''
    page += ''.join(f'<a href="#{rid}">{rid}</a>' for rid,_ in CASES)+'</nav>'+''.join(cards)+'</html>'
    (OUT/'index.html').write_text(page,encoding='utf-8')
    (OUT/'records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    assert len(records)==24
    assert all((OUT/rid/'comparison.jpg').is_file() for rid,_ in CASES)
    (OUT/'verification.json').write_text(json.dumps(dict(cases=24,output_images=120,full_frame=True,inputs_unchanged=True,consistent_dimensions=True,browser_tested=False,visual_review='pending'),indent=2),encoding='utf-8')
    print(OUT)

if __name__ == '__main__':
    main()
