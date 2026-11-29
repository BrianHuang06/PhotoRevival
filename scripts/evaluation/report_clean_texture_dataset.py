"""Build the local viewer for the cleaned, texture-only scratch dataset."""
import json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/work/clean_texture_scratch_v1'
def read(f):return json.loads((OUT/f).read_text(encoding='utf-8-sig'))

def main():
    audit=read('audit.json');assert audit['status']=='passed' and read('status.json')['status']=='complete'
    rows=read('records.json');sources=[r for r in read('cleaning_records.json') if r['accepted']]
    view=[]
    for s in sources:
        sid=Path(s['name']).stem
        view.append(dict(id=sid,split=s['split'],source_path=s['path'],original_path='clean_originals/'+s['name'],
                         clean_path='target/'+sid+'.png',levels={r['level']:r for r in rows if r['source_id']==sid}))
    (OUT/'viewer.json').write_text(json.dumps(view,ensure_ascii=False,indent=2),encoding='utf-8')
    overview=OUT/'review'/'overview';overview.mkdir(exist_ok=True)
    for start in range(0,len(view),8):
        group=view[start:start+8];canvas=Image.new('RGB',(1500,8*255),'#f4f3ec');d=ImageDraw.Draw(canvas)
        for row,s in enumerate(group):
            r=s['levels']['heavy'];paths=[s['clean_path'],r['degraded_path'],r['mask_path']]
            for col,path in enumerate(paths):
                with Image.open(OUT/path) as original:im=ImageOps.contain(original.convert('RGB'),(490,222))
                canvas.paste(im,(col*500+(500-im.width)//2,row*255+25))
                d.text((col*500+5,row*255+5),s['id']+' / '+['clean','heavy texture '+r['texture_name'],'new support mask'][col],fill='black')
        canvas.save(overview/f'{start//8+1:02d}.jpg',quality=94)
    data=json.dumps(dict(sources=view,audit=audit),ensure_ascii=False).replace('</','<\\/')
    (OUT/'index.html').write_text(HTML.replace('__DATA__',data),encoding='utf-8')
    print(json.dumps(dict(status='ready',sources=len(view),pairs=len(rows),overview_sheets=8)),flush=True)

HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>清洗后的照片与纹理划痕</title>
<style>body{margin:0;background:#f3f2eb;color:#233833;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1450px;margin:auto;padding:28px}h1{font-size:29px;margin:0}h2{font-size:18px}.stats{display:flex;gap:15px;flex-wrap:wrap;margin:20px 0}.stat{background:#fff;border-radius:12px;padding:15px 25px}.stat b{display:block;font-size:27px;color:#23634f}.controls,.note{background:#fff;padding:16px 20px;border-radius:12px;margin:15px 0}select,button{font:inherit;background:white;border:1px solid #bccdc5;border-radius:6px;padding:7px;margin:4px}button{cursor:pointer}.grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}.card{background:white;border-radius:12px;padding:12px}.card h2{margin:0 0 8px}.card img{width:100%;height:550px;object-fit:contain;background:#e6e7e0;display:block}.meta{font-size:13px;overflow-wrap:anywhere;color:#52675e}a{color:#18674d}.notice{border-left:4px solid #4e836f;padding-left:13px}table{border-collapse:collapse;background:white;width:100%;margin:15px 0}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}.small{font-size:14px}@media(max-width:900px){.grid{grid-template-columns:1fr 1fr}.card img{height:420px}}@media(max-width:600px){main{padding:14px}.grid{grid-template-columns:1fr}.card img{height:auto}}</style>
<main><h1>清洗照片，再用你的纹理加划痕</h1><p>来源：你指定的 <b>03_Synthetic_Dataset / Train_GT_Clean</b>。只叠加本地 textures 中筛选出的划痕，不额外加入随机噪声、模糊、褪色、暗角或调色。</p>
<div class="stats"><div class="stat"><b>146 → 64</b>原图筛选</div><div class="stat"><b>192 对</b>每张 3 种划痕深浅</div><div class="stat"><b>0 像素</b>划痕区域外变化</div><div class="stat"><b>原文件保留</b>新数据单独存放</div></div>
<div class="controls"><button id="prev">上一张</button><select id="source" aria-label="照片"></select><button id="next">下一张</button><select id="level" aria-label="划痕深浅"><option value="light">轻划痕</option><option value="medium" selected>中等划痕</option><option value="heavy">重划痕</option></select><p id="meta" class="meta"></p><a id="original" target="_blank" rel="noopener">查看未改动的原始 JPG</a></div>
<div id="cards" class="grid"></div><p class="small">点击图片可打开 PNG 原尺寸。三档使用同一纹理位置，只改变划痕深浅；掩码标出本次新叠加的划痕，不代表原照片所有历史缺陷。</p>
<div class="note"><h2>清洗结果</h2><p>剔除原筛查中的 56 张不合格图和 15 张彩色照片，再移出 11 张明显模糊、已有严重破损、水印或拼贴的参考图。所有剔除项都保留在原目录，原因写入清单。未对原图做生成式“修干净”。</p><table><thead><tr><th>划分</th><th>原图数</th><th>配对数</th></tr></thead><tbody><tr><td>训练</td><td>54</td><td>162</td></tr><tr><td>验证</td><td>5</td><td>15</td></tr><tr><td>测试</td><td>5</td><td>15</td></tr></tbody></table><p class="notice">同一原图的所有版本留在同一划分。192 对来自 64 张照片，不能当成 192 个独立来源。部分参考图仍有原生颗粒或轻微旧痕；本次没有额外加噪，也没有替它们去噪。</p><p>参考 PNG 保留完整画面和长宽比，仅把超过 1024 的长边缩小；小图不放大。未经修改的 JPG 另存于 clean_originals。当前纹理池可能跨划分共享，测试照片也曾在项目中使用，不能称为全新盲测或未知纹理测试。</p></div>
<p><a href="DATASET_CARD.md">数据说明</a> · <a href="manifest.csv">配对清单</a> · <a href="excluded.csv">剔除原因</a> · <a href="audit.json">完整核验结果</a></p></main>
<script>const DATA=__DATA__;const source=document.getElementById('source'),level=document.getElementById('level');
DATA.sources.forEach((s,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=s.id+' · '+({train:'训练',validation:'验证',test:'测试'}[s.split]);source.appendChild(o)});source.value=String(Math.max(0,DATA.sources.findIndex(s=>s.id==='lrp_img15')));
function draw(){const s=DATA.sources[Number(source.value)],r=s.levels[level.value];document.getElementById('meta').textContent='源文件：'+s.source_path+' ｜ 纹理：'+r.texture_name+' ｜ 新划痕覆盖 '+(r.support_coverage*100).toFixed(2)+'%';document.getElementById('original').href=s.original_path;document.getElementById('cards').innerHTML=[[s.clean_path,'清洗后参考图'],[r.degraded_path,'仅叠加纹理划痕'],[r.mask_path,'本次划痕区域']].map(([f,t])=>'<article class="card"><h2>'+t+'</h2><a href="'+f+'" target="_blank" rel="noopener"><img src="'+f+'" alt="'+s.id+' '+t+'"></a></article>').join('')}
source.onchange=level.onchange=draw;document.getElementById('prev').onclick=()=>{source.value=String((Number(source.value)+DATA.sources.length-1)%DATA.sources.length);draw()};document.getElementById('next').onclick=()=>{source.value=String((Number(source.value)+1)%DATA.sources.length);draw()};draw();</script></html>'''

if __name__=='__main__':main()
