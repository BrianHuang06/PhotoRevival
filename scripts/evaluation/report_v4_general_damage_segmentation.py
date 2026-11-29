"""Build and verify the local review page for the v4 general-damage pilot."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/v4_general_damage_segmentation_fp32_20260917'

def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

records=read('records.json');summary=read('summary.json');audit=read('audit.json');assert audit['status']=='passed'
review=OUT/'review';review.mkdir(exist_ok=True)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
methods=('base_validation_selected','tuned_fixed_0.4','tuned_validation_selected')
labels={'base_validation_selected':'原模型·验证阈值','tuned_fixed_0.4':'新模型·固定 0.4','tuned_validation_selected':'新模型·验证阈值'}
sources=sorted({r['source_id'] for r in records if r['split']=='test'})
for source in sources:
    row=next(r for r in records if r['source_id']==source and r['level']=='medium')
    clean=Image.open(row['clean_path']).convert('RGB');damaged=Image.open(row['degraded_path']).convert('RGB')
    import numpy as np
    a=np.asarray(clean.convert('L'),np.int16);b=np.asarray(damaged.convert('L'),np.int16);truth=Image.fromarray((np.abs(a-b)>=3).astype(np.uint8)*255).convert('RGB')
    panels=[(clean,'干净参考'),(damaged,'v4 原色纹理破损'),(truth,'可见变化真值 ≥ 3')]
    panels += [(Image.open(OUT/row['outputs'][m]['mask_path']).convert('RGB'),labels[m]) for m in methods]
    tw,th,lh=400,320,30;canvas=Image.new('RGB',(tw*3,(th+lh)*2),(244,242,234));draw=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(panels):
        im.thumbnail((tw-12,th-12),Image.Resampling.LANCZOS);x=(i%3)*tw+(tw-im.width)//2;y=(i//3)*(th+lh)+lh+(th-im.height)//2;canvas.paste(im,(x,y));draw.text(((i%3)*tw+8,(i//3)*(th+lh)+4),label,fill=(25,45,39),font=font)
    canvas.save(review/f'{source}.jpg',quality=92)

test=summary['test']['all'];names={'base_fixed_0.4':'原模型固定 0.4','base_validation_selected':'原模型验证阈值','tuned_fixed_0.4':'新模型固定 0.4','tuned_validation_selected':'新模型验证阈值'}
rows=''.join(f"<tr><td>{names[m]}</td><td>{test[m]['precision']:.4f}</td><td>{test[m]['recall']:.4f}</td><td>{test[m]['f1']:.4f}</td><td>{test[m]['source_macro_f1']:.4f}</td></tr>" for m in names)
data=json.dumps(sources,ensure_ascii=False).replace('</','<\\/')
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v4 广义破损分割基线</title><style>body{{margin:0;background:#f3f2eb;color:#203832;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1260px;margin:auto;padding:28px}}h1{{margin:0}}.box{{background:white;border-radius:12px;padding:16px 20px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{padding:9px;text-align:right;border-bottom:1px solid #dce5e0}}th:first-child,td:first-child{{text-align:left}}b{{color:#17624a}}select{{font:inherit;padding:7px}}img{{width:100%;display:block}}@media(max-width:700px){{main{{padding:12px;overflow-x:auto}}}}</style><main><h1>v4 广义破损分割基线</h1><p>54 个 train 来源训练 300 步；5 个 validation 来源选阈值；5 个 test 来源一次确认。输入只有破损图。</p><div class="box"><table><thead><tr><th>Test 方法</th><th>Precision</th><th>Recall</th><th>F1</th><th>来源宏 F1</th></tr></thead><tbody>{rows}</tbody></table></div><div class="box"><b>结果：</b>新模型验证阈值的 test recall 为 {test['tuned_validation_selected']['recall']:.2%}、来源宏 F1 为 {test['tuned_validation_selected']['source_macro_f1']:.4f}。它解决了旧划痕骨干的大面积漏检，但 precision 只有 {test['tuned_validation_selected']['precision']:.2%}，正常结构保护仍需继续改进。</div><div class="box">查看 test 中档来源： <select id="source"></select></div><img id="sheet" alt="对照图"><p><a href="experiment_report.md">实验报告</a> · <a href="summary.json">完整指标</a> · <a href="audit.json">核验结果</a></p></main><script>const S={data},sel=document.getElementById('source'),img=document.getElementById('sheet');S.forEach(x=>{{const o=document.createElement('option');o.value=x;o.textContent=x;sel.appendChild(o)}});function draw(){{img.src='review/'+sel.value+'.jpg'}}sel.onchange=draw;draw();</script></html>'''
(OUT/'index.html').write_text(html,encoding='utf-8')
for source in sources:assert (review/f'{source}.jpg').is_file()
page={'status':'passed','sources_checked':len(sources),'review_sheets':len(sources),'summary_sha256':sha(OUT/'summary.json'),'records_sha256':sha(OUT/'records.json'),'browser_render_visually_inspected':False}
(OUT/'page_check.json').write_text(json.dumps(page,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(page,ensure_ascii=False,indent=2))
