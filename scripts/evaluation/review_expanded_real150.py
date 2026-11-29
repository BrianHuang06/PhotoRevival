"""Record visual review and verify the completed automatic evaluation."""
from pathlib import Path
import json,re,collections
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/expanded_real150_20261102'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
p=read(OUT/'protocol.json'); records=read(OUT/'results.json')
assert len(records)==len(p['items'])==150
for r in records:
 with Image.open(OUT/r['id']/'mask.png') as im: w,h=im.size
 covered=np.zeros((h,w),dtype=bool)
 for l,t,rr,b in r['metadata']['tiles']: covered[t:min(b,h),l:min(rr,w)]=True
 assert covered.all(),r['id']
review={
 'scope':'All 150 original/automatic overlay/LaMa overview thumbnails visually inspected; not exhaustive native-resolution inspection. Both repair comparisons additionally inspected for E002,E005,E009,E034,E122,E135; automatic details for E102,E068,E120.',
 'manual_masks':False,'default_changed':False,'accuracy_metrics':None,
 'findings':{
  'E002':'Brick/ledge seams and handwritten number selected; repairs erase portions of normal writing.',
  'E012':'Overview shows margin handwriting selected and largely erased.',
  'E034':'Broad left abrasion, top degradation and thick white spot remain; selection includes hairline and clothing boundaries.',
  'E047':'Visually same underlying group photograph as previous R02, different version. Source-ID/hash dedup does not guarantee scene independence; not a new independent case.',
  'E062':'Fish X-ray slipped through weak content labels; unsuitable for ordinary old-photo quality claims.',
  'E068':'Detail shows bright fabric folds selected and altered; cannot infer hand safety from overview.',
  'E102':'Some thin marks reduced, but normal collar/lapel boundaries also changed; large wear remains. Not an unqualified success.',
  'E120':'Automatic detail demonstrates border edits; overview is insufficient to certify hands/faces.',
  'E122':'Near-clean control selects wall/ceiling structures and writing; scene damage must not be confused with photographic damage.',
  'E135':'Near-clean control selects branches/poles and image boundary; visible normal structure removal.',
 },
 'limitations':['Weak content/damage labels are not pixel ground truth or verified severity classes.','Near-clean controls are not guaranteed clean; E142 visibly degraded.','No complete historical exposure or perceptual duplicate audit; not blind validation.','Native mask-exterior equality does not protect falsely selected normal pixels.','Some unsuitable samples remain in the frozen run for transparent accounting; do not silently remove them to improve results.'],
 'conclusion':'Pipeline completed, but mixed omission and false edits persist across photos. No default promotion; no repair success rate claimed.'}
write(OUT/'visual_review.json',review)
v=read(OUT/'verification.json');v.update(full_native_tile_coverage=True,visual_review='overview_150_plus_selected_details; see visual_review.json')
html=(OUT/'index.html').read_text(encoding='utf-8')
html=html.replace('均不在上一批50张中。','已排除上一批相同来源编号和文件；仍发现同一照片的不同版本（E047），不是150个独立新场景。')
intro='<section><h2>检查结果与快速入口</h2><p>已完成150次自动检测、300张修复输出。总览检查覆盖150张，局部仅抽查；不代表全部细节安全。弱标签混入X光片等不适合样本，相对完好组也可能有破损，不能据此计算准确率或成功率。</p><p>重点：<a href="E034/comparison.jpg">E034 大片磨损漏检</a> · <a href="E002/comparison.jpg">E002 文字误修</a> · <a href="E102/detail.jpg">E102 衣领误修</a> · <a href="E135/comparison.jpg">E135 树枝误修</a></p><p>分组总览：'+ ' · '.join(f'<a href="overview_{i:03d}.jpg">{i}–{i+9}</a>' for i in range(1,151,10))+'</p></section>'
html=html.replace('<article id="E001">',intro+'<article id="E001">')
(OUT/'index.html').write_text(html,encoding='utf-8')
refs=re.findall(r'(?:src|href)="([^"]+)"',html)
assert all((OUT/x).is_file() for x in refs)
v.update(html_local_references_verified=len(refs),browser_interaction_tested=False);write(OUT/'verification.json',v)
done=dict(date='2026-11-02',status='completed_no_default_change',directory=str(OUT.relative_to(ROOT)).replace('\\','/'),photos=150,repair_outputs=300,content_counts=dict(collections.Counter(x['content_type'] for x in p['items'])),class_counts=dict(collections.Counter(x['dataset_class'] for x in p['items'])),default_changed=False,manual_masks=False,independent_blind_test=False,visual_review='150 overview thumbnails plus selected comparisons/details',conclusion=review['conclusion'])
write(OUT/'completion.json',done)
doc=ROOT/'docs/scratch_detector_iteration.json';state=read(doc);state['latest_expanded_full_pipeline']=done;write(doc,state)
with (ROOT/'docs/scratch_detection.md').open('a',encoding='utf-8') as f:
 f.write('\n\n## 2026-11-02 扩大150张完整流程测试\n\n已完成 `artifacts/evaluations/expanded_real150_20261102/index.html`：150次自动检测，Telea/LaMa各150张。保留的normal_texture_pilot/hard检测器，阈值0.1，原尺寸512分块、步长384；修复最长边1024，仅自动选区写回。没有人工掩码、训练或默认版本调整。\n\n按弱标签抽取120破损、30相对完好，跨五类内容及九个来源；排除test划分和旧50张的来源编号/文件哈希。视觉发现E047是旧R02的不同版本，E062为X光片，E142相对完好标签不可靠；不能视为独立盲测或据此报告成功率。\n\n150张总览均已查看，原尺寸细节仅抽查。E034大片磨损和厚白点仍漏；E002/E012文字误修；E102衣领边界误修；E135树枝误修。所有掩码与分数阈值一致、分块完整覆盖、300输出选区外像素不变、文件哈希和页面本地引用通过检查。这些工程检查不等于修复质量合格，更不能证明手脸安全。完整观察范围见visual_review.json。\n')
print(json.dumps(done,ensure_ascii=False))
