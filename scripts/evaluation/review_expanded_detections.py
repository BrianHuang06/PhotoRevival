"""Record visually inspected detection examples; no prediction changes."""
from pathlib import Path
import json,html
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/author_detection_expanded_20261103'
CASES=[
 ('D033','R14：此前左侧大片磨损的肖像','左侧和边缘的大块破损有较多紫色剥落标记，但覆盖不完整。人物、衣服和背景上的细划痕仍大量遗漏；Scratch 类为零，不能因为第三列有颜色就认为细划痕检测成功。'),
 ('D001','P154：满幅密集交叉划痕','模型没有输出任何 Scratch 像素；大面积斑驳被归为棕色污渍，但未沿细线完整定位。这张重度划痕照片仍然不适合直接自动修复。'),
 ('D005','N052：格纹衣服与手部附近划痕','背景、衣服和边缘的大量细线没有被标为划痕，只出现一些污渍、剥落和少量折痕标记。手部未出现大片着色，但这不是检测准确性的证明。'),
 ('D002','P048：顶部厚白斑与剥落','顶部和右上条状白色破损被较多标为紫色剥落，具有定位价值；周边细碎白点和细线仍有遗漏，轮廓较粗。'),
 ('D003','E034：左侧大片磨损与白斑','上方圆形白斑被标为剥落，左侧磨损部分被分到污渍；大片磨损覆盖不完整，细线没有被正确分到划痕。'),
 ('D004','P101：底部剥落与面部细线','底部白色缺损覆盖了部分剥落和污渍标记；穿过额头与脸部的细线仍未标出。'),
 ('D010','P235：分叉裂痕','部分线段被分到红色划痕，另一些被分到橙色折痕。合看所有类别覆盖更多，但右上暗线和多处细支线仍有缺口。'),
 ('D024','R05：人物衣服上细划伤','只在部分衣服和边缘位置出现零散划痕标记，长细线大多未形成完整覆盖；白色背景也有可疑标记。'),
 ('D021','R02：先前右侧暗裂痕合影','右侧暗裂痕被较长地标出，左侧仍断续；怀表链也被误判为划痕。这是检测进步和正常细节误检同时存在的例子。'),
 ('D071','SC02：较粗白裂痕','大部分明显白色裂痕被分到橙色 Fold，而不是红色 Scratch。只看红色会漏看模型实际覆盖，但部分衣领和衣服纹理也被选中。')
]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
records=json.loads((OUT/'records.json').read_text(encoding='utf-8'));protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
review=dict(processed_images=len(records),new_inference=67,reused_exact_predictions=24,whole_photo_boards_reviewed=[x[0] for x in CASES],cases=[dict(id=i,title=t,note=n) for i,t,n in CASES],observations=['Dense thin scratches on reinstated plate portraits remain poorly localized.', 'Thick white peels and some broad border damage receive partial coverage.', 'Staining and Fold predictions must be distinguished from Scratch; class confusion is material.', 'No ground-truth accuracy or recall estimate.'],limits=['Qualitative review of ten whole-photo boards, not exhaustive review of 91 images.', '91 distinct source files are not guaranteed independent photos; D009/E047 and D021/R02 are visibly related versions of the same group portrait.', 'No near matches at chosen pHash<=6 heuristic were found; the visibly related example demonstrates its limitation.', 'This turn performed detection and colored visualization only.'])
write(OUT/'visual_review.json',review)
style='<style>body{font:17px/1.65 system-ui;background:#f4f2ec;color:#24332e;margin:24px}article{background:#fff;padding:20px;margin:24px 0}img{display:block;width:100%;height:auto}a{color:#176954}p{max-width:1250px}</style>'
intro='<h1>重度肖像重新测试：自动检测的实际覆盖</h1><p>共展示 91 张历史图片：67 张新增模型推理，24 张复用上一轮同模型、同设置且校验一致的预测。包含此前排除的重度磨损、密集划伤肖像。本轮没有修复、增强或人工补画。</p><p><strong>左：原图；中：仅红色划痕；右：全部破损类别。</strong>紫色＝剥落，棕色＝污渍，橙色＝折痕，蓝色＝裂缝，青色＝材料缺失。中间没有红色，表示模型没有分到 Scratch 类，不是漏画了标记。</p><p>结果仍有明显局限：较粗裂痕和厚白斑有部分覆盖，密集细划痕仍大量漏检，存在类别混淆和正常纹理误检。颜色面积大不等于检测准确。图片为整图，点击可放大。</p><p><a href="index.html">查看全部 91 张（可筛选重度案例、人物，或按 R/P/N 编号查找）</a></p><p>这里重点核看 10 张，不提供总体准确率。91 张源文件包含少量同源版本，不能当成 91 个独立测试样本。</p>'
cards=[]
for rid,title,note in CASES:
    r=next(r for r in records if r['id']==rid)
    cards.append(f'<article><h2>{html.escape(title)}</h2><p>{html.escape(note)}</p><p>模型 Scratch 类覆盖：{r["scratch_fraction"]:.3%}（不是检出率）。</p><a href="images/{rid}/comparison.jpg"><img src="images/{rid}/comparison.jpg" loading="lazy"></a><p><a href="images/{rid}/original.jpg">原图大图</a> · <a href="images/{rid}/scratch_overlay.jpg">红色划痕大图</a> · <a href="images/{rid}/damage_overlay.jpg">全部类别大图</a></p></article>')
(OUT/'reviewed.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>重度肖像检测重点案例</title>'+style+intro+''.join(cards)+'</html>',encoding='utf-8')
completion=json.loads((OUT/'completion.json').read_text(encoding='utf-8'));completion.update(visual_review='10 whole-photo boards; reviewed.html',verification='verification.json',independent_photos=False);write(OUT/'completion.json',completion)
print(OUT/'reviewed.html')
