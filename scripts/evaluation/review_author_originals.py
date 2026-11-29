"""Add qualitative observations without modifying frozen inference artifacts."""
from pathlib import Path
import json,html
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/author_eomt_originals_20261103'
CASES=[
 ('R02','右侧暗裂痕明显改善','作者检测器覆盖了右侧较长的暗裂痕，接相同 A 后明显减轻；左侧裂痕仍有断续残留，衣服局部变平滑，原有怀表链也被误选、抹掉。这是有收益但不完整的修复。'),
 ('SC02','白色裂痕大幅减轻，仍有灰线','男孩头顶、背景及眼眉附近的白色裂痕大幅减轻；修后仍有暗灰线和眼眉附近模糊，不能视作完整恢复。'),
 ('SC03','多条裂痕改善，脸部仍需谨慎','男女合影上方及男性面部附近多条裂痕减轻，女性眼部和左侧密集裂痕仍有残留；局部转为灰线，背景有涂抹。'),
 ('R19','大片条状破损改善，边缘仍失败','建筑上方横贯天空的大条白色破损大幅减轻，但顶部右侧仍有黑白碎块和不自然的填充；这不是大缺失已经解决。'),
 ('Q066','草地出现明显误修','前景一些线状痕迹被清除，但草地纹理也被大片抹平，底部出现块状痕迹。这张不建议使用作者版本。'),
 ('Q061','细划痕仍然漏检','海景上方弯曲细线和中部竖线仍有明显残留，仅部分线段淡化。默认缩放到 512 可能损失细线信息，但本轮未做尺度消融，不能确定主因。'),
 ('SC01','当前方案并未被全面超过','两种方案都减轻右侧较粗裂痕，作者版本还有部分白点和细线；边角填充不自然。当前方案在部分小斑点上更积极，不能判作者全图更优。'),
 ('Q080','边缘修复有限','底部局部缺损有所填充，但仍留下不自然的形状与色差，天空污渍和整体泛黄保持原状。'),
 ('Q096','题字保留，修复收益较小','底部题字在整图对照中保留，人物没有明显大范围涂抹；收益主要在边缘，仍有边缘变形。仅这一例不能证明所有文字都安全。'),
 ('E067','较少改动的对照','作者选中范围为零，输出像素与原图一致。保留手部与衣服细节，但也没有实际修复收益。')
]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    review=dict(photos_processed=24,full_comparison_boards_reviewed=[r[0] for r in CASES],scope='Qualitative whole-photo review of 10 cases, not a success-rate estimate for 24 photos or an exhaustive native-pixel audit.',cases=[dict(id=i,title=t,note=n) for i,t,n in CASES])
    decision=dict(status='retain_research_candidate_not_promote',default_changed=False,author_model_revision=p['author_model']['revision'],model_path=p['author_model']['path'],observed_gains=['R02 right dark crack','SC02 broad white cracks','SC03 several portrait cracks','R19 broad sky damage'],observed_limits=['Q066 grass false removal','R02 watch chain false removal','Q061 thin-line misses','Residual grey seams and large-hole artifacts after A'],next_step='Investigate preserving texture and fine-line localization, with unchanged A and fixed images; do not merge masks blindly.',metrics='No accuracy, recall or restoration success rate without reliable ground truth.',storage='Author weights and isolated Transformers runtime are on D drive; outputs in project C drive.')
    write(OUT/'visual_review.json',review);write(OUT/'decision.json',decision)
    cards=[]
    for rid,title,note in CASES:
        cards.append(f'<article><h2>{rid} · {html.escape(title)}</h2><p>{html.escape(note)}</p><a href="images/{rid}/comparison.jpg"><img src="images/{rid}/comparison.jpg" loading="lazy" alt="{rid} 整图修复对比"></a><p><a href="images/{rid}/author_A.png">作者方案原尺寸结果</a> · <a href="images/{rid}/baseline_A.png">当前方案原尺寸结果</a> · <a href="images/{rid}/detection.jpg">自动检测对比</a> · <a href="images/{rid}/enhanced.jpg">两边加同样温和增强</a></p></article>')
    style='<style>body{font:17px/1.65 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;padding:20px;margin:24px 0}img{width:100%;height:auto}a{color:#176954}p{max-width:1200px}</style>'
    intro='<h1>作者 EoMT-DINOv3＋A：有明确进步，仍有误修</h1><p>24 张原有照片已跑完整流程。左：原图；中：当前检测器＋A；右：作者新检测器＋同一个 A。主对照不加温和增强，点击图片查看整图大图。没有训练、人工修复掩膜或更改网页默认方案。</p><p>右侧暗裂痕、较粗白裂痕和部分条状剥落改善明显；草地误抹、细线漏检、灰色残痕和大缺失填充仍未解决。保留作者权重作为研究候选，不宣称全面优于当前方案。</p><p><a href="index.html">查看全部 24 张整图对照</a></p><p>下面核看了 10 张整图，包含进步、失败和变化较小的案例；它们不是按分数挑出的“最佳样例”，也不代表 24 张的成功率。未发现与 ARTeFACT 照片的文件/近似重复，但无法排除同源或作者训练重合。</p><details><summary>接入方法与坐标修正</summary><p>作者默认预处理先按比例缩放到最长边 512，再在右侧/底部补边到正方形。本地 5.6.2 版本的语义后处理与作者演示组合没有去掉补边，会拉伸检测坐标。本轮保留原模型、预处理、类别分数和 argmax，只在回原图前去掉补边；矩形坐标测试已通过。原演示未对齐类别图单独存档，不用于 A 修复。</p><p>修复类别：缺失、剥落、灰尘、划痕、毛发、污物、折痕、裂缝、穿孔。文字、印章、贴纸、污渍、烧灼、漏光和背景不交给 A；识别错误仍会造成误修。当前检测器原尺寸分块；作者按其默认 512 输入。本轮比较实际流程，未证明分辨率或模型结构单独造成差异。</p></details>'
    (OUT/'reviewed.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>作者模型修复对照：结果与问题</title>'+style+intro+''.join(cards)+'</html>',encoding='utf-8')
    index=OUT/'index.html';body=index.read_text(encoding='utf-8');marker='<p id="alignment-note">接入时修正了作者演示的补边坐标映射，未改变模型权重或手工修改破损范围；说明见结果页。</p>'
    if 'id="alignment-note"' not in body:index.write_text(body.replace('<article',marker+'<article',1),encoding='utf-8')
    complete=json.loads((OUT/'completion.json').read_text(encoding='utf-8'));complete.update(visual_review='10 whole-photo comparison boards; reviewed.html',decision='retain candidate; do not promote',verification='verification.json');write(OUT/'completion.json',complete)
    print(OUT/'reviewed.html')
if __name__=='__main__':main()
