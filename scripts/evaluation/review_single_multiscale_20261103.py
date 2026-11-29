"""Record visual findings from inspected full-photo comparisons, including failures."""
from pathlib import Path
import sys,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.train_single_multiscale_20261103 import OUT,read,write
from scripts.evaluation.evaluate_single_multiscale_20261103 import rgb,mask,overlay
from scripts.evaluation.evaluate_artefact_current import board

NOTES={
 'D001':'P154 密集划痕肖像：0.1 将背景、衣服和边框连成大片，修复出现块状涂抹。0.5 明显收缩，但大部分细划痕仍在，边框仍有局部改变，不能算修好。',
 'D002':'P048 厚白剥落：0.1 过度扩大，边缘及衣服产生大块伪影。0.5 仍遗漏大部分白色剥落，右上填补和胸前白衬衣存在局部异常。',
 'D003':'E034 左侧磨损肖像：0.1 在边缘造成严重涂抹，领结也被改变。0.5 较保守，但左侧大片磨损、左上白斑仍明显。',
 'D004':'P101 下沿白色剥落：0.1 改动衣服和边框；0.5 虽少误改，下沿厚白区仍大面积残留。',
 'D005':'N052 格纹衣服与手部：0.1 改动额头/衣纹并破坏边缘，0.5 更接近原图。两者均未解决背景长线与密集细划痕。',
 'D021':'R02 合影长裂痕：0.1 覆盖裂痕更多，但中央手指、衣服及下沿受损。0.5 减少误改，裂痕仍有残段，不能宣称既完整去除又保护手部。',
 'D033':'R14 左侧磨损：0.1 部分抹除左边白色磨损，但出现块状填补，边框明显破坏。0.5 大量磨损残留，未解决此前关键问题。',
 'D038':'R19 建筑上方宽白条：0.1 去掉部分右侧白条，大片左侧仍在并残留接缝；0.5 更保守，白条去除有限。',
 'D071':'SC02 男孩白色折痕：0.5 比当前方案去掉更多上方和斜向白线，但左侧竖线残留、眉眼附近仍有模糊。0.1 过宽，眼睛和领口明显受损。属于局部收益，不能算成功修复。',
 'D072':'SC03 双人折痕：0.1 大幅抹掉裂痕的同时破坏女方脸部、男方额头。0.5 保留更多人物结构，也去掉部分白线，但裂痕与接缝仍在。',
 'D079':'Q066 草地正常纹理对照：作者方案在前景草地出现块状误修，新0.1只改2个像素，新0.5不改像素。这是避免误修的收益，不是破损修复成功案例。',
 'D088':'E067 双手肖像：整图观看未见明显手部破坏，新方案改动很少；不能由这一张推断已具备可靠手部保护，R02已有反例。',
}
VALIDATION_NOTES={
 'AF001':'桥梁：当前方案对部分细杆有误改，新方案保留更多结构；原片上的点状破损仍有残留。',
 'AF015':'多人合影：整图差异有限，不能作为明显修复成功案例。',
 'AF041':'彩色女性与花：新0.1对上方细线有所减弱，仍有残留；0.5更保守。没有充分证据称已全面修好。',
 'AF056':'公交车及底部文字：底部文字在修复后受到部分影响，0.5仍不能保证文字保护。',
}

def main():
    p=read(OUT/'protocol.json');summary=read(OUT/'summary.json')
    decision=dict(status='research_candidate_not_promoted',default_changed=False,
        conclusion='Real-label detection trade-off improved over the previous direct finetune, but historical-photo failures and synthetic thin-line regression prevent replacement.',
        primary_010='More true damage recovered, with severe over-selection on several heavy portraits and harmful A edits on hands/faces/clothes.',
        secondary_050='Higher validation precision and lower normal-pixel changes, but low recall, remaining heavy damage and local artifacts.',
        thin_line_regression='Three held-out normal crops with fixed synthetic lines: old dark/bright mean recall 96.37%/98.37%; new010 78.73%/89.05%; new050 70.57%/76.96%. Small synthetic proxy, not real-photo recall.',
        next_constraint='Preserve current thin-line behaviour while reducing broad-mask false positives; ignored background/text are not guaranteed protected. Do not expand repair regions merely to improve coverage.',
        inference='One unchanged SegFormerLine checkpoint, no auxiliary head or teacher at inference.',
        limitations=p['limitations'])
    write(OUT/'decision.json',decision)
    write(OUT/'visual_review.json',dict(status='12 historical full-photo cases and 4 labelled validation cases inspected',historical=NOTES,validation=VALIDATION_NOTES,not_all_outputs_visually_inspected=True,decision=decision['status']))
    cards=[]
    for rid,note in NOTES.items():
        f=OUT/'images'/rid;a=rgb(f/'original.png')
        board([a,rgb(f/'baseline_A.png'),rgb(f/'author_A.png'),rgb(f/'new050_A.png')],['原图','当前检测器 + A','作者检测器 + A','新单模型 0.5 + A'],f/'comparison050.jpg')
        board([a,overlay(a,mask(f/'baseline_mask.png')),overlay(a,mask(f/'author_mask.png')),overlay(a,mask(f/'new050_mask.png'))],['原图','当前检测 0.1','作者相同九类','新单模型检测 0.5'],f/'detection050.jpg')
        if rid in ['D021','D071']:
            board([a,rgb(f/'baseline_A.png'),rgb(f/'new050_A.png')],['原图','当前方案 + A','新单模型 0.5 + A'],f/'focused050.jpg')
        cards.append(f'<article><h2>{rid}</h2><p>{html.escape(note)}</p><h3>原图 / 当前 / 作者 / 新模型0.5</h3><a href="images/{rid}/comparison050.jpg"><img src="images/{rid}/comparison050.jpg" loading="lazy"></a><details><summary>新0.5与其他方案的检测对照</summary><img src="images/{rid}/detection050.jpg" loading="lazy"></details><details><summary>查看新0.1与0.5的完整修复对比（含退步）</summary><img src="images/{rid}/thresholds.jpg" loading="lazy"></details></article>')
    table=''.join(f'<tr><td>{label}</td><td>{summary[name]["precision"]:.1%}</td><td>{summary[name]["recall"]:.1%}</td><td>{summary[name]["clean_changed_rate"]:.2%}</td></tr>' for name,label in [('baseline','当前0.1'),('new010','新单模型0.1'),('new050','新单模型0.5'),('previous_real010','上一轮直接训练0.1'),('previous_real050','上一轮直接训练0.5')])
    (OUT/'reviewed.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单模型训练：收益与失败核看</title><style>body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;padding:18px;margin:24px 0}img{width:100%;height:auto}a{color:#176954}td,th{padding:8px 18px;text-align:left}</style><h1>训练完成，有局部收益，尚不替换当前方案</h1><p><a href="index.html">36张完整检测与修复对照</a> · <a href="validation.html">33张有标注验证照片</a></p><p>实际使用只需一个检测器。本轮97张真实标注训练、1800步；加入多尺度视野、破损类型辅助监督、细划痕重放和正常纹理。以下重点页展示预设0.5，同时保留0.1失败结果。没有逐张调阈值，未更改当前默认方案。</p><table><tr><th>方案</th><th>精确率</th><th>检出率</th><th>正常像素实际改动</th></tr>'+table+'</table><p>表格为33张固定验证照片、相同九类目标，按像素汇总；不是修复成功率，也不是盲测。0.1比上一轮直接训练少误检，但漏检更多；0.5较保守，仍遗漏约87%的目标破损像素。</p><p>三个保留的合成细线检查图也显示退步：暗线检出由96.4%降至新0.1的78.7%、新0.5的70.6%；亮线由98.4%降至89.1%、77.0%。这是小规模合成检查，不能当作真实照片总体检出率，但说明原有细线能力没有完全保住。</p><p>已核看12张历史整图和4张验证整图，未逐张人工判定全部69张。结论：当前训练组合尚未同时实现细线保留、大片覆盖和正常结构保护；A对大块选区的涂抹问题仍然存在。</p>'+''.join(cards)+'</html>',encoding='utf-8')
    print('REVIEW_COMPLETE',len(NOTES),'historical',len(VALIDATION_NOTES),'validation')

if __name__=='__main__':main()
