"""Record the assistant's completed visual review; require every selected board hash."""
import json, hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/real_red_fusion_20261118'
def read(name):return json.loads((OUT/name).read_text(encoding='utf8'))
def write(name,value):(OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

counts={}
for selection,seenfile in [('detector_visual_selection.json','reviewed_detector_boards.json'),('detector_material_visual_selection.json','reviewed_material_detector_boards.json'),('repair_visual_selection.json','reviewed_repair_boards.json')]:
    rows=read(selection);seen=read(seenfile)
    for r in rows:
        assert seen.get(r['id'])==r['sha256']==hashlib.sha256(Path(r['path']).read_bytes()).hexdigest(),r['id']
    counts[selection]=len(rows)
assert read('independent_verification.json')['passed']
notes=read('repair_visual_notes_in_progress.json')
notes['notes']['expanded_worst_regressions']='Nine final prespecified native boards reviewed:000163 dark-high normal;000764 light-high damage;000761 dark-high damage;000163 light-high damage/normal;000484 light-high damage/normal;000666 light-high damage/normal. Most obvious injected strokes are reduced in all arms but residual line-shaped texture remains. Candidate changes local stone/vegetation/portrait-adjacent texture and has some additional fine remnants. Several numerical worst regressions are subtle at native display, not broad catastrophic structural failures; do not describe them as equivalent to the original-material sweater or real-letter regressions. Earlier000163 dark-high damage benefit coexists with local normal-area changes.'
notes['complete']=True
write('repair_visual_notes.json',notes)
decision=('真实部分标注有学习收益，但本轮全流程不通过替换验收。3个留出来源的已标正例覆盖率由9.18%升至43.59%，不能当作真实整体准确率；扩展96例修复误差均值降低3.69%，来源聚类区间跨零。原250例修复误差均值增加2.36%，相对仅旧数据续训对照增加3.88%；19来源评估子集相对训练前增加4.27%。扩展正常MAE由0.001579增至0.002468，绝对量小但有增加；真实文字误修与原素材衣服结构退步仍可见。保留研究权重，现有默认不变，不自动追加训练。')
findings=[
    f"实际逐板复查：真实照片检测{counts['detector_visual_selection.json']}板、素材/细线检测{counts['detector_material_visual_selection.json']}板、修复{counts['repair_visual_selection.json']}板，共{sum(counts.values())}板。包含8张真实整图概览和原生局部、固定6例原素材、24个扩展来源各1例固定代表、全部24例无新增破损对照，以及预先规定的最差回归例。不是逐张人工检查全部1134个修复结果。",
    '真实检测：R07/R12/R14已标划痕覆盖均增加；D005部分亮色边缘有所改善，但长暗线仍漏检，D038大片白色缺失仍未覆盖。R24文字、N081手写字和灰缝、N134金属接缝等存在误选风险。未标像素没有真实负例标签，不能据此计算真实精确率或误检率。',
    '真实修复：D005边缘小点有局部变化，D021长线、D070/D071粗裂纹和D038白色缺失仍明显。N081新模型擦除或扭曲了更多手写数字，是明确的正常内容退步；N134和P039局部接缝、标牌变化也没有证明净修复收益。',
    '原素材：116暗色孤立斑点三组都修得较好；155/221新模型留下更多宽片状亮色磨损，141手部/桌面仍有严重伪影。200/042/082新模型更明显地改写了毛衣纹理和领口；这些同来源例子不能当成相互独立照片。',
    '扩展细划痕：000163暗色石刻裂纹和000728纸边暗斑有局部收益，000431屋檐下细亮线三组均有较好去除；000092额头暗线仍残留，000765建筑边界出现局部修复痕迹。最差回归例主要为小范围残留与纹理改写，多数差异较细微，不能夸大为大范围图像毁损。',
    '24例无新增破损对照的选定局部未见明显的大范围结构改变，但像素核算并非零误差：正常明显变化像素训练前28、新模型54，总正常像素20,668,416。扩展96例则为2,323→3,401 /82,602,080。百分比增长必须结合很小的绝对基数理解。',
    '助手标注与助手目测不是独立人工金标准；原素材、扩展资料均为反复开发数据。3个真实留出正例来源数量少且题材相近，不能由此宣称真实老照片的普遍泛化。',
]
write('visual_review.json',dict(complete=True,reviewer='assistant; individual native boards and real whole-image overviews actually inspected',decision=decision,findings=findings,board_counts=counts,repair_cases_seen=len({r['case'] for r in read('repair_visual_selection.json')}),sources=['detector_visual_notes.json','material_detector_visual_notes.json','repair_visual_notes.json'],production_changed=False))
print('VISUAL_REVIEW_COMPLETE',counts)
