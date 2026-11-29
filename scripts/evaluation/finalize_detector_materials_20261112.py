from pathlib import Path
import json
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
from photo_revival.training.supervision_lora_trainer import read,write,sha
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/detector_materials_20261112'
s=read(OUT/'summary.json');p=read(OUT/'protocol.json');assert read(OUT/'verification.json')['passed']
assert sha(ROOT/'scripts/evaluation/audit_detector_materials_20261112.py')==p['script_sha256']
decision='固定hard010在这250张素材合成图上漏检严重，同时存在正常结构误选；当前自动检测是完整修复流程的明显瓶颈。此结论仅针对合成开发图，不能冒充真实照片人工标注准确率。'
notes={'003/037/047':'明显合成破损命中为0；女孩照片大块磨损和脸发区域破损未进入自动选区。','100/114':'部分稀疏点状或线状损伤命中较好，但仍有建筑及植物区域误选。','109/116/185':'明显破损召回较高的案例仍夹杂大量可信未注入区域选点，不能只凭高召回认为检测准确。','240':'机械边缘、管线和地板纹理大量被误选。'}
write(OUT/'visual_review.json',dict(completed=True,scope='review_cases.json中全部9例输入/自动选区/颜色叠加图，非全部250例人工审查',decision=decision,cases=notes))
m=s['micro'];c=s['counts'];lines=['# 固定检测器：250素材合成图核对（2026-11-12）','',decision,'','250张原始素材合成图重新运行hard010（SegFormer B0、阈值0.1、原生512窗口、步长384，输入1024），结果与历史自动掩膜全部逐像素相同。没有重训、调整阈值或改变修复模型。','','| 指标 | 结果 | 定义 |','|---|---:|---|']
for key,label,definition in [('visible_recall','明显破损召回率','命中的明显破损/全部明显破损'),('visible_precision_strict','明显目标精确率','可信区域内，命中明显破损/全部检测选区；淡纹视为非目标'),('f1','明显目标F1','上述精确率与召回率的调和平均'),('iou','明显目标IoU','命中/并集'),('effective_recall','含淡纹有效破损召回率','命中变化>2的像素/全部有效破损'),('known_normal_false_positive_rate','可信未注入区域误选率','误选正常像素/全部可信未注入像素'),('pixel_accuracy','像素准确率（不宜作主指标）','可信区域TP+TN/总像素，受正常背景占比主导')]:lines.append(f'| {label} | {m[key]:.2%} | {definition} |')
lines+=['',f"明显破损共{c['tp']+c['fn']:,}像素，命中{c['tp']:,}，遗漏{c['fn']:,}（{1-m['visible_recall']:.2%}）。每张图召回率中位数{s['median']['visible_recall']:.2%}；149/250张低于10%，7张完全没有命中。",'','检测器全部选中像素的构成（包括不确定区域）：','', '| 类别 | 占全部选区 |','|---|---:|']
for key,label in [('tp','明显破损'),('hit_faint','注入淡纹：差值>2且<24'),('hit_subtle','注入极弱变化：差值<=2'),('hit_normal','可信未注入区域'),('hit_uncertain','参考不确定区域，不能判定对错')]:lines.append(f"| {label} | {c[key]/c['selected']:.2%} |")
lines+=['','淡纹属于实际注入损伤，但不是用户本轮要求修复的明显区域，因此不能把所有非明显命中都称为误检。忽略所有注入淡纹和不确定区域，仅比较明显损伤与可信未注入区域，精确率为'+f"{m['visible_vs_known_normal_precision']:.2%}"+'，该分母与上表严格精确率不同。', '',f"亮色合成案例明显召回{s['by_tone']['light']['visible_recall']:.2%}，暗色案例{s['by_tone']['dark']['visible_recall']:.2%}。它们并非相同素材/照片的明暗配对，不能归因于颜色本身。",'','人工抽查9例：']+[f'- {k}：{v}' for k,v in notes.items()]
lines+=['','真值边界：明显区域由输入与参考最大RGB差>=24、注入alpha>0和可信区域共同定义；有效损伤阈值>2；正常区域是alpha=0且可信。逐图从原始图重算并核对保存标签。参考为近干净照片，少量真实旧痕可能仍存在，因此未注入区域误选并非严格实拍语义误检真值。1024下采用精确像素匹配，没有边界容差或膨胀。','', '这是250份已知素材、29个照片来源的开发评测，不是250张独立实拍标注测试。本轮未运行修复；按照当前只在自动选区写回的流程，大多数未选中的明显破损无法被后续修复改动。','', '[全部250张选区对照](../artifacts/evaluations/detector_materials_20261112/index.html)']
rp=ROOT/'docs/detector_materials_20261112.md';rp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
page=OUT/'index.html';t=page.read_text(encoding='utf-8');t=t.replace('<h1>检测器自动选区核对</h1>',f'<h1>检测器自动选区核对</h1><p>明显损伤召回{m["visible_recall"]:.2%}，严格目标精确率{m["visible_precision_strict"]:.2%}；全部选区中可信未注入区域占{m["selected_normal_fraction"]:.2%}。</p><p>'+decision+'</p><a href="'+rp.as_uri()+'">指标定义与完整报告</a>');page.write_text(t,encoding='utf-8')
class Check(HTMLParser):
    def __init__(self):super().__init__();self.images=0
    def handle_starttag(self,tag,attrs):
        if tag=='img':self.images+=1
        for k,v in attrs:
            if k in ['href','src']:
                u=urlparse(v);path=Path(unquote(u.path).lstrip('/')) if u.scheme=='file' else OUT/v
                assert path.is_file(),v
check=Check();check.feed(t);assert check.images==750
write(OUT/'completion.json',dict(status='completed',fresh_detections=250,reviewed_cases=9,links_verified=True,gallery_images=750,report_sha256=sha(rp),gallery_sha256=sha(page)))
write(OUT/'execution.json',dict(status='completed'))
a=ROOT/'AGENTS.md';t=a.read_text(encoding='utf-8');t=t.replace('# Project training conventions\n','# Project training conventions\n\n- Detector material audit (2026-11-12): `docs/detector_materials_20261112.md`;250 fresh fixed hard010 masks exactly reproduce prior masks. On known visible synthetic changes: micro recall6.61%, strict trusted precision22.94%,F1 10.26%;93.39% visible pixels missed.26.78% of all selected pixels lie in trusted unmodified regions; faint/uncertain labels reported separately.9 visual examples inspected. Not real-photo human truth; no threshold/training/model change.\n',1);a.write_text(t,encoding='utf-8')
state=ROOT/'docs/research_mainline.json';d=read(state);d['detector_material_audit']=dict(status='completed',report='docs/detector_materials_20261112.md',visible_recall=m['visible_recall'],detector_changed=False);write(state,d)
print(decision)
