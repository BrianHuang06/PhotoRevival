"""Publish the observed gains and regressions without promoting the candidate."""
from pathlib import Path
import sys,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.train_expanded_normals_20261103 import OUT,OLD,read,write
NOTES={
 'D070':'SC01 用户指出的吸烟女性：0.1下额头、头发与部分手指的误选减少，右侧裂痕仍被检出；但白色发饰、烟和领口继续被误选并改变。0.5有所收缩，仍未完整保留这些物体。这张照片没有用于本轮训练或难例筛选。',
 'D021':'R02 合影：扩充后0.1背景、衣服和手部出现更严重块状涂抹，属于明确退步。0.5仍能去除部分长裂痕，但残留和局部异常并未消失。',
 'D071':'SC02 男孩：0.5下部分左侧竖向白线去除更多，但左眉眼附近仍模糊，右下衣袖附近出现较大填补区域。不能仅按白线减少判定成功。',
 'D072':'SC03 双人折痕：0.5下左侧部分白色折痕减少，仍有残线和接缝；两版都没完整修好。',
 'D001':'P154 密集划痕肖像：0.5两版仍大量漏检，扩充后并没有解决密集细划痕和边框改动问题。',
 'D033':'R14 左侧大片磨损：0.5扩充后更保守，但大片磨损基本仍在，不能把少改动算作修复改善。',
 'D038':'R19 建筑天空白条：0.5两版仍遗留大段白色缺损，扩充后未显现明确完整修复收益。',
 'D005':'N052 格纹衣服肖像：0.1扩充后部分上边缘伪影减轻，但衣服、肩部新增明显块状误修，不能视作整体改善。',
}
VAL={
 'AF041':'彩色女性：扩充后上方细线减少更多，但头发出现局部块状改变，需要同时看正常结构损伤。',
 'AF015':'多人合影：扩充后0.1左侧人物衣服及背景出现更明显块状涂抹，是验证集中的退步案例。',
}

def main():
    p=read(OUT/'protocol.json');s=read(OUT/'summary.json');m=read(OUT/'mining.json')
    result=dict(status='not_promoted_false_positive_goal_not_met',default_changed=False,
        conclusion='Data expansion improved recall and synthetic thin-line retention, but normal-pixel edits increased at both fixed thresholds; key accessory/cigarette false positives remain.',
        sample_counts=dict(clean_photos=36,clean_crops=92,labelled_hard_crops=173,labelled_hard_source_photos=91,real_damaged_train_photos=97,synthetic_line_pairs=640),
        user_photo='D070/SC01 evaluated only, not mined or trained',
        next_direction='Prioritize independent clean sources containing bright accessories, narrow white objects and skin highlights, with verified normal regions and paired line injections. Improve specific confusion coverage before scaling generic images again.',
        causal_limit='One seed and fixed budget with both clean-source screening and data expansion; observations do not isolate every change or prove a unique cause.')
    write(OUT/'decision.json',result)
    write(OUT/'visual_review.json',dict(status='8 historical full-photo comparisons and 2 labelled validation comparisons inspected',historical=NOTES,validation=VAL,not_all_outputs_visually_inspected=True))
    rows=''.join(f'<tr><td>{label}</td><td>{s[n]["precision"]:.1%}</td><td>{s[n]["recall"]:.1%}</td><td>{s[n]["clean_changed_rate"]:.2%}</td></tr>' for n,label in [('small010','扩充前0.1'),('new010','扩充后0.1'),('small050','扩充前0.5'),('new050','扩充后0.5')])
    cards=[]
    for rid,note in NOTES.items():
        cards.append(f'<article><h2>{rid}</h2><p>{html.escape(note)}</p><h3>同为0.1：原图 / 扩充前 / 扩充后</h3><a href="images/{rid}/focused010.jpg"><img src="images/{rid}/focused010.jpg" loading="lazy"></a><details><summary>0.1检测对照</summary><img src="images/{rid}/focused_detection010.jpg" loading="lazy"></details><h3>同为0.5：原图 / 扩充前 / 扩充后</h3><a href="images/{rid}/focused050.jpg"><img src="images/{rid}/focused050.jpg" loading="lazy"></a><details><summary>0.5检测对照</summary><img src="images/{rid}/focused_detection050.jpg" loading="lazy"></details></article>')
    for rid,note in VAL.items():
        cards.append(f'<article><h2>{rid} 验证照片</h2><p>{note}</p><img src="validation/{rid}/before_after010.jpg" loading="lazy"></article>')
    (OUT/'reviewed.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>扩大训练集：误检是否改善</title><style>body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;margin:24px 0;padding:18px}img{width:100%;height:auto}a{color:#176954}td,th{padding:8px 18px;text-align:left}</style><h1>训练集已扩大，但总体减少误修的目标尚未达到</h1><p><a href="index.html">全部36张旧照片检测与修复对照</a> · <a href="validation.html">全部33张标注验证照片</a></p><p>正常照片来源从5张调整扩大到36张；排除了24张存在可见或不确定破损、或并非照片的候选。使用92个正常照片裁剪、173个带原始标签的真实训练难例、640个合成细线样本。97张真实破损训练照片、模型、初始化、1800步预算、损失与阈值保持上一轮设置。展示照片没有用于训练和难例筛选。</p><table><tr><th>方案</th><th>精确率</th><th>检出率</th><th>正常像素实际改动</th></tr>'+rows+'</table><p>33张固定验证集，同九类目标按像素统计，不是修复成功率，也不是盲测。两个阈值下，检出更多，但正常像素改动也增多。因此未替换默认方案。</p><p>3张保留的合成细线检查：0.1下暗线检出78.7%→86.2%、亮线89.1%→92.5%；0.5下暗线70.6%→79.9%、亮线77.0%→87.2%。细线保留有所恢复，但这些是小规模合成检查，不能代表真实照片全部表现。</p><p>用户这张照片的发饰、烟和领口仍被误识别；合影与部分衣服出现退步。下一步应优先补充这些具体混淆物体的独立正常素材、可靠正常区域与成对划痕样本，而不是只增加一般正常照片数量。当前结果不能证明单模型无效，但说明本轮扩充不足以解决误检。</p><p>已人工核看8张历史整图和2张标注验证整图；完整69张均已生成结果，未逐张人工定性。</p>'+''.join(cards)+'</html>',encoding='utf-8')
    audit=ROOT/'artifacts/dataset_audits/clean_texture_20261103_recheck.json'
    write(audit,dict(previous_audit='clean_texture_20260917/inspection.json',review=p['clean_source_review'],accepted_sources=[dict(name=r['name'],sha256=r['sha256']) for r in p['clean_training_sources']],experiment=str(OUT),scope='Conservative source-level screening for this experiment; not newly hand-drawn damage masks or independent gold labels.'))
    print('REVIEW COMPLETE')

if __name__=='__main__':main()
