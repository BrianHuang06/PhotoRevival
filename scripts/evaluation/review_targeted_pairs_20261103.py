"""Record observed paired-data gains and regressions without changing production."""
from pathlib import Path
import sys, html
from collections import defaultdict, Counter
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.training.train_targeted_pairs_20261103 import OUT, OLD, read, write

NOTES = {
    'D070': '吸烟女性：0.5下白色蝴蝶结、香烟和领口明显保留得更好，右侧白裂痕仍有去除效果。但裂痕暗轮廓、小划痕仍在，左上边缘出现填补伪影。0.1下也有改善，但香烟仍有误改。此图未用于本轮定向训练。',
    'D021': '合影：0.1下中央手部比之前少一些块状破坏，但手指仍被改变，背景和下边缘仍有大块涂抹；0.5更保守，长裂痕仍有残留。没有完整解决右侧裂痕修复问题。',
    'D071': '男孩：0.5下顶部白裂痕有去除效果，左侧竖向白线及眉眼处仍有残留、模糊，右下角仍有明显填补区域。与之前相比没有明确整体胜出。',
    'D072': '双人折痕：0.5下两版都只修复部分折痕，左侧密集折线、脸部接缝和顶部大片缺损仍在，未解决重度损伤。',
    'D005': '格纹衣服肖像：0.1下领口下方衣料的块状误改明显减轻，手部整体形状可见；右肩与边框仍有填补伪影，大量细划痕仍漏掉。这是失败回归检查，不作为成功案例。',
    'D033': '左侧大片磨损肖像：0.5下边框改动减少，但左侧磨损基本仍在。少改动不等于修复成功，继续作为已知失败案例。',
}

def main():
    s = read(OUT / 'summary.json')
    groups = defaultdict(Counter)
    for r in read(OUT / 'targeted_development.json'):
        groups[(r['split'], r['kind'], r['model'], r['threshold'])].update({k:r[k] for k in ['normal','fp','positive','tp']})
    diagnostics = [dict(split=k[0], kind=k[1], model=k[2], threshold=k[3], **v,
                        normal_fpr=v['fp']/max(v['normal'],1),
                        line_recall=v['tp']/v['positive'] if v['positive'] else None)
                   for k,v in groups.items()]
    write(OUT / 'targeted_summary.json', diagnostics)
    write(OUT / 'visual_review.json', dict(status='6 historical full-photo comparisons inspected',
        historical=NOTES, validation={}, not_all_outputs_visually_inspected=True,
        inspection_scope={'D070':['0.1 repair','0.5 repair','0.1 detection'],
                          'D021':['0.1 repair','0.5 repair'], 'D071':['0.5 repair'],
                          'D072':['0.5 repair'], 'D005':['0.1 repair'], 'D033':['0.5 repair']}))
    write(OUT / 'decision.json', dict(status='research_only_not_promoted', default_changed=False,
        conclusion='Targeted paired data improves accessory preservation on D070; threshold 0.1 trades lower normal edits for lower damage recall. At threshold 0.5 aggregate precision, recall and normal edits regress. Overall replacement is not justified.',
        comparison='Previous expanded-normal candidate versus targeted paired candidate, same original initialization and 1800-step budget, both with A repair.',
        source_counts=dict(targeted_train_sources=8, targeted_train_regions=18, normal_controls=18,
                           synthetic_line_versions=144, development_sources=2, development_regions=4),
        known_failures=['D070 residual scratch outlines and edge artifact','D021 altered fingers and incomplete long-scratch repair','D033 broad wear mostly missed'],
        causal_limit='Single seed; targeted sampling and development-source exclusion changed together. Synthetic variants are not independent real photos. Historical and validation photos are repeated development comparisons, not a new blind test.',
        next_direction='Retain paired-source labeling and ignored uncertain pixels. Broaden independent real normal-object and real-damage examples; validate normal-detail preservation jointly with retained scratch recall before promotion.'))
    rows = ''.join(f'<tr><td>{label}</td><td>{s[k]["precision"]:.1%}</td><td>{s[k]["recall"]:.1%}</td><td>{s[k]["f1"]:.1%}</td><td>{s[k]["clean_changed_rate"]:.2%}</td></tr>'
        for k,label in [('small010','训练前候选 0.1'),('new010','定向训练后 0.1'),('small050','训练前候选 0.5'),('new050','定向训练后 0.5')])
    cards = []
    for rid,note in NOTES.items():
        images = ''
        for suffix,label in [('050','0.5'),('010','0.1')]:
            images += f'<h3>同为阈值 {label}：原图 / 加入定向样本前＋A / 加入定向样本后＋A</h3><a href="images/{rid}/focused{suffix}.jpg"><img src="images/{rid}/focused{suffix}.jpg" loading="lazy" alt="{rid} 完整照片修复对照"></a><details><summary>展开对应自动检测</summary><a href="images/{rid}/focused_detection{suffix}.jpg"><img src="images/{rid}/focused_detection{suffix}.jpg" loading="lazy" alt="{rid} 自动检测对照"></a></details>'
        cards.append(f'<article><h2>{rid}</h2><p>{html.escape(note)}</p>{images}</article>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>定向训练：局部误检改善，整体尚未胜出</title>
<style>body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;margin:24px 0;padding:18px}img{width:100%;height:auto}a{color:#176954}td,th{padding:8px 18px;text-align:left}table{background:white; border-collapse:collapse}summary{cursor:pointer} .table{overflow:auto}</style>
<h1>蝴蝶结和香烟保留改善，但整体仍不宜替换</h1>
<p><a href="index.html">全部36张历史整图对照</a> · <a href="validation.html">全部33张标注验证照片</a> · <a href="decision.json">本轮结论记录</a></p>
<p>本轮使用8张已有来源照片的18个审核正常区域、18个正常对照及144个配对划痕版本；另留2张来源照片的4个区域作开发检查。合成变体不是144张独立真实照片。只对审核区域赋标签，周围不确定像素不参与损失。修复阶段全部使用检测器自动生成的遮罩。</p>
<p>沿用97张真实破损训练照片；两轮均从原保留模型开始训练1800步，真实训练样本仍占一半，其余在正常/合成样本中重放。定向样本约占各重放池的一半。开发来源63已从普通重放池移除。模型结构、修复A和对照阈值保持一致。</p>
<h2>33张有标注照片的汇总</h2><div class="table"><table><tr><th>方案</th><th>精确率</th><th>破损检出率</th><th>F1</th><th>正常像素实际改动</th></tr>''' + rows + '''</table></div>
<p>以上为固定验证集九类目标的像素指标，不能当作照片修复成功率。0.1下正常区域改动减少约26%，但检出率下降约5个百分点；0.5下三项主要指标都没有整体改善。默认方案未替换。</p>
<h2>定向开发检查：改善能否迁移到未参与本轮训练的来源</h2>
<p>2张来源的4个正常区域：0.1下正常误选由0.040%降至0；0.5下前后均为0。32个配对合成划痕版本：0.1下划痕检出率92.55%→91.78%，周围正常像素误选1.58%→0.81%；0.5下检出率86.28%→86.57%，正常误选0.47%→0.31%。范围很小，且这些来源可能在早期模型训练中出现过，因此仅作开发诊断，不是独立盲测。</p>
<p>另外3张既有合成细线检查：0.1下暗线检出86.18%→84.30%、亮线92.46%→90.59%；0.5下暗线79.88%→81.20%、亮线87.20%→82.91%。不能声称所有细线能力都得到保留。</p>
<p>已生成69张完整照片的检测与修复结果，人工核看以下6张重点历史整图；未逐张人工评价全部结果。单次固定种子实验，也同时调整了定向采样与开发来源排除，不能据此确认唯一因果。</p>
<p>结论：保留这批配对数据和实验作为针对具体误检的证据，模型仅保留为研究候选。接下来需要增加不同来源的真实正常物体与真实破损对照，联合约束正常细节保留和划痕检出，不能只靠继续增加相同来源的合成版本。</p>''' + ''.join(cards) + '</html>'
    (OUT / 'reviewed.html').write_text(page, encoding='utf-8')
    print('REVIEW COMPLETE: 6 full-photo cases; no production change')

if __name__ == '__main__':
    main()
