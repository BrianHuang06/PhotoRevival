"""Record human-readable visual review separately from the frozen experiment."""
from pathlib import Path
import json, html, re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/artefact_real_training_20261103'
cases = [
    ('AF041', '局部有效，但仍有误修', '墙面长裂痕明显减轻，0.5 比 0.1 更克制；0.1 同时抹掉了花束顶部的细枝。'),
    ('AF123', '折痕改善，人物细节有代价', '人物右侧的长折痕明显减轻。0.1 明显抹平交叉手臂处的手部和衣服细节；0.5 保留更多，但腿部衣料处仍有异常平滑、变形。不能作为完全成功案例。'),
    ('AF114', '重度折痕改善，结构受损', '横贯身体的折痕减轻，天空部分折痕减轻；0.1 同时损伤脸部、屋檐和边缘，0.5 仍残留折痕及边缘变形。'),
    ('AF005', '大缺失修复失败', '新检测覆盖更多缺角，但 A 把缺角附近拉成大块条带和涂抹，无法重建缺失场景；0.5 也未解决。'),
    ('AF001', '建筑结构仍不可靠', '旧模型明显误抹桥梁灯杆；新模型 0.5 保留较多灯杆，但细长结构仍有异常，水面等区域仍有残留破损。'),
    ('AF044', '小折痕减轻，0.1 误修正常区域', '上部横向折痕减轻；0.1 明显抹花裙摆、腿部附近的正常结构，0.5 相对克制。'),
    ('AF056', '文字保护失败', '底部手写题字仍被抹除，0.1 更严重。忽略文字训练标签并不等于保护文字。'),
    ('AF015', '缺乏明显修复收益', '整图观看时收益不明显；本页未加温和增强，不能用对比度变化代替修复收益。'),
]
review = dict(review_complete=True, scope='Qualitative inspection of eight saved whole-photo comparison boards, not a rating of all 33 or pixel-perfect preservation certification.', cases=[dict(id=i, assessment=t, observation=n) for i,t,n in cases])
decision = dict(date='2026-11-03', status='research_candidate_only_not_promoted', default_changed=False,
    candidate='trained/endpoint.pt', preferred_review_threshold=0.5,
    basis=['Real-label finetuning improves detection of target damage on 33 held-out-from-finetune photos.', 'Both thresholds increase clean-region edits; actual repair includes hand/face/structure damage and severe large-hole smearing.', 'Keep one final experimental endpoint for further work; current website detector and A remain unchanged.'],
    next_priorities=['Use intact structures and text-preservation supervision to reduce false removal, rather than only ignoring text labels.', 'Separate thin-damage repair from large material loss; current A is inadequate for large-hole reconstruction.'],
    limits=['Not a blind test: these photos were evaluated with the baseline earlier.', '97 training photos and 33 validation photos are a small dataset.', 'Detection metrics are pixel-level target-subset metrics, not restoration success rates.', 'No clean restoration ground truth is available.'])
for name, data in [('visual_review.json', review), ('decision.json', decision)]:
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
s = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
names = {'baseline':'训练前 0.1', 'trained010':'训练后 0.1', 'trained050':'训练后 0.5'}
rows = ''.join(f'<tr><td>{names[k]}</td><td>{v["precision"]:.1%}</td><td>{v["recall"]:.1%}</td><td>{v["clean_changed_rate"]:.2%}</td></tr>' for k,v in s.items())
cards = ''.join(f'<article><h2>{i} · {html.escape(t)}</h2><p>{html.escape(n)}</p><a href="validation/{i}/comparison.jpg"><img src="validation/{i}/comparison.jpg" loading="lazy" alt="{i} 整图修复对照"></a><details><summary>查看自动检测范围</summary><img src="validation/{i}/detection.jpg" loading="lazy"></details></article>' for i,t,n in cases)
page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实标注训练：结果与问题</title><style>body{background:#f4f3ed;color:#243a32;font:17px/1.65 system-ui;margin:24px}article{background:#fff;padding:20px;margin:24px 0}img{display:block;width:100%;height:auto}td,th{padding:8px 18px;border-bottom:1px solid #ccc}a{color:#176954}p{max-width:1100px}</style><h1>真实标注训练：检出更多，但还不能替换当前方案</h1><p>97 张真实照片训练 1,200 步，33 张照片验证；验证照片未参与本轮训练，但此前看过，不是盲测。只训练检测器，修复仍用相同的 A。全部自动检测，不使用人工修复掩膜，本页不加温和增强。</p><p>下面从左到右：原图、训练前＋A、训练后 0.1＋A、训练后 0.5＋A。点击图片查看整图大图。</p><table><tr><th>方案</th><th>检测精确率</th><th>破损像素检出率</th><th>正常像素实际改动比例</th></tr>''' + rows + '''</table><p>统计范围为划痕、折痕、剥落、缺失等本轮目标类别。忽略题字、印章、污渍、漏光等类别，不与此前全 15 类统计直接比较；“检出率”不是修复成功率。文字虽未当作修复目标训练，仍存在误删。</p><p><strong>结论：</strong>保留这一份训练权重作为研究候选，网页默认方案不变。接下来优先减少正常结构误检，并把大缺失与细划痕分开处理。</p><p><a href="index.html">查看全部 33 张完整验证结果</a></p>''' + cards + '</html>'
(OUT / 'reviewed.html').write_text(page, encoding='utf-8')
assert all((OUT / x).is_file() for x in re.findall(r'(?:href|src)="([^"]+)"', page))
completion = json.loads((OUT / 'completion.json').read_text(encoding='utf-8'))
completion.update(visual_review='complete: eight whole-photo cases', review='reviewed.html', decision='decision.json', verification='verification.json')
(OUT / 'completion.json').write_text(json.dumps(completion, ensure_ascii=False, indent=2), encoding='utf-8')
print(OUT / 'reviewed.html')
