"""Record completed visual audit; do not run inference or alter frozen protocols."""
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/all250_detector_repair_cfg1_20261114'

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def write(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

notes = {
    '037': '大片亮色磨损仍在；边缘有生成碎点，两版均未完整修复。',
    '047': '头发亮色磨损部分减轻，仍有碎点及发丝软化，局部变化较小。',
    '056': '暗斑大部分去除；仍有细线、颗粒和网格样残留。',
    '173': '密集亮色磨损残留，手部和衣物结构发生改动；新版本局部改善。',
    '116': '稀疏暗斑大部分去除，仍有细线及颗粒，局部小幅改善。',
    '240': '机械边缘和底部局部改动，仍有暗痕及边缘碎片。',
    '011': '机械表面密集亮色破损大量残留，两版都有碎裂纹理。',
    '235': '树叶磨损部分去除，但叶片纹理变化、软化，无清晰全面优势。',
    '185': '长亮色斜划痕明显减弱，新版部分残留更少，但仍有断续白色碎片。',
    '229': '石面宽亮色磨损改善有限，两版都有明显残留。',
    '020': '草秆暗色破损部分减轻，仍有颗粒边界和自然纹理软化。',
    '036': '建筑暗斑明显减弱，残留碎点与细线，柱面局部改变。',
    '156': '岩石暗斑减弱，但修复处有颗粒状轮廓，石纹未恢复一致。',
    '060': '砖墙暗色碎点部分减轻，墙面和文字周围仍有细碎残留。',
    '250': '人像耳旁暗色损伤减轻，新版在耳旁及头发保留更多暗色残片。',
    '092': '建筑天空小暗点部分去除，两版差异细微，不能据此裁片确认整图退步原因。',
    '068': '暗色矩形纹理覆盖处两版均产生颗粒/网格样边界，未恢复砖纹。',
    '155': '景物亮色磨损减弱但仍大片残留，新版局部亮色碎片更明显。',
    '004': '亮背景上的暗斑减弱，但天空及横杆边缘有碎裂修复纹理。',
    '082': '人像背景暗痕减弱，肩部针织纹理明显变形，两版仍有背景碎点。',
    '015': '人像亮色小点大量保留，肩部针织结构局部受扰。',
    '245': '树冠亮点部分减弱，局部树叶纹理改变，不能仅凭该裁片定位全部正常误差增加。',
    '157': '机械亮色碎痕部分变淡，但密集残留和金属边缘纹理改动仍明显。',
    '069': '树叶亮色碎痕部分减轻，局部叶纹被改写，仍见细碎残留。',
    '234': '暗色磨损部分去除，但棋盘出现明显网格样伪影和内容重绘。',
    '017': '屋顶亮色线条明显减弱，檐下仍有碎点，局部屋顶纹理失真。',
    '209': '机器亮色碎片部分去除，新版局部残留减少，但仍有明显细碎磨损。',
    '115': '宽亮色磨损基本保留，树冠局部出现重绘和碎片。',
    '081': '右侧宽亮色磨损基本保留，自然细节未恢复。',
    '007': '檐下密集亮色斑点两版均大量残留。',
    '053': '机械底部亮色片状损伤部分减轻，但形成碎裂轮廓，仍远离参考。',
}

def main():
    selected = read(OUT / 'review_selection.json')['unique']
    assert len(selected) == len(notes) == 31
    reviews = []
    for case_id in selected:
        key = case_id.split('_')[1][3:]
        img = OUT / case_id / 'review_reference.png'
        assert img.is_file()
        reviews.append({'case_id': case_id, 'viewed': str(img.relative_to(ROOT)),
                        'sha256': hashlib.sha256(img.read_bytes()).hexdigest(), 'note': notes[key]})
    write(OUT / 'visual_review.json', {
        'reviewed_cases': 31, 'selection': 'predeclared rules, deduplicated',
        'scope': '31 native 256px crops, reference/input/interleave/mixed; not exhaustive whole-image visual review of all250. Crops selected by mask density, not output improvement. Qualitative AI inspection, not blinded human labels or semantic success rate.',
        'visual_pass': False, 'reviews': reviews,
    })
    analysis = read(OUT / 'analysis.json')
    a = analysis['groups']['all']
    acceptance = {
        'scope': 'Descriptive full250 confirmation of prior six-case repair criteria; no new post-hoc tuning or trained endpoint selection.',
        'checks': {'bright_mean_improves': analysis['groups']['light']['changes_pct']['visible_damage_mse'] < 0,
                   'dark_mean_not_worse': analysis['groups']['dark']['changes_pct']['visible_damage_mse'] <= 0,
                   'normal_mean_not_worse': a['changes_pct']['normal_mae'] <= 0},
        'numeric_pass': False, 'visual_pass': False, 'quality_accepted': False,
        'stable_overall_improvement_supported': False, 'production_changed': False,
    }
    write(OUT / 'acceptance.json', acceptance)
    report = ROOT / 'docs/all250_detector_repair_cfg1_20261114.md'
    marker = '## 完成核验与最终判断'
    current = report.read_text(encoding='utf-8')
    if marker not in current:
        current = current.replace('视觉结论随后追加。', '视觉检查已完成，结论见下文。')
        current += '''

## 完成核验与最终判断

全部500份修复输出完成：488份新推理、12份严格核验后复用，无空掩膜直通。500份新检测掩膜与冻结实验完全一致；输入、模型、输出哈希及掩膜外原图写回检查通过。全部指标重算，另独立复核20份输出。未训练、未改阈值、未替换生产模型。

全250例明显破损MSE从887.8465降至876.0355；可信正常MAE从0.057336降至0.055563（0–255尺度）。150例破损误差降低、100例升高；正常误差105例降低、144例升高、1例相同。只有50例在破损与正常区域两个指标上均不变差，另100例以正常误差上升换取破损误差下降。244/250例比破损输入的明显破损误差低，但这不是244例修复成功。

此前6例正常MAE改善21.67%，扩大后只有3.09%，19来源评估部分只有1.97%。小样本明显高估了正常内容保护收益，历史6例结果仍有效，但不能外推为全量效果。19来源167例明显破损误差只下降0.35%，全破损误差反而上升0.15%，接近持平。全量及19来源的总体破损、正常误差来源聚类95%区间均跨零，不支持稳定全面提升。

亮色125例明显破损误差下降2.49%，暗色125例上升0.63%；19来源内对应为下降1.05%和上升0.82%。本轮改动主要带来亮色的小幅收益，并未解决明暗均衡。分组对比不等同于“提高某种检测召回必然造成多少修复收益”的因果实验；两版掩膜在不同区域同时变化，不能由此给亮暗训练权重定下最优比例。

## 视觉检查

按预定规则查看31个不重复案例的原尺寸256像素参考/输入/旧/新四列裁片，包含改善、退步、残留严重和明暗代表案例。不是对全部250张逐像素盲审；裁片不能解释每张整图指标变化的全部原因。逐例记录见visual_review.json。

185的长亮色划痕、017的屋顶细线和209的机械磨损有局部改善；250的人像耳旁暗痕新版残留更多。082肩部针织结构、234棋盘、068砖墙存在纹理改写或网格样伪影。011、007、053的密集亮色碎痕以及115、081的宽亮色磨损仍明显。降低像素误差并不意味着恢复了正确结构，近干净参考也允许原有颗粒和细小痕迹。

结论：保留该研究候选与上一轮供比较，不提升为默认模型；全量数据不支持已取得稳定、兼顾明暗与正常内容的进步。后续判断应以这份全量分组结果为准，保留细划痕控制组，并增加独立照片来源与真实照片人工标注；本轮不自动开启新的训练或扩展推理。
'''
        report.write_text(current, encoding='utf-8')
    report_hash = hashlib.sha256(report.read_bytes()).hexdigest()
    summary = read(OUT / 'summary.json')
    summary.update(visual_review_pending=False, reviewed_cases=31, quality_accepted=False,
                   production_changed=False, final_report_sha256=report_hash)
    write(OUT / 'summary.json', summary)

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
        def handle_starttag(self, tag, attrs):
            self.links.extend(v for k, v in attrs if k in ('src', 'href') and v)
    checked = 0
    for name in ('index.html', 'review.html'):
        parser = Links()
        parser.feed((OUT / name).read_text(encoding='utf-8'))
        for value in parser.links:
            url = urlsplit(value)
            if url.scheme or not url.path:
                continue
            assert (OUT / unquote(url.path)).exists(), value
            checked += 1
    write(OUT / 'completion.json', {'completed': True, 'report_sha256': report_hash,
          'gallery_local_links_verified': checked, 'reviewed_cases': 31,
          'delivery_verification_passed': read(OUT / 'delivery_verification.json')['passed'],
          'quality_accepted': False, 'production_changed': False})
    write(OUT / 'execution.json', {'status': 'completed_not_promoted', 'completed': 500, 'total': 500,
                                  'visual_review_completed': True})
    mainline_path = ROOT / 'docs/research_mainline.json'
    mainline = read(mainline_path)
    mainline['all250_detector_repair_comparison'] = {
        'status': 'completed_no_stable_overall_gain_not_promoted', 'report': str(report.relative_to(ROOT)).replace('\\', '/'),
        'report_sha256': report_hash, 'cases': 250, 'photo_sources': 29, 'assessment_cases': 167,
        'fresh_detections': 500, 'fresh_inferences': 488, 'reused_outputs': 12, 'reviewed_cases': 31,
        'changes_pct': a['changes_pct'], 'paired_counts': a['counts'],
        'quality_accepted': False, 'production_changed': False,
    }
    write(mainline_path, mainline)
    agents = ROOT / 'AGENTS.md'
    text = agents.read_text(encoding='utf-8')
    entry = '- Full250 automatic repair evaluation complete (2026-11-14): `docs/all250_detector_repair_cfg1_20261114.md`; mixed-window vs interleave detectors, same latest SDXL LoRA/CFG1/1024.500 fresh matching detections,488 fresh repairs+12 verified reuse; all500 hashes/writeback/metrics verified.250 cases/29 repeated sources: visibleMSE-1.33%,all-damage-0.35%,normalMAE-3.09%;150 damage better,144 normal worse,50 jointly no worse. Light-2.49%,dark+0.63%;19-source167-case visible-0.35%,all-damage+0.15%,normal-1.97%. Overall source-cluster95% intervals cross zero; earlier6-case normal gain21.67% does not generalize.31 preselected native reference crops reviewed; residual damage, structure errors and grid-like artifacts remain. No stable overall improvement or promotion; known-material development, not250 independent photos or real blind truth. No training/threshold tuning/production changes.\n\n'
    if entry not in text:
        text = text.replace('# Project training conventions\n\n', '# Project training conventions\n\n' + entry, 1)
        agents.write_text(text, encoding='utf-8')
    print(json.dumps({'completed': True, 'reviewed': len(reviews), 'links_checked': checked,
                      'report_sha256': report_hash, 'acceptance': acceptance}, ensure_ascii=False))

if __name__ == '__main__':
    main()
