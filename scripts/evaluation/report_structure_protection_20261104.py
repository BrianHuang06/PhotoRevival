"""Archive the actual rejected outcome and a self-contained local comparison page."""
from pathlib import Path
import sys,os,html
from html.parser import HTMLParser
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image
from scripts.evaluation.evaluate_structure_preserve_20261104 import read,write,sha,rgb,board,overlay
from photo_revival.current_restoration import CONFIG,HEAD

FIRST=ROOT/'artifacts/evaluations/structure_preserve_20261104'
ANCHOR=ROOT/'artifacts/evaluations/structure_anchor_20261104'
CAL=ROOT/'artifacts/evaluations/structure_calibrated_20261104'
OUT=ROOT/'artifacts/evaluations/structure_protection_review_20261104'
NOTES={
 'N091':'柱子高光：0.1候选保留明显更好；校准到0.04后，高光仍被削弱，保护收益回退。',
 'N134':'铆钉：两个候选仍削弱上部铆钉的暗部形状；0.04也未解决，不能记为保护成功。',
 'N081':'字迹与百叶：签名字形仍明显被抹掉，两个候选均未通过这项要求。',
 'P039':'树枝：0.1候选部分减轻枝条发白；0.04后明显的枝条误修仍在，改善有限。',
 'D070':'吸烟女子：右侧大部分白划痕仍能去掉，但暗色接缝未解决，香烟也仍被改变。不能只看白色减少。',
 'D021':'多人合照：裂痕处仍有暗线，手指附近仍有残留和模糊，未解决之前保留的问题。',
 'D071':'男孩：眼眉附近依旧不自然，横向划痕残留；减少检测范围没有解决修复接缝。',
 'D038':'街景：宽白带仍大面积残留；上方暗线是用户确认的破损，不能当正常线条保护。',
 'D072':'双人肖像：密集折痕仍大量保留；整图不足以支持修复质量改善。',
 'N121':'举手肖像：整图没有可确认的明显收益，不将覆盖率下降当成功。',
}
EXCLUDED={'P089','P048','N025','P015','P154','D005','D033'}

def link(path):return html.escape(os.path.relpath(path,OUT).replace('\\','/'),quote=True)
def pct(x):return f'{x*100:.3f}%'

def main():
    OUT.mkdir(exist_ok=True)
    rows=read(CAL/'historical_results.json');assert len(rows)==60
    p=read(ANCHOR/'protocol.json');assert sha(CONFIG)==p['initial_config_sha256'];assert sha(HEAD)==p['A_sha256']
    basecfg=read(CONFIG);assert sha(basecfg['checkpoint'])==basecfg['checkpoint_sha256']
    selections={name:read(folder/'selection.json') for name,folder in [('supervised',FIRST),('corrective',ANCHOR)]}
    confirm=read(CAL/'confirmation.json');pair=read(CAL/'paired_repairs.json');selected='step0400_calibrated'
    cal=read(ANCHOR/'calibration/results.json');point=next(r for r in cal['results']['step0400'] if r['threshold']==.04)
    decision=dict(date='2026-11-04',status='not_promoted',objective_achieved=False,default_changed=False,
        reason='Protection improves on aggregate, but real linear damage recall fails retention gate; writing and rivet damage persists.',
        training_source_photos=145,new_structure_train_sources=13,training_runs=2,steps_per_run=600,
        model_architecture_changed=False,repair_A_changed=False,manual_inference_masks=False,
        inference_detector_count=1,selected_for_diagnostic_only='corrective step0400 threshold0.04',
        original_acceptance=dict(normal_structure_fpr_ratio_max=.8,linear_recall_ratio_min=.95,each_linear_class_ratio_min=.9,synthetic_damage_mse_ratio_max=1.05),
        selection_gates=point['gates'],confirmation=dict(linear_recall_ratio=confirm['candidate']['linear_recall']/confirm['baseline']['linear_recall'],
            normal_changed_ratio=confirm['repair'][selected]['normal_changed_rate']/confirm['repair']['baseline']['normal_changed_rate'],
            real_linear_recall_baseline=confirm['baseline']['linear_recall'],real_linear_recall_candidate=confirm['candidate']['linear_recall']),
        paired_synthetic=pair['metrics'],calibration_eligible_thresholds=cal['eligible_thresholds'],
        limitations=['Historical photos and confirmation data previously observed; not blind.',
            'New normal labels are visually reviewed partial rectangles, not independent pixel-perfect gold.',
            'Synthetic line success does not imply real-scratch success.',
            'Pixel-weighted aggregate recall is low and dominated by broad annotations and large photos; this is no overall restoration success rate.',
            'Full-photo contact-sheet screening at0.1; eight detailed crops at0.1 and0.04, plus selected full photos. No claim of pixel-level review of all60 at0.04.',
            'Fixed encoder and short fine-tuning only; failure does not prove architecture incapable.'],
        next_work=['Audit dense normal glyph/rivet labels and include nearby genuine scratches as separate positives; do not relabel D038 dark damage as normal.',
            'Develop on new source groups; keep these60 as regression only.',
            'Require simultaneous per-class real recall and protected-structure performance; do not optimize synthetic lines alone.'])
    write(OUT/'decision.json',decision)
    for name,folder in [('supervised',FIRST),('corrective',ANCHOR)]:
        write(folder/'decision.json',dict(status='not_promoted',default_changed=False,reason='normal_false_positives_increased' if name=='supervised' else 'real_linear_recall_decreased',selection_status=selections[name]['status'],final_review=str(OUT/'index.html')))
    write(CAL/'decision.json',decision)
    review=dict(thresholds=dict(baseline=.1,corrective=.1,calibrated=.04),notes=NOTES,
        full_photo_screening_0_1=[r['id'] for r in rows],detailed_comparison_0_1_and_0_04=list(read(ROOT/'artifacts/evaluations/existing_case_review_20261104/detail_boxes.json')),
        full_photo_review_0_04=['N091','D070','D071'],excluded_from_main_gallery=sorted(EXCLUDED),quality_success_rate=None)
    write(OUT/'visual_review.json',review)
    checks=[];cards=[];excluded=[]
    for row in rows:
        rid=row['id'];dest=OUT/rid;dest.mkdir(exist_ok=True);a=rgb(row['source']);old=rgb(row['baseline_repair'])
        new=rgb(CAL/'historical'/rid/'repair.png');m=np.array(Image.open(CAL/'historical'/rid/'mask.png'));oldm=np.array(Image.open(row['baseline_mask']))
        assert a.shape==old.shape==new.shape and np.array_equal(a[m==0],new[m==0])
        assert sha(row['source'])==row['source_file_sha256'] and sha(CAL/'historical'/rid/'repair.png')==row['repair_sha256']
        board([a,old,new],['原图','原检测器 0.1 + A','保护候选 0.04 + A'],dest/'comparison.jpg')
        board([a,overlay(a,oldm),overlay(a,m)],['原图','原自动检测 0.1','候选自动检测 0.04'],dest/'detection.jpg')
        # Correct the inherited generic evaluation label in the calibrated folder too.
        board([a,overlay(a,oldm),overlay(a,m)],['原图','原自动检测 0.1','候选自动检测 0.04'],CAL/'historical'/rid/'detection.jpg')
        detail=''
        if (CAL/'review'/f'{rid}_detail.jpg').exists():
            detail=f'<details><summary>放大核对关键细节（仅展示裁切）</summary><img loading="lazy" src="{link(CAL/"review"/f"{rid}_detail.jpg")}" alt="{rid}细节：原图、原方案、候选0.04"></details>'
        note=NOTES.get(rid,'完整流程已生成；未做该图逐像素质量判定。')
        card=f'<article id="{rid}"><h2>{rid}</h2><p>{note}</p><a href="{rid}/comparison.jpg"><img loading="lazy" src="{rid}/comparison.jpg" alt="{rid}完整照片修复对照"></a><details><summary>自动检测对照</summary><img loading="lazy" src="{rid}/detection.jpg" alt="自动检测对照"></details>{detail}<details><summary>同一候选仍用0.1时的整图结果</summary><img loading="lazy" src="{link(ANCHOR/"historical"/rid/"comparison.jpg")}" alt="阈值0.1候选整图"></details><p><a href="{link(Path(row["source"]))}">原尺寸原图</a> · <a href="{link(Path(row["baseline_repair"]))}">原方案修复原图</a> · <a href="{link(CAL/"historical"/rid/"repair.png")}">候选0.04修复原图</a></p></article>'
        (excluded if rid in EXCLUDED else cards).append(card)
        checks.append(dict(id=rid,size=list(a.shape),outside_mask_changed=0,source_hash_verified=True,candidate_hash_verified=True))
    metric_rows=[]
    for label,key in [('原检测器0.1','baseline'),('保护候选0.04','candidate')]:
        rp='baseline' if key=='baseline' else selected
        metric_rows.append(f'<tr><td>{label}</td><td>{pct(confirm[key]["linear_recall"])}</td><td>{pct(confirm[key]["fpr"])}</td><td>{pct(confirm["repair"][rp]["normal_changed_rate"])}</td></tr>')
    nav=' · '.join(f'<a href="#{rid}">{rid}</a>' for rid in NOTES)
    content=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>正常结构保护：训练与完整修复对照</title><style>
body{{margin:0;background:#f3f2ed;color:#263932;font:17px/1.75 system-ui}}main{{max-width:1800px;margin:auto;padding:24px}}header,section,article{{background:white;padding:24px;margin:22px 0;border-radius:10px}}img{{width:100%;height:auto}}a{{color:#156347}}details{{margin:12px 0}}summary{{cursor:pointer;font-weight:600}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #ddd}}.status{{border-left:6px solid #ac6729}}.tablewrap{{overflow:auto}}nav{{position:sticky;top:0;background:#edf1e9;padding:10px;z-index:1}}:target{{outline:3px solid #799789}}p{{max-width:1150px}}
</style></head><body><main><header class="status"><h1>正常结构保护：本轮尚未达到双重目标</h1><p><b>完成两轮补训练、阈值核对和60张历史照片的完整修复；维持原默认方案。</b>保护候选在16张确认照片上将正常区域实际改动减少约26%，但线状破损检出相对下降约14%，未达到保留95%原检出能力的门槛。</p><p>展示顺序：原图 → 原检测器0.1 + A → 保护候选0.04 + 同一个A。没有手工修改推理掩膜，没有叠加温和增强。候选0.04是失败后的校准诊断，不是通过验收的新默认。</p></header>
<nav>{nav}</nav><section><h2>做了什么，以及为什么没替换</h2><p>训练池共145张来源照片：97张真实标注照片、35张既有正常样本、13张新增结构样本。裁切和合成版本不当作独立照片计数；另有8张新增结构开发照片。两轮各600步，均从原权重开始，只训练原检测器解码部分，保持架构和A不变。训练中的原模型只用于约束，推理仍是单检测器。</p><p>第一轮增加正常结构监督，同时训练破损去除，结果正常误检反而增加，淘汰。第二轮只纠正有标签支持的误检并约束原划痕响应；固定0.1时保护更强，但真实破损检出损失过多。随后对新旧模型各检查13个阈值，校准到0.04仅在开发组接近原检出，确认组仍退步。</p><p>预设结构误检减少20%的门槛没有降低：校准候选在开发结构区只减少约9%。字迹、铆钉等关键误伤仍在。因此本轮不是一次成功升级。</p></section>
<section><h2>16张确认照片：实际改动与检出一起看</h2><div class="tablewrap"><table><thead><tr><th>方案</th><th>线状破损像素检出率</th><th>正常像素误检率</th><th>正常区域实际改动率</th></tr></thead><tbody>{''.join(metric_rows)}</tbody></table></div><p>线状破损包括划痕、毛发、折痕、裂痕标注；以上按全体像素汇总，大图和宽标注影响较大。绝对检出率很低，不能把“保留原检出比例”理解成已修好大部分破损。确认照片不参与本轮训练，但以前看过，不能称为全新盲测。真实照片没有干净修复真值，检出率不等于修复成功率。</p><p>另32个合成划痕配对样本：破损区均方误差 {pair['metrics']['baseline']['damage_mse']:.1f} → {pair['metrics'][selected]['damage_mse']:.1f}，正常区平均绝对误差 {pair['metrics']['baseline']['normal_mae']:.3f} → {pair['metrics'][selected]['normal_mae']:.3f}。合成划痕修补没有明显退步，但这没能预测真实照片的退步，正常区误差也略升。</p><p><a href="decision.json">最终判断与限制</a> · <a href="{link(ANCHOR/'calibration/results.json')}">新旧模型13阈值结果</a> · <a href="{link(CAL/'confirmation.json')}">确认指标</a> · <a href="{link(FIRST/'data_manifest.json')}">训练来源记录</a></p></section>
<section><h2>完整照片对照</h2><p>以下53张为主展示；另外7张用户此前排除风格放在末尾折叠区。0.1候选已做60图缩略整图筛查，8图有细节复核；0.04候选重点复核相同细节及部分整图，没有把60张都宣称为逐像素人工验收。点图片可放大，每例提供原尺寸文件。</p></section>{''.join(cards)}<details><summary>展开7张已排除风格，仅作失败记录</summary>{''.join(excluded)}</details></main></body></html>'''
    (OUT/'index.html').write_text(content,encoding='utf-8')
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.paths=[]
        def handle_starttag(self,tag,attrs):
            self.paths.extend(v for k,v in attrs if k in ('src','href') and not v.startswith('#'))
    parser=Links();parser.feed(content)
    missing=[path for path in parser.paths if not (OUT/path).is_file()];assert not missing,missing
    for path in {path for path in parser.paths if path.endswith(('.jpg','.png'))}:
        with Image.open(OUT/path) as im:im.verify()
    write(OUT/'verification.json',dict(photos=60,main_photos=53,excluded=7,broken_links=missing,checked_links=len(parser.paths),image_decode_passed=True,
        default_config_sha256=sha(CONFIG),A_sha256=sha(HEAD),baseline_checkpoint_sha256=sha(basecfg['checkpoint']),default_unchanged=True,records=checks))
    focuspath=ROOT/'docs/restoration_current_focus.json';focus=read(focuspath)
    focus.update(date='2026-11-04',user_direction='优先解决正常结构误伤，同时守住划痕去除效果；保持现有模型方法。',
        priorities=['减少字迹、铆钉、建筑细线、树枝、手脸等正常结构误伤','保留原有真实划痕检出和实际去除效果','温和增强保持可选'],
        latest_structure_protection_trial=dict(status='not_promoted',report=str(OUT/'index.html'),decision=str(OUT/'decision.json'),default_changed=False))
    write(focuspath,focus)
    print('REPORT_READY',str(OUT/'index.html'),'verified_links',len(parser.paths),flush=True)

if __name__=='__main__':main()
