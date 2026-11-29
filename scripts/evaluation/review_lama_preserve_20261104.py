"""Present full-photo anti-smear gains alongside damage-retention regressions."""
from pathlib import Path
import sys,html,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from photo_revival.lama_preserve_research import OUT,read,write

NOTES={
 'D021':'长裂痕合影：近期检测器0.1的同一遮罩下，新模型比A少了衣服、下边缘和手部的块状涂抹，长裂痕部分仍得到去除。与未微调LaMa相比，中央手部和衣服纹理更接近原图，但细裂痕/斑点也保留更多。保留检测器的较小遮罩下，右侧裂痕仍明显，没有被这轮训练解决。',
 'D070':'吸烟女性：近期检测器0.1下，蝴蝶结、香烟和领口比A保留更完整；相较未微调LaMa，发饰也有进一步保留。右侧裂痕仍有残留，不能称完整修好。保留检测器下的原有漏检与残痕同样还在。',
 'D071':'男孩：A在眉眼、头发和衣领处的大块填补显著减轻。但未微调LaMa本身已带来主要改善；微调后对衣领更保守，左侧竖向白线仍在。眉眼处是推断补全，不能确认恢复了原有细节。',
 'D072':'双人肖像：A的脸部、额头和肩部块状涂抹明显减轻。未微调LaMa会改变女性嘴眼和男性额头细节；微调后更接近原图，但额头、脸部和肩部折痕也残留更多。这张体现了保真与去痕之间的取舍。',
 'D005':'格纹衣服：A的右肩和边框填补伪影减轻，正常衣纹保留更好；未微调LaMa已经贡献了大部分改善。满幅细划痕仍很多，不能作为完整修复成功案例。',
 'D038':'建筑白色缺损：明确的去损能力不足案例。新模型保留了更多天空白色缺损，去除效果不如A；虽然少了边框和建筑的块状误改，但不能将这种保守直接算为整体修复改善。',
 'D033':'左侧磨损肖像：边框、衣服块状改动比A少，但大片磨损仍基本原样。修复器没有解决检测漏检，也没有完成大面积磨损恢复。',
}

def aggregate():
    rows=read(OUT/'development_results.json');grouped=collections.defaultdict(collections.Counter)
    for r in rows:
        for arm,v in r['arms'].items():grouped[(r['detector'],r['source'],arm)].update(v)
    per_source=[]
    for (det,source,arm),v in grouped.items():
        per_source.append(dict(detector=det,source=source,arm=arm,
            damage_mse=v['damage_squared_error']/max(v['damage_pixels'],1),
            normal_mae=v['normal_absolute_error']/max(v['normal_pixels'],1),
            edge_mae=v['edge_absolute_error']/max(v['edge_pixels'],1)))
    write(OUT/'development_source_summary.json',per_source)
    records=[]
    for f in (OUT/'validation').glob('*/recent/record.json'):
        r=read(f);records.append(r)
    assert len(records)==33
    sums=collections.defaultdict(collections.Counter)
    for r in records:
        for arm,v in r['labelled_normal'].items():sums[arm].update(v)
    normal={arm:dict(mae=v['normal_absolute_error']/max(v['normal_pixels'],1),
        selected_mae=v['selected_normal_absolute_error']/max(v['selected_normal_pixels'],1),
        changed_gt8_fraction=v['normal_change_gt8']/max(v['normal_pixels'],1),normal_pixels=v['normal_pixels']) for arm,v in sums.items()}
    wins={reference:sum(r['labelled_normal']['adapted']['normal_absolute_error']<r['labelled_normal'][reference]['normal_absolute_error'] for r in records) for reference in ['A','pretrained']}
    write(OUT/'real_normal_summary.json',dict(photos=33,scope='Original annotation class0 only; no ground truth for damaged pixels',arms=normal,adapted_lower_normal_error_photos=wins))
    return per_source,normal,wins

def main():
    p=read(OUT/'protocol.json');dev=read(OUT/'development_summary.json');source,normal,wins=aggregate()
    rows=''.join(f'<tr><td>{"当前保留" if r["detector"]==0 else "近期定向"}</td><td>{dict(input="不修复",telea="Telea",A="现有A",pretrained="未微调LaMa",adapted="保真微调")[r["arm"]]}</td><td>{r["damage_mse"]:.2f}</td><td>{r["normal_mae"]:.3f}</td><td>{r["edge_mae"]:.3f}</td></tr>' for r in dev)
    realrows=''.join(f'<tr><td>{dict(telea="Telea",A="现有A",pretrained="未微调LaMa",adapted="保真微调")[name]}</td><td>{v["mae"]:.3f}</td><td>{v["selected_mae"]:.2f}</td><td>{v["changed_gt8_fraction"]:.2%}</td></tr>' for name,v in normal.items())
    cards=[]
    for rid,note in NOTES.items():
        rel=f'images/{rid}/recent'
        cards.append(f'<article><h2>{rid}</h2><p>{html.escape(note)}</p><p>近期定向检测器0.1，修复方法共享同一自动遮罩；原图 / A / 新模型。</p><a href="{rel}/comparison.jpg"><img src="{rel}/comparison.jpg" loading="lazy"></a><details><summary>与未微调LaMa比较：本轮训练的增量效果</summary><a href="{rel}/adaptation.jpg"><img src="{rel}/adaptation.jpg" loading="lazy"></a></details><details><summary>当前保留检测器0.1下的对照</summary><img src="images/{rid}/retained/comparison.jpg" loading="lazy"></details></article>')
    valnote='AF005 户外人物与婴儿车：相同遮罩下，A在婴儿车、人物下方与照片边缘的大片涂抹减轻；右下巨大白色缺损仍未恢复。正常结构保留改善不能算作缺损补全成功。'
    cards.append('<article><h2>AF005 标注验证照片</h2><p>'+valnote+'</p><a href="validation/AF005/recent/comparison.jpg"><img src="validation/AF005/recent/comparison.jpg" loading="lazy"></a></article>')
    write(OUT/'visual_review.json',dict(status='7 historical and 1 labelled-validation full-photo cases inspected; pretrained comparison on five, retained-detector comparison on two',
        historical=NOTES,validation={'AF005':valnote},not_all_outputs_visually_inspected=True,
        scope=dict(A_vs_adapted=list(NOTES),pretrained_vs_adapted=['D021','D070','D071','D072','D005'],retained_detector=['D021','D070'])))
    write(OUT/'decision.json',dict(status='research_candidate_retained_not_default',default_changed=False,
        conclusion='Visible block smearing is reduced on several fixed-mask historical examples. Part of the gain comes from pretrained LaMa itself. On paired development samples with the recent detector, normal MAE falls about55% versus A but damage MSE increases about28%. Preservation adaptation has not achieved the joint repair goal.',
        regression_cases=['D038 sky white loss retained','D021 right crack remains under retained detector','D033 broad wear unresolved'],
        trained_steps=1200,training_pairs=711,development_pairs=112,development_sources=8,
        training_scope='Four pretrained LaMa decoder convolutions plus a learned original-image fusion path; frozen FFC backbone; VGG16 and gradient objectives. Not full LaMa adversarial training.',
        evaluation_scope='69 full photos; recent detector on all69, retained detector also on36; exact historical automatic masks replayed across all repair arms; no mild enhancement.',
        limitations=p['limitations'],next_direction='Preserve gains, but address white-loss and faint-crack retention with reliable paired data before considering promotion. Do not infer success from reduced changes alone.'))
    intro='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>修复保真训练：涂抹改善与残留</title><style>body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;margin:24px 0;padding:18px}img{width:100%;height:auto}a{color:#176954}td,th{padding:8px 18px;text-align:left}table{background:white;border-collapse:collapse}.table{overflow:auto}summary{cursor:pointer}</style><h1>块状涂抹有所改善，部分破损也留下更多</h1><p><a href="index.html">全部36张历史整图</a> · <a href="validation.html">全部33张标注验证图</a> · <a href="decision.json">结论记录</a></p><p>已完成1200步训练，更新预训练LaMa的部分解码层与新增保真融合层。原图直接参与融合，使用像素重建、正常细节保持、边缘和冻结VGG16感知约束。并非只训练后处理，也不是从头完整重训LaMa。</p><p>711个训练样本含合成划痕/磨损/缺损、审核正常区域与ARTeFACT真实正常区域；这些不是711张独立真实照片。后者只在原标签确认正常的位置监督，未知及真实破损区域不当作干净目标。8个来源的112个样本留出检查，来源与训练及历史对照做了近重复筛查，但仍不是新的独立盲测。</p><p>全部69张真实照片完成整图对照，共105组固定自动遮罩：近期定向检测器0.1用于69张，当前保留检测器0.1另用于36张。每组比较Telea、A、未微调LaMa和新模型，关闭温和增强。近期检测器属于研究候选，并非已替换的产品默认。</p><p>较明显的变化出现在合影手部、男孩眉眼、双人肖像和衣料边缘。对照也表明，预训练LaMa本身贡献了不少收益，不能全归因于1200步训练。保真微调进一步减少了部分正常细节改写，但建筑白色缺损去除不足，不能整体宣布胜出。</p><h2>有目标图的留出样本</h2><div class="table"><table><tr><th>固定检测器</th><th>修复方式</th><th>破损区MSE ↓</th><th>正常区MAE ↓</th><th>边缘误差 ↓</th></tr>'''+rows+'''</table></div><p>0–255像素尺度，按有效像素汇总。破损区包括自动检测漏掉的位置；不会只挑修复选中的像素。112个样本来自8个来源，不是112个独立来源；来源级结果另存 development_source_summary.json。合成破损结果不能代替真实照片的修复判断。</p><h2>33张真实标注照片：正常区域是否被误改</h2><div class="table"><table><tr><th>修复方式</th><th>全正常区MAE ↓</th><th>被选中正常区MAE ↓</th><th>正常区任一通道改动＞8</th></tr>'''+realrows+'''</table></div><p>这里只使用原标注的正常区域，不能据此衡量破损是否修好。少改动可能同时留下更多损伤，因此必须结合下面的整图与失败案例。</p><p>当前默认方案未替换。保留这轮候选和数据作为减少误修的方向，后续要重点补强白色缺损与弱裂痕去除，不能仅通过继续提高保守程度优化指标。</p><p>已核看下列7张重点历史整图；其余完整结果可在上方图库查看，未逐张人工定性。</p>'''
    pair={r['arm']:r for r in dev if r['detector']==1}
    normal_reduction=1-pair['adapted']['normal_mae']/pair['A']['normal_mae']
    damage_increase=pair['adapted']['damage_mse']/pair['A']['damage_mse']-1
    finding=f'<p><strong>配对检查的取舍很明确：</strong>近期检测器下，相对A，正常区域误差降低{normal_reduction:.1%}，但破损区域误差增加{damage_increase:.1%}。这轮减少涂抹的同时变得过于保守，尚未达到兼顾保真和去损的目标。尤其定向合成细线的残留增加，不能只展示正常区域的收益。</p>'
    intro=intro.replace('<h2>有目标图的留出样本</h2>',finding+'<h2>有目标图的留出样本</h2>')
    intro=intro.replace('已核看下列7张重点历史整图','已核看下列7张重点历史整图和1张标注验证整图')
    (OUT/'reviewed.html').write_text(intro+''.join(cards)+'</html>',encoding='utf-8')
    print('REVIEW WRITTEN',dict(normal=normal,wins=wins),flush=True)
if __name__=='__main__':main()
