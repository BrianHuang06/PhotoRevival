"""Record the user's preference-weighted choice, including unmet repair guards."""
from pathlib import Path
import sys,collections,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from photo_revival.repair_balance_research import OUT,PREV,read,write
from scripts.evaluation.evaluate_repair_balance_20261104 import aggregate
NOTES={
 'D021':'合影：与上一轮相比，细痕和少量斑点进一步减弱，整图变化较小；大部分衣服与手部保真收益还在。手部局部仍有柔化，右侧裂痕并未完整修复。',
 'D070':'吸烟女性：蝴蝶结、香烟和领口大体保持上一轮的保留效果，右侧部分残痕进一步减弱；仍有细线残留和局部轻微改动，不能称完全修好。',
 'D038':'建筑白色缺损与暗划痕：用户确认所指黑色细线也是需要去除的破损，其减弱应计为修复收益，不应计为正常结构误改。天空上方部分白带与暗划痕比上一轮减弱，但左侧宽白带及部分暗痕仍明显；主要问题是修复不完整。周围纹理是否被涂抹需单独判断。',
 'D072':'双人肖像：主要面部结构仍比A完整，部分折痕略减弱；顶部边缘重新出现少量填补块。继续保留脸部和边框退步作为限制。',
 'D071':'男孩：白线仍有残留，眉眼处没有恢复为可信的原始细节。右下衣袖/背景比上一轮出现更明显填补与柔化，是本轮需要警惕的局部退步。',
 'D005':'格纹衣服肖像：大部分衣纹及手部仍保持上一轮外观，没有恢复A原有的大块涂抹；仍有大量细划痕，整体去损改善有限。',
}
STYLE='body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;margin:24px 0;padding:18px}img{width:100%;height:auto}a{color:#176954}td,th{padding:8px 18px;text-align:left}table{background:white;border-collapse:collapse}.table{overflow:auto}summary{cursor:pointer}'
def page(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+STYLE+'</style>'+body+'</html>'
def main():
    p=read(OUT/'protocol.json');s=read(OUT/'selection.json');previous=read(PREV/'protocol.json');chosen=s['selected'];totals=collections.defaultdict(collections.Counter);wins=collections.Counter()
    for f in (OUT/'validation').glob('*/recent/record.json'):
        r=read(f);old=read(PREV/'validation'/r['id']/'recent/record.json')
        totals['selected'].update(r['normal_metrics'])
        for name,v in old['labelled_normal'].items():totals[name].update(v)
        for name in ['A','adapted']:
            wins[name]+=int(r['normal_metrics']['normal_absolute_error']<old['labelled_normal'][name]['normal_absolute_error'])
    real={name:dict(normal_mae=v['normal_absolute_error']/max(v['normal_pixels'],1),selected_normal_mae=v['selected_normal_absolute_error']/max(v['selected_normal_pixels'],1),normal_change_gt8=v['normal_change_gt8']/max(v['normal_pixels'],1)) for name,v in totals.items()}
    assert sum(1 for f in (OUT/'validation').glob('*/recent/record.json'))==33
    retained_gain=(real['A']['normal_mae']-real['selected']['normal_mae'])/(real['A']['normal_mae']-real['adapted']['normal_mae'])
    overall=s['all_sources'];damage_gain=1-overall[chosen]['damage_mse']/overall['previous']['damage_mse'];damage_vs_A=overall[chosen]['damage_mse']/overall['A']['damage_mse']-1
    paired_gain=(overall['A']['normal_mae']-overall[chosen]['normal_mae'])/(overall['A']['normal_mae']-overall['previous']['normal_mae'])
    write(OUT/'summary.json',dict(selected=chosen,real_normal=real,real_normal_improvement_vs_A=1-real['selected']['normal_mae']/real['A']['normal_mae'],real_preservation_gain_retained=retained_gain,paired_damage_improvement_vs_previous=damage_gain,paired_damage_error_vs_A=damage_vs_A,paired_preservation_gain_retained=paired_gain,real_lower_normal_error_photos=dict(wins)))
    parts={}
    for split,rows in [('images',previous['comparison']),('validation',previous['validation'])]:
        cards=[]
        for r in rows:
            rid=r['id'] if split=='images' else r['review_id'];body=''
            for label in (['recent','retained'] if split=='images' else ['recent']):
                rel=f'{split}/{rid}/{label}'
                body+=f'<h3>{"近期定向" if label=="recent" else "当前保留"}检测器0.1 · 相同自动遮罩</h3><a href="{rel}/comparison.jpg"><img src="{rel}/comparison.jpg" loading="lazy"></a><details><summary>加入A对照</summary><img src="{rel}/all.jpg" loading="lazy"></details><a href="{rel}/balanced.png">本轮原尺寸修复图</a>'
            cards.append(f'<article><h2>{rid}</h2>'+body+'</article>')
        parts[split]=cards
        nav='<p><a href="reviewed.html">结论与取舍</a> · <a href="index.html">36张历史照片</a> · <a href="validation.html">33张标注验证照片</a></p>'
        (OUT/('index.html' if split=='images' else 'validation.html')).write_text(page('减少涂抹与去损平衡', '<h1>完整照片对照</h1>'+nav+'<p>每张图固定同一自动遮罩，关闭温和增强。原图 / 上一轮保真模型 / 本轮选中的修复加强候选。不是每张都更好，边框、衣袖与弱划痕仍有问题。</p>'+''.join(cards)),encoding='utf-8')
    table=''
    for name,label in [('A','现有A'),('previous','上一轮保真'),('balanced','本轮偏保守'),('recovery','本轮修复加强（选中）')]:
        v=overall[name];table+=f'<tr><td>{label}</td><td>{v["damage_mse"]:.1f}</td><td>{v["normal_mae"]:.4f}</td></tr>'
    selected_table=''
    for phase,key in [('用于选择的4来源','selection'),('选择后复核的4来源','confirmation')]:
        v=s[key];selected_table+=f'<tr><td>{phase}</td><td>{v[chosen]["damage_mse"]/v["A"]["damage_mse"]-1:+.1%}</td><td>{v[chosen]["normal_mae"]:.4f}</td></tr>'
    rr=''.join(f'<tr><td>{label}</td><td>{real[name]["normal_mae"]:.4f}</td><td>{1-real[name]["normal_mae"]/real["A"]["normal_mae"]:.1%}</td></tr>' for name,label in [('A','A'),('adapted','上一轮保真'),('selected','本轮选中')])
    reviewed=[]
    for rid,note in NOTES.items():
        rel=f'images/{rid}/recent';reviewed.append(f'<article><h2>{rid}</h2><p>{html.escape(note)}</p><a href="{rel}/comparison.jpg"><img src="{rel}/comparison.jpg" loading="lazy"></a><details><summary>原图、A、上一轮、本轮</summary><img src="{rel}/all.jpg" loading="lazy"></details></article>')
    main=f'''<h1>保留少涂抹的大部分收益，补回一部分去痕能力</h1><p><a href="index.html">全部36张历史整图</a> · <a href="validation.html">全部33张标注验证图</a></p>
<p><strong>本轮取舍：优先保留“修复加强”这一档作为后续主候选。</strong>它不是最大修复力度的盲目替换，而是在两档都保住正常区域约束的情况下，选择去损误差更低的一档。它尚未完全通过预先设定的修复门槛，产品默认方案未替换。</p>
<p>33张真实标注照片中，正常区域误改幅度仍比A低{1-real['selected']['normal_mae']/real['A']['normal_mae']:.1%}，保留了上一轮这项收益的{retained_gain:.1%}。112个配对样本中，破损误差比上一轮低{damage_gain:.1%}，但仍比A高{damage_vs_A:.1%}。这两类检查来自不同数据，不能合成一个照片成功率。</p>
<p>本轮增加188个白色缺损合成对，共899个训练样本；不是899张新真实照片。冻结上一轮LaMa保真模型，新增可学习的局部填补融合部分，以Telea为确定性候选，同时约束正常区域保持接近上一轮。两档均1200步、相同数据和随机顺序，仅改变破损监督强度；不是又一次全量LaMa微调。</p>
<h2>配对检查：8个来源、112个样本，固定近期检测器0.1</h2><div class="table"><table><tr><th>方案</th><th>破损区MSE ↓</th><th>正常区MAE ↓</th></tr>{table}</table></div>
<p>按有效像素汇总，0–255尺度。包括未检出的破损；没有只统计已选中的位置。来源与训练分离，但这些开发来源此前已被检查过，不是新盲测。</p>
<h2>选择与复核分开报告</h2><div class="table"><table><tr><th>来源用途</th><th>本轮破损误差相对A</th><th>本轮正常区MAE</th></tr>{selected_table}</table></div>
<p>预先要求：保留至少65%的减少误改收益、总体破损误差不超过A的110%、各划痕/缺损类别不超过A的115%；合格候选按保真60%、去损40%的归一化评分选择。两档均通过正常区域约束，但选择来源上的划痕和总体去损未达标，因此这次是<strong>未完全达标的探索候选</strong>。其余4个来源用于复核，没有据其结果更换候选。</p>
<h2>33张真实标注照片：正常区域误改</h2><div class="table"><table><tr><th>方案</th><th>正常区MAE ↓</th><th>相对A减少</th></tr>{rr}</table></div>
<p>这里没有真实破损的干净目标，不能据正常区指标推断修复成功。配对样本中，本轮保留上一轮减少误改收益的{paired_gain:.1%}；在真实标注正常区上为{retained_gain:.1%}，口径不同。</p>
<p>全部69张照片、105组固定自动遮罩已完成原尺寸修复。人工核看以下6张重点整图；其余均可在图库查看，未逐张人工定性。比较中使用原有遮罩，没有人工补画；未进入遮罩的大片白色缺损仍不可能靠这一分支消除。</p>'''
    (OUT/'reviewed.html').write_text(page('本轮修复取舍',main+''.join(reviewed)),encoding='utf-8')
    write(OUT/'visual_review.json',dict(status='6 historical full-photo previous-versus-selected comparisons inspected',cases=NOTES,not_all_outputs_visually_inspected=True))
    write(OUT/'decision.json',dict(selected=chosen,status='preferred_research_candidate_not_all_gates_passed',default_changed=False,
        user_preference='Smear reduction slightly higher priority, but no large sacrifice of damage removal',
        rationale='Selected stronger repair arm among candidates satisfying normal guard; lower normalized60/40 score. Both arms fail full scratch-removal guards. Retain selected as next research candidate, not production replacement.',
        paired_damage_improvement_vs_previous=damage_gain,paired_error_vs_A=damage_vs_A,real_preservation_gain_retained=retained_gain,
        regressions=['D071 sleeve/background fill increased','D072 top-border blocks increased'],
        user_corrections={'D038':'User confirms the indicated black thin line is damage to remove. Its attenuation is a repair benefit, not a normal-structure regression. Remaining white and dark damage is still incomplete.'},
        next_focus='Reduce local-fill damage to normal boundaries while improving weak scratch removal; separate detector omissions from restoration limitations.'))
    write(OUT/'completion.json',dict(training_steps_per_arm=1200,arms=2,historical=36,validation=33,mask_cases=105,selected=chosen,default_changed=False,verification='pending'))
    print('REPORT COMPLETE',dict(selected=chosen,damage_gain=damage_gain,damage_vs_A=damage_vs_A,real_gain_retained=retained_gain,normal_mae=real),flush=True)
if __name__=='__main__':main()
