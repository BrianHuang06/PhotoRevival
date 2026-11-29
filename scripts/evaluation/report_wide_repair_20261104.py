"""Whole-image comparisons and candid preservation/repair trade-off report."""
from pathlib import Path
import sys,collections,html
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from photo_revival.wide_repair_research import OUT,PREV,BAL,read,write
STYLE='body{font:17px/1.7 system-ui;background:#f5f3ed;color:#24332e;margin:24px}article{background:white;padding:18px;margin:24px 0}img{width:100%;height:auto}table{border-collapse:collapse;background:white}td,th{padding:8px 14px;text-align:left}.table{overflow:auto}a{color:#176954}summary{cursor:pointer}'
def page(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+STYLE+'</style>'+body+'</html>'
def main():
    p=read(OUT/'protocol.json');s=read(OUT/'selection.json');arm=s['selected'];pp=read(PREV/'protocol.json');review=read(OUT/'visual_review.json')
    totals=collections.defaultdict(collections.Counter);wins=collections.Counter();count=0
    for f in (OUT/'validation').glob('*/recent/record.json'):
        r=read(f);rid=r['id'];totals['new'].update(r['normal_metrics']);totals['balance'].update(read(BAL/'validation'/rid/'recent/record.json')['normal_metrics']);old=read(PREV/'validation'/rid/'recent/record.json')
        for name,key in [('A','A'),('previous','adapted')]:totals[name].update(old['labelled_normal'][key])
        for name,v in [('balance',read(BAL/'validation'/rid/'recent/record.json')['normal_metrics']),('previous',old['labelled_normal']['adapted'])]:wins[name]+=int(r['normal_metrics']['normal_absolute_error']<v['normal_absolute_error'])
        count+=1
    assert count==33
    normal={name:v['normal_absolute_error']/max(v['normal_pixels'],1) for name,v in totals.items()}
    o=s['groups']['all']['original'];w=s['groups']['all']['wide']
    summary=dict(selected=arm,passed_selection=s['passed'],real_normal_mae=normal,normal_reduction_vs_A=1-normal['new']/normal['A'],previous_preservation_gain_retained=(normal['A']-normal['new'])/(normal['A']-normal['previous']),
        original_damage_improvement_vs_balance=1-o[arm]['damage_mse']/o['balance']['damage_mse'],wide_core_improvement_vs_balance=1-w[arm]['core_mse']/w['balance']['core_mse'],selected_wide_core_improvement_vs_balance=1-w[arm]['selected_core_mse']/w['balance']['selected_core_mse'],wide_core_coverage=w[arm]['core_coverage'],
        lower_real_normal_error_photos=dict(wins),visually_reviewed=len(review['cases']),default_changed=False)
    write(OUT/'summary.json',summary)
    nav='<p><a href="reviewed.html">结论与重点整图</a> · <a href="index.html">36张历史照片</a> · <a href="validation.html">33张标注照片</a></p>'
    for split,rows in [('images',pp['comparison']),('validation',pp['validation'])]:
        cards=[]
        for r in rows:
            rid=r['id'] if split=='images' else r['review_id'];body=''
            for label in (['recent','retained'] if split=='images' else ['recent']):
                rel=f'{split}/{rid}/{label}'
                body+=f'<h3>{"近期定向" if label=="recent" else "当前保留"}检测器0.1 · 同一自动遮罩</h3><a href="{rel}/comparison.jpg"><img src="{rel}/comparison.jpg" loading="lazy"></a><details><summary>加入A、纯预训练LaMa对照</summary><img src="{rel}/baselines.jpg" loading="lazy"></details><a href="{rel}/trained.png">本轮原尺寸修复图</a>'
            cards.append(f'<article><h2>{rid}</h2>'+body+'</article>')
        (OUT/('index.html' if split=='images' else 'validation.html')).write_text(page('无Telea粗划痕训练整图对照','<h1>无Telea粗划痕训练：整图对照</h1>'+nav+'<p>原图 / 上一轮少涂抹 / 上一轮平衡方案 / 本轮无Telea训练。固定自动检测遮罩，关闭温和增强。并非所有照片都改善。</p>'+''.join(cards)),encoding='utf-8')
    table=''
    candidates=[(name,{'preserve':'本轮保守档','repair':'本轮加强档','gate':'融合控制修正档'}.get(name,name)) for name in p['arms']]
    for name,label in [('A','现有A'),('previous','上一轮少涂抹'),('balance','上一轮平衡方案')]+candidates:
        label+='（选中）' if name==arm else '';a=o[name];b=w[name]
        table+=f'<tr><td>{label}</td><td>{a["damage_mse"]:.1f}</td><td>{a["normal_mae"]:.4f}</td><td>{b["core_mse"]:.1f}</td><td>{b["selected_core_mse"]:.1f}</td></tr>'
    realtable=''.join(f'<tr><td>{label}</td><td>{normal[name]:.4f}</td><td>{1-normal[name]/normal["A"]:.1%}</td></tr>' for name,label in [('A','现有A'),('previous','上一轮少涂抹'),('balance','上一轮平衡'),('new','本轮选中')])
    phases=''
    for phase,label in [('selection','选择：4来源'),('confirmation','复核：4来源')]:
        g=s['groups'][phase];a=g['original'];b=g['wide'];phases+=f'<tr><td>{label}</td><td>{a[arm]["damage_mse"]/a["balance"]["damage_mse"]-1:+.1%}</td><td>{b[arm]["core_mse"]/b["balance"]["core_mse"]-1:+.1%}</td><td>{a[arm]["normal_mae"]:.4f}</td></tr>'
    description=p.get('report_training','两档各训练1200步。基于上一轮保真LaMa，微调解码部分及加入遮罩深度输入的保真融合部分；新分支没有Telea输入、目标、教师、损失或推理调用。A和上一轮平衡方案仅作为对照。')
    followup='<p><strong>这是诊断后的追加训练，复用了第一阶段已检查的8个开发来源，不是新盲测。</strong>表中的选择/复核只沿用原分组。<a href="../wide_repair_20261104/reviewed.html">第一阶段失败对照</a></p>' if 'report_training' in p else ''
    body=f'''<h1>不依赖Telea的粗划痕修补训练</h1>{nav}
<p><strong>{html.escape(review['decision'])}</strong></p><p>{html.escape(review['conclusion'])}</p>
<p>{html.escape(description)}</p>{followup}
<p>新增188个粗白痕/暗痕合成训练对，共1087个训练样本；开发检查为原112对＋新增38个粗痕对，共150对，来自与本轮训练分离的8个来源。它们不是150张独立新照片，也不是未曾检查过的盲测来源。损伤中心标签只用于训练监督及评价，推理完全采用自动检测。</p>
<h2>配对检查：误差越低越好</h2><div class="table"><table><tr><th>方案</th><th>原112对破损MSE</th><th>原112对正常MAE</th><th>新增38对全部粗痕中心MSE</th><th>新增38对已检出中心MSE</th></tr>{table}</table></div>
<p>按有效像素汇总，0–255尺度。粗痕中心定义为真实损伤内距边界至少4像素；全部中心包括漏检。中心自动覆盖率为{w[arm]['core_coverage']:.1%}，未覆盖部分原样保留，不能把它们排除后宣称整条划痕已修好。</p>
<h2>来源分开报告</h2><div class="table"><table><tr><th>用途</th><th>原破损误差相对上一轮平衡</th><th>粗痕中心误差相对上一轮平衡</th><th>正常MAE</th></tr>{phases}</table></div>
<p>选中{arm}档，预设选择门槛：{'全部通过' if s['passed'] else '未全部通过，仅为探索候选'}。规则要求保留至少70%的原正常区域改善收益、原破损误差不超过上一轮平衡的103%、粗痕中心误差至少降低5%、各划痕/缺损类别不超过上一轮平衡的110%。通过者按保真60%、原去损20%、粗痕中心20%的归一化评分选择；复核来源不参与改选，历史照片在选择后才运行。</p>
<h2>33张真实标注照片：正常区域误改</h2><div class="table"><table><tr><th>方案</th><th>正常MAE</th><th>相对A减少</th></tr>{realtable}</table></div>
<p>真实破损没有干净目标，这张表只评价正常区域被改动的程度，不能替代修复效果或身份细节检查。总体正常误改降低不意味着每张照片或每个部位都改善。</p>
<p>已完成69张照片、105组自动遮罩的原尺寸修复。下面人工核看{len(review['cases'])}张重点整图，其余提供完整图库；没有声称逐张完成视觉判断。未改动当前默认方案。</p>'''
    for rid,note in review['cases'].items():
        rel=f'images/{rid}/recent';body+=f'<article><h2>{rid}</h2><p>{html.escape(note)}</p><a href="{rel}/short.jpg"><img src="{rel}/short.jpg" loading="lazy"></a><details><summary>加入上一轮少涂抹对照</summary><img src="{rel}/comparison.jpg" loading="lazy"></details></article>'
    if (OUT/'coverage_probe.json').exists():
        probe=read(OUT/'coverage_probe.json')['summary']
        body+=f'''<h2>原因检查：仅限38个合成样本的完整遮罩诊断</h2><p>将已知合成破损与自动遮罩取并集，检测分数保持不变。此时训练后的修补网络直接输出，粗痕中心MSE为{probe['trained_decoder_complete']['core_mse']:.1f}；经过保真融合后却变为{probe['trained_complete']['core_mse']:.1f}。同一完整遮罩下预训练LaMa为{probe['pretrained_complete']['core_mse']:.1f}。这支持保真融合重新混入原始破损是一个关键限制。</p><p>这些结果使用合成破损真值补全遮罩，只是诊断，绝不是自动检测完整流程成绩；没有修改任何真实照片遮罩，也没有用该结果改选第一阶段候选。</p>'''
    (OUT/'reviewed.html').write_text(page('粗划痕无Telea训练结论',body),encoding='utf-8')
    write(OUT/'decision.json',dict(selected=arm,passed_selection=s['passed'],decision=review['decision'],conclusion=review['conclusion'],default_changed=False,summary=summary))
    write(OUT/'completion.json',dict(arms=len(p['arms']),steps_per_arm=1200,train_pairs=1087,development_pairs=150,source_count=8,photos=69,mask_cases=105,visually_reviewed=len(review['cases']),verification='pending',default_changed=False))
    print(summary,flush=True)
if __name__=='__main__':main()
