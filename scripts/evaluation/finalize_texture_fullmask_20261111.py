"""Deliver exact complete-mask diagnosis with explicit oracle-mask boundaries."""
from pathlib import Path
import html,zipfile
from PIL import Image,ImageDraw
from scripts.evaluation.diagnose_texture_fullmask_exact_20261111 import ROOT,OUT,AUTO,DATA
from photo_revival.training.supervision_lora_trainer import read,write,sha

def assets(r):
    return dict(target=Path(r['target']),input=Path(r['input']),automatic=AUTO/'cases'/r['id']/'restored.png',
                full=OUT/'cases'/r['id']/'restored.png',mask=Path(r['alpha_support']))

def gallery(rows,summary_text,portable=False):
    cards=[]
    for r in rows:
        aa=assets(r);figures=[]
        def url(key):return f'cases/{r["id"]}/{key}.png' if portable else aa[key].as_uri()
        for key,label in [('target','近干净参考'),('input','合成破损输入'),('automatic','自动选区修复'),('full','精确完整掩膜修复')]:
            u=url(key);figures.append(f'<figure><a href="{u}"><img loading="lazy" src="{u}"></a><figcaption>{label}</figcaption></figure>')
        cards.append('<article><h3>'+html.escape(r['id'])+'</h3><div>'+''.join(figures)+'</div><p><a href="'+url('mask')+'">查看本次完整掩膜（白色为修复区域）</a></p></article>')
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>精确完整掩膜修复诊断</title><style>body{font:16px/1.7 sans-serif;margin:24px;background:#f6f7f9;color:#25323b}header,article{background:white;padding:20px;margin:20px 0;border:1px solid #ddd}article div{display:flex;gap:8px}figure{flex:1;margin:0;min-width:0}img{width:100%}a{color:#165caf}.decision{padding:16px;background:#fff1df}@media(max-width:700px){article div{display:grid;grid-template-columns:1fr 1fr}}</style><header><h1>不受检测器漏检影响：完整掩膜诊断</h1><p class="decision">'+summary_text+'</p><p>87张破损图重新推理；29张原样图直接保留。精确使用合成时的alpha支持区域，覆盖100%破损、不外扩。原版SDXL＋当前1024 LoRA，强度0.95、28实际步、CFG7.5、种子42。只改变掩膜。</p><p>这是已知合成区域的诊断，不是检测器成果。掩膜外零变化由写回规则保证，不能当作模型学会保护正常内容的证据。先前4像素外扩试跑已单独保留，未混入本页结果。</p><p><a href="metrics_summary.json">指标</a> · <a href="visual_review.json">视觉复查</a> · <a href="mask_amendment.json">掩膜修订记录</a></p></header>'+''.join(cards)+'</html>'

def main():
    assert read(OUT/'execution.json')['status']=='computed_visual_review_pending'
    v=read(OUT/'verification.json');assert v['passed'] and v['diffusion_inferences']==87 and v['outputs']==116
    m=read(OUT/'metrics_summary.json');rows=read(DATA/'validation.json');review=read(OUT/'visual_review.json')
    assert review['numerical_evaluation_pending'] is False
    di=m['comparisons']['input']['all_damage_mse'];da=m['comparisons']['automatic']['all_damage_mse']
    conclusion=(f"87张破损输入已完成精确完整掩膜修复。全部破损MSE相对输入变化{di['percent_change']:+.2f}%，"
        f"相对自动选区结果变化{da['percent_change']:+.2f}%。抽查仍有明显斑块、颗粒和内容改写；当前LoRA及这组推理参数不能稳定修好这批纹理破损，失败不能只归因于检测器漏检。")
    table='| 指标（越低越好） | 输入 | 自动选区 | 精确完整掩膜 |\n|---|---:|---:|---:|\n'
    for key,label in [('all_damage_mse','全部破损MSE'),('all_normal_mae','全部正常MAE')]:
        table+='| '+label+' | '+' | '.join(f"{m['means'][a][key]:.4f}" for a in ['input','automatic','full'])+' |\n'
    table+='\n| 纹理类型 | 输入破损MSE | 自动选区 | 完整掩膜 | 完整掩膜相对输入 |\n|---|---:|---:|---:|---:|\n'
    for kind,label in [('fine_texture','细纹理'),('surface_wear','表面磨损'),('edge_wear','边缘磨损')]:
        values=[m['per_kind'][kind][a]['all_damage_mse'] for a in ['input','automatic','full']]
        table+='| '+label+' | '+' | '.join(f'{x:.4f}' for x in values)+f' | {(values[2]/values[0]-1)*100:+.2f}% |\n'
    lo,hi=di['paired_source_bootstrap95']
    report='# 原素材破损：精确完整掩膜能力诊断\n\n'+conclusion+'\n\n'+table
    report+=f"\n按29个来源等权汇总；完整掩膜相对输入的MSE均值差{di['difference']:+.4f}，来源配对bootstrap95%区间[{lo:.4f}, {hi:.4f}]，{di['improved_sources']}/29来源的均值改善。RGB范围0–255；这不是修复成功率。\n\n"
    cases=read(OUT/'case_metrics.json');inputs={r['id']:r for r in cases['input']}
    improved=sum(r['metrics']['all_damage_mse']<inputs[r['id']]['metrics']['all_damage_mse'] for r in cases['full'] if r['kind']!='identity')
    report+=f'按单个破损案例计，{improved}/87例MSE比输入降低；其余未降低。另抽查了MSE差值最优及最差例图，最优例仍有平滑色块和细节丢失，不能把这些计数当作成功率。\n\n'
    report+='用户要求先用合成破损的完整掩膜修复，以排除检测器漏检。本轮保持相同116组输入、SDXL底模、最终1024 LoRA权重、分辨率、精度和推理参数，仅改修复掩膜。87张有破损图新推理；29张原样图的真实破损掩膜为空，因此直接返回输入，不计为29次模型修复。自动选区对照复用上一轮的同输入输出，逐文件哈希固定。未训练、未改检测器、未替换生产。\n\n'
    report+='主测试掩膜等于合成时alpha>0的精确区域，逐例核验覆盖100%alpha支持及100%有效破损。完整区域面积中位16.73%，没有外扩。模型内部仍按其原有方式处理掩膜；这不是证明任何掩膜表示或任何强度下都无法修复。结论仅适用于当前权重、原素材合成分布与这组固定参数。\n\n'
    report+='开始时沿用数据包的4像素外扩完整掩膜，发现散点膨胀使选区中位面积从16.73%升到67.38%，纳入大量正常内容。首批机器图生成了不存在的人物和新机器结构。该轮在17份已保存记录后停止，原始代码、协议和输出保留于`artifacts/evaluations/texture_fullmask1024_20261111`。随后创建独立精确掩膜脚本／协议重跑全量；不混用两种选区结果，详见`mask_amendment.json`。\n\n'
    report+='本轮输入、自动修复、完整掩膜修复的指标均重新计算在相同区域。主要比较全部有效破损MSE；其区域与上一轮相同。`normal_mae`在机器可读结果中特指统一4像素正常邻域，不能与上一轮“自动选中的正常区域MAE”直接比较。精确掩膜外像素严格保留，所以完整掩膜的正常误差为零是合成真值选区和写回规则的结果，不是学习到正常保护能力的证据。\n\n'
    report+='视觉抽查（非逐张全量人工审核）：\n\n'+'\n'.join('- '+k+'：'+note for k,note in review['cases'].items())+'\n\n'
    report+='全部116输出已核验尺寸、文件哈希、实际推理步数、掩膜外零改动，并从保存PNG重算指标。来源仍是开发数据，纹理可能与训练共享；不能称为新盲测。不能仅凭本轮结果把问题归因到某一训练环节，亦未自动开启新训练或额外参数搜索。\n\n'
    report+='[完整四列对照及掩膜](../artifacts/evaluations/texture_fullmask1024_exact_20261111/index.html) · [结果包](../artifacts/evaluations/texture_fullmask1024_exact_20261111/fullmask_results.zip) · [核验](../artifacts/evaluations/texture_fullmask1024_exact_20261111/verification.json)。\n'
    rp=ROOT/'docs/texture_fullmask1024_20261111.md';rp.write_text(report,encoding='utf-8')
    completion=dict(status='completed',outputs=116,diffusion_inferences=87,identity_passthrough=29,
        quality_accepted=False,normal_preservation_enforced_by_oracle_mask=True,production_changed=False,training=False,
        diagnostic_mask='Exact alpha support, no dilation',protocol_sha256=sha(OUT/'protocol.json'))
    write(OUT/'completion.json',completion)
    page=gallery(rows,conclusion);page=page.replace('</header>','<p><a href="fullmask_results.zip">下载全部输出与破损样本对照</a></p></header>',1)
    (OUT/'index.html').write_text(page,encoding='utf-8')
    with zipfile.ZipFile(OUT/'fullmask_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('index.html',gallery([r for r in rows if r['kind']!='identity'],conclusion,True))
        for r in rows:
            for key,path in assets(r).items():
                if r['kind']=='identity' and key!='full':continue
                z.write(path,f'cases/{r["id"]}/{key}.png')
        for name in ['protocol.json','metrics_summary.json','verification.json','coverage_verification.json','visual_review.json','mask_amendment.json','completion.json']:z.write(OUT/name,name)
        z.write(rp,'report.md')
    with zipfile.ZipFile(OUT/'fullmask_results.zip') as z:assert z.testzip() is None
    write(OUT/'delivery.json',dict(passed=True,archive_sha256=sha(OUT/'fullmask_results.zip'),gallery_sha256=sha(OUT/'index.html'),report_sha256=sha(rp)))
    state=read(ROOT/'docs/research_mainline.json');state['texture_fullmask_diagnosis'].update(status='completed',quality_accepted=False,outputs=116,inferences=87,report='docs/texture_fullmask1024_20261111.md',gallery='artifacts/evaluations/texture_fullmask1024_exact_20261111/index.html');write(ROOT/'docs/research_mainline.json',state)
    path=ROOT/'AGENTS.md';s=path.read_text(encoding='utf-8');s=s.replace('# Project training conventions\n\n',f"# Project training conventions\n\n- Full synthetic-mask diagnosis complete (2026-11-11): `docs/texture_fullmask1024_20261111.md`;87 exact-alpha full-mask inferences +29 identity passthrough, same1024 LoRA/settings as automatic run.100% damage coverage verified. All-damage MSE vs input{di['percent_change']:+.2f}%, vs automatic{da['percent_change']:+.2f}%; residual/artifact/content errors persist, quality not accepted. Normal pixels preserved mechanically by oracle writeback, not learned protection. Initial4px dilation run stopped after17 saved records (median mask inflated16.73% to67.38%); preserved separately, excluded from exact main result. No training, promotion or automatic extension.\n\n",1);path.write_text(s,encoding='utf-8')
    path=ROOT/'README.md';s=path.read_text(encoding='utf-8');s=s.replace('# 尘拂光回（PhotoRevival）\n\n','# 尘拂光回（PhotoRevival）\n\n**精确完整掩膜诊断完成：** '+conclusion+' [四列对照与掩膜](artifacts/evaluations/texture_fullmask1024_exact_20261111/index.html) · [报告](docs/texture_fullmask1024_20261111.md)。\n\n',1);path.write_text(s,encoding='utf-8')
    write(OUT/'execution.json',dict(status='completed',completed=116,inference_cases_completed=87,quality_accepted=False))
    write(OUT/'agent_handoff.json',dict(status='completed',remaining=[],report=str(rp)))
    print(conclusion)

if __name__=='__main__':main()
