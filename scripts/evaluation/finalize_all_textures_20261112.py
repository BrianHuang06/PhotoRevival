"""Delivery after computation and explicit visual review; never train or promote."""
from pathlib import Path
from collections import defaultdict,Counter
import json,html,zipfile
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from scripts.evaluation.evaluate_all_textures_20261112 import ROOT,OUT,DATA

def main():
    p=verify_protocol(OUT/'protocol.json');verify_protocol(OUT/'evaluation_protocol.json')
    assert read(OUT/'verification.json')['passed'] and read(OUT/'current_reproduction.json')['passed']
    review=read(OUT/'visual_review.json');assert review['completed']
    weights=Path(read(p['config'])['output_dir']);training=read(weights/'training_summary.json')
    assert training['passed'] and training['protocol_sha256']==sha(OUT/'protocol.json')
    logs=[json.loads(s) for s in (weights/'steps.jsonl').read_text().splitlines() if s.strip()];schedule=read(OUT/'schedule.json')
    assert len(logs)==len(schedule)==p['budget']['scheduled_samples']
    exposure=defaultdict(lambda:dict(primary_exposures=0,primary_loss_mass=0.0,epochs=set()))
    for l,s in zip(logs,schedule):
        assert l['id']==s['entry_id'] and l['epoch']==s['epoch'] and l['loss_weight']==s['loss_weight']
        if s['condition']=='full_coverage':
            assert l['repair_area']>0
            e=exposure[s['texture']];e['primary_exposures']+=1;e['primary_loss_mass']+=s['loss_weight'];e['epochs'].add(s['epoch'])
    assert len(exposure)==250 and all(e['epochs']=={1,2} for e in exposure.values())
    assert max(e['primary_loss_mass'] for e in exposure.values())-min(e['primary_loss_mass'] for e in exposure.values())<1e-6
    for e in exposure.values():e['epochs']=sorted(e['epochs'])
    write(OUT/'executed_material_coverage.json',dict(passed=True,materials=250,all_have_nonempty_repair_in_both_epochs=True,primary_weight_mass_equal=True,materials_detail=exposure))
    m=read(OUT/'metrics_summary.json');scores=read(OUT/'material_scorecard.json');rows=read(OUT/'evaluation_cases.json')
    m['visual_review_pending']=False;write(OUT/'metrics_summary.json',m)
    mm=m['material_macro_means'];delta_input=(mm['new']['visible_damage_mse']/mm['input']['visible_damage_mse']-1)*100;delta_old=(mm['new']['visible_damage_mse']/mm['current']['visible_damage_mse']-1)*100
    headline=f"全部250份素材均在两遍训练中获得非空修补监督。250项已知素材／新照片评测中，{m['material_numeric_pass_count']}/250项同时改善输入并不劣于旧模型；平均明显区域MSE相对输入{delta_input:+.2f}%，相对旧模型{delta_old:+.2f}%。"
    scoremap={s['id']:s for s in scores};cards=[]
    for r in rows:
        label=r['id'];s=scoremap.get(r['id'])
        if s:label+=f" · 相对输入{s['change_vs_input_pct']:+.1f}% · 相对旧模型{s['change_vs_current_pct']:+.1f}% · "+('数值通过' if s['numeric_pass'] else '待改进')
        assets=[('input',r['input'],'破损输入'),('current',str(OUT/'evaluation'/r['id']/'current.png'),'旧模型'),('new',str(OUT/'evaluation'/r['id']/'new.png'),'新模型')]
        if r['group']!='real':assets.insert(0,('target',r['target'],'近干净参考'))
        cards.append('<article data-failed="'+str(bool(s and not s['numeric_pass'])).lower()+'"><h3>'+html.escape(label)+'</h3><div>'+''.join('<figure><a href="'+Path(path).as_uri()+'"><img loading="lazy" src="'+Path(path).as_uri()+'"></a><figcaption>'+title+'</figcaption></figure>' for _,path,title in assets)+'</div><a href="'+Path(r['mask']).as_uri()+'">实际修复选区</a></article>')
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>全部素材重训与评测</title><style>body{font:16px/1.7 sans-serif;margin:24px;background:#f5f6f8}header,article{background:white;padding:16px;margin:16px 0}article div{display:flex}figure{flex:1;min-width:0;margin:4px}img{width:100%}@media(max-width:700px){article div{display:grid;grid-template-columns:1fr 1fr}}</style><header><h1>250份素材重训结果</h1><p>'+html.escape(headline)+'</p><p>'+html.escape(review['decision'])+'</p><p>已知素材迁移到新照片的开发验证，不是未知素材盲测。数值通过不等于细节修复成功；精确选区外保持不变是写回限制的结果。新旧模型同一1024设置；旧回归115份显式复用，另1份重新推理逐像素复现。</p><a href="material_scorecard.json">逐素材指标</a> · <a href="visual_review.json">视觉检查</a> · <a href="all_texture_results.zip">下载结果包</a><p><input id=search placeholder="输入素材编号，如203" oninput=filterCases()> <label><input id=failed type=checkbox onchange=filterCases()>只看数值待改进的素材</label></p></header>'+''.join(cards)+'<script>function filterCases(){const q=document.getElementById("search").value.toLowerCase(),bad=document.getElementById("failed").checked;document.querySelectorAll("article").forEach(e=>e.hidden=!(e.querySelector("h3").textContent.toLowerCase().includes(q)&&(!bad||e.dataset.failed==="true")));}</script></html>'
    (OUT/'index.html').write_text(page,encoding='utf-8')
    report='# 全素材覆盖重训与评测（2026-11-12）\n\n'+headline+'\n\n'+review['decision']+'\n\n'
    report+=f"从原版SDXL新建rank8 LoRA，1024分辨率、BF16前向，FP32主参数／AdamW／损失／VAE，正式{training['samples']}样本、{training['optimizer_steps']}次更新、两个完整遍次，最终权重SHA256 `{training['adapter_sha256']}`。两遍逐步日志与冻结调度一致，250份素材均有非空修补监督，主要修补总权重相等；这证明有效覆盖，不能证明每条划痕都已学会。\n\n"
    if (OUT/'restart_amendment.json').exists():
        restart=read(OUT/'restart_amendment.json')
        report+=f"首次执行在{restart['partial_samples']}个样本后进程中断，没有中间权重可恢复；原因未确定。中断日志独立保留，随后按相同冻结方案从原始初始化完整重跑。上述预算和指标对应最终完整执行，中断尝试另耗费488次更新，不计入最终模型训练步数。\n\n"
    report+='旧训练仅覆盖247/250素材，163、173、203缺席；12份只出现1～2次。原素材裁样并集中位约49.63%（仍是监督范围上界），旧纹理开发验证只含8份素材。本轮683个整幅／重叠视图的明暗两种配对1366组，另加每素材一个原始1024窗口的明暗配对500组，总计1866组破损和568组原样保护。原始窗口按素材自身强度在固定网格选择，未参考模型输出。原素材整体归一化、连续透明度、最大RGB差≥24明显选区，不扩张。保留自动条件与原样保护。训练照片来源568个，开发来源29个，保持隔离。\n\n'
    report+='数据准备首版在203号极稀疏素材的对比度检查处停止：99.8分位只有5，99.98分位204。独立_v2仅对无法通过旧对比度检查的素材改用99.98分位；原失败、实现和已生成资产保留，完整合成重算通过。模型内部128尺寸下为空的条件明确剔除，实际调度再均衡；没有把空条件当作学到。详见数据修订和冻结协议。\n\n'
    report+='| 250素材等权指标 | 输入 | 旧模型 | 新模型 |\n|---|---:|---:|---:|\n'
    for k,label in [('visible_damage_mse','明显区域MSE'),('all_damage_mse','全部有效破损MSE'),('faint_damage_mse','选区外微弱破损MSE'),('normal_mae','未注入区域MAE')]:report+='| '+label+' | '+' | '.join(f'{mm[a][k]:.4f}' for a in ['input','current','new'])+' |\n'
    report+='\n每素材一个整幅案例、明暗交替，仅表示已知素材在新照片上的这项检查，不能宣称所有局部／尺度／背景都通过。另对上一轮116例（87破损和29原样）及8张实拍整图回归。所有新旧结果同一强度0.95、28实际步、CFG7.5、种子42；实拍用重新运行的固定hard010。\n\n'
    for name,key in [('已知素材开发集','materials'),('旧116例回归','regression')]:
        t=m[key];x=t['new_vs_input']['visible_damage_mse'];y=t['new_vs_current']['visible_damage_mse']
        report+=f"{name}按照片来源等权：明显区MSE相对输入{x['percent_change']:+.2f}%，相对旧模型{y['percent_change']:+.2f}%；新旧差的来源配对bootstrap95%区间{y['paired_source_bootstrap95']}。\n\n"
    report+='视觉检查范围：'+review['scope']+'\n\n'+'\n'.join('- '+k+'：'+v for k,v in review['cases'].items())+'\n\n'
    report+='合成数据不是实拍破损真值。微弱纹理在选区外按要求原样保留；选区外零变化由硬写回保证，不是学会正常保护的证据。没有自动延长训练或部署。\n\n[全部对比与逐素材分数](../artifacts/evaluations/all_textures1024_20261112/index.html)。\n'
    rp=ROOT/'docs/all_textures1024_20261112.md';rp.write_text(report,encoding='utf-8')
    # Portable pack shares reference assets by hash rather than duplicating the same photo.
    with zipfile.ZipFile(OUT/'all_texture_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        mapping={};seen=set()
        for r in rows:
            mapping[r['id']]={}
            assets={k:r[k] for k in ['input','target','mask'] if k in r}
            assets.update({a:str(OUT/'evaluation'/r['id']/(a+'.png')) for a in ['current','new']})
            for key,path in assets.items():
                digest=sha(path);name='images/'+digest+'.png';mapping[r['id']][key]=name
                if name not in seen:z.write(path,name);seen.add(name)
        portable=page
        for r in rows:
            for key,path in {**{k:r[k] for k in ['input','target','mask'] if k in r},**{a:str(OUT/'evaluation'/r['id']/(a+'.png')) for a in ['current','new']}}.items():portable=portable.replace(Path(path).as_uri(),mapping[r['id']][key])
        portable=portable.replace('<a href="all_texture_results.zip">下载结果包</a>','结果包已下载')
        z.writestr('index.html',portable);z.writestr('asset_mapping.json',json.dumps(mapping,ensure_ascii=False,indent=2))
        for name in ['protocol.json','evaluation_protocol.json','metrics_summary.json','material_scorecard.json','visual_review.json','verification.json','executed_material_coverage.json','current_reproduction.json','data_preparation_amendment.json']:z.write(OUT/name,name)
        if (OUT/'restart_amendment.json').exists():z.write(OUT/'restart_amendment.json','restart_amendment.json')
        z.writestr('report.md',report.replace('../artifacts/evaluations/all_textures1024_20261112/index.html','index.html'))
    with zipfile.ZipFile(OUT/'all_texture_results.zip') as z:assert z.testzip() is None
    accepted=bool(m['all_materials_numeric_passed'] and review['quality_accepted'])
    completion=dict(status='completed',materials=250,training=training,quality_accepted=accepted,decision=review['decision'],production_changed=False,
        archive_sha256=sha(OUT/'all_texture_results.zip'),gallery_sha256=sha(OUT/'index.html'),report_sha256=sha(rp))
    write(OUT/'completion.json',completion);m['visual_review_pending']=False;write(OUT/'metrics_summary.json',m)
    state=read(ROOT/'docs/research_mainline.json');state['all_texture_retraining'].update(status='completed',quality_accepted=accepted,decision=review['decision'],report='docs/all_textures1024_20261112.md');write(ROOT/'docs/research_mainline.json',state)
    path=ROOT/'AGENTS.md';s=path.read_text(encoding='utf-8');s=s.replace('# Project training conventions\n\n',f"# Project training conventions\n\n- All-material retraining complete (2026-11-12): `docs/all_textures1024_20261112.md`; all250 donors have nonempty repair supervision in both passes; {training['samples']} scheduled samples/{training['optimizer_steps']} updates, original SDXL rank8 BF16 at1024. Known-material/new-photo250-case visible MSE vs input{delta_input:+.2f}%, vs previous1024{delta_old:+.2f}%; {m['material_numeric_pass_count']}/250 numeric passes. This is not all-scratch learning or unseen-donor generalization. See visual decision. Retain final research checkpoint; no automatic extension/promotion.\n\n",1);path.write_text(s,encoding='utf-8')
    write(OUT/'execution.json',dict(status='completed',stage='done',outputs=748,materials=250,quality_accepted=accepted))
    path=ROOT/'README.md';s=path.read_text(encoding='utf-8')
    s=s.replace('# 尘拂光回（PhotoRevival）\n\n','# 尘拂光回（PhotoRevival）\n\n**250份素材重训与评测完成：** '+headline+' [逐素材对比](artifacts/evaluations/all_textures1024_20261112/index.html) · [报告](docs/all_textures1024_20261112.md)。\n\n',1);path.write_text(s,encoding='utf-8')
    write(OUT/'pipeline.json',dict(status='completed',stage='done'));write(OUT/'agent_handoff.json',dict(status='completed',remaining=[],report=str(rp)))
    print(headline+' '+review['decision'],flush=True)

if __name__=='__main__':main()
