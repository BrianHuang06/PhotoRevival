"""Package visible-only repair results and the exact masks used."""
from pathlib import Path
import html,zipfile
from scripts.evaluation.restore_visible_damage_20261111 import ROOT,OUT,DATA,AUTO,FULL
from photo_revival.training.supervision_lora_trainer import read,write,sha

def assets(r):
    return dict(target=Path(r['target']),input=Path(r['input']),overlay=OUT/'masks'/r['id']/'overlay.png',
        mask=OUT/'masks'/r['id']/'mask.png',restored=OUT/'cases'/r['id']/'restored.png')

def gallery(rows,headline,portable=False):
    cards=[]
    for r in rows:
        aa=assets(r)
        def url(key):return f'cases/{r["id"]}/{key}.png' if portable else aa[key].as_uri()
        figs=''.join('<figure><a href="'+url(k)+'"><img loading="lazy" src="'+url(k)+'"></a><figcaption>'+label+'</figcaption></figure>' for k,label in [('target','近干净参考'),('input','合成破损输入'),('overlay','本次明显破损选区'),('restored','仅修明显区域的结果')])
        extra='<a href="'+url('mask')+'">查看实际二值掩膜</a>'
        if not portable:extra+=' · <a href="'+(FULL/'cases'/r['id']/'restored.png').as_uri()+'">上一轮全部alpha区域结果</a> · <a href="'+(AUTO/'cases'/r['id']/'restored.png').as_uri()+'">自动选区结果</a>'
        cards.append('<article><h3>'+html.escape(r['id'])+'</h3><div>'+figs+'</div><p>'+extra+'</p></article>')
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>仅修明显破损区域</title><style>body{font:16px/1.7 sans-serif;background:#f7f8fa;margin:24px;color:#26333f}header,article{background:white;padding:20px;margin:20px 0;border:1px solid #ddd}article div{display:flex;gap:8px}figure{flex:1;margin:0;min-width:0}img{width:100%}a{color:#185da8}.decision{padding:14px;background:#eef5fb}@media(max-width:700px){article div{display:grid;grid-template-columns:1fr 1fr}}</style><header><h1>只标记明显的合成破损，再修复</h1><p class="decision">'+html.escape(headline)+'</p><p>掩膜直接从合成图与参考图的实际差值生成：最大RGB通道差值≥24/255，不外扩、不补点。选区中位面积由16.73%缩为1.65%。这是固定对比度工作标准，包含明显细痕、散点和磨损，不是人工确认的100%准确划痕分类。</p><p>87张破损图重新推理，29张原样图直接保留。仍使用同一1024 LoRA、强度0.95、28实际步、CFG7.5和种子42，没有重训。选区外含很淡的纹理，全部原样保留。</p><p><a href="metrics_summary.json">统一区域上的指标</a> · <a href="visual_review.json">视觉检查</a> · <a href="mask_verification.json">掩膜核验</a></p></header>'+''.join(cards)+'</html>'

def main():
    assert read(OUT/'execution.json')['status']=='computed_visual_review_pending'
    v=read(OUT/'verification.json');assert v['passed'] and v['outputs']==116 and v['inferences']==87
    m=read(OUT/'metrics_summary.json');review=read(OUT/'visual_review.json');rows=read(DATA/'validation.json')
    assert not review['numerical_evaluation_pending']
    m['visual_review_pending']=False
    m['visual_review']='visual_review.json'
    write(OUT/'metrics_summary.json',m)
    vis=m['comparisons']['input']['visible_damage_mse'];old=m['comparisons']['full_alpha']['visible_damage_mse'];all_damage=m['comparisons']['input']['all_damage_mse']
    headline=(f"本次仅修明显区域：同一明显破损区域MSE相对输入变化{vis['percent_change']:+.2f}%，相对上轮全部alpha选区变化{old['percent_change']:+.2f}%。"+review['decision'])
    arms=['input','automatic','full_alpha','visible'];names=['未修复','自动选区','全部alpha选区','仅明显区域']
    table='| 指标（越低越好） | '+' | '.join(names)+' |\n|---|---:|---:|---:|---:|\n'
    labels={'visible_damage_mse':'相同明显破损区域MSE','all_damage_mse':'全部有效破损MSE','faint_damage_mse':'排除的微弱破损MSE','normal_mae':'未注入区域MAE','outside_selected_mae_to_input':'本次选区外相对输入MAE'}
    for key,label in labels.items():table+='| '+label+' | '+' | '.join(f"{m['means'][a][key]:.4f}" for a in arms)+' |\n'
    table+='\n| 纹理类型 | 输入明显区MSE | 本次明显区MSE | 变化 |\n|---|---:|---:|---:|\n'
    for kind,label in [('fine_texture','细纹理'),('surface_wear','表面磨损'),('edge_wear','边缘磨损')]:
        a=m['per_kind'][kind]['input']['visible_damage_mse'];b=m['per_kind'][kind]['visible']['visible_damage_mse']
        table+=f'| {label} | {a:.4f} | {b:.4f} | {(b/a-1)*100:+.2f}% |\n'
    cases=read(OUT/'case_metrics.json');inputs={r['id']:r for r in cases['input']};improved=sum(r['metrics']['visible_damage_mse']<inputs[r['id']]['metrics']['visible_damage_mse'] for r in cases['visible'] if r['kind']!='identity')
    report='# 只修明显合成破损的1024推理验证\n\n'+headline+'\n\n'+table
    lo,hi=vis['paired_source_bootstrap95']
    report+=f"\n按29个来源等权：明显区域MSE均值差{vis['difference']:+.4f}，来源配对bootstrap95%区间[{lo:.4f},{hi:.4f}]；{vis['improved_sources']}/29来源均值改善，{improved}/87单个破损案例数值改善。这不是视觉成功率。全部有效破损MSE变化{all_damage['percent_change']:+.2f}%。\n\n"
    report+='用户要求只标记明显划痕，不把很淡的纹理纳入，再修复观察。对同一批合成输入和近干净参考逐像素做有符号RGB差值：最大通道绝对差≥24，且属于原alpha支持及可信参考区域，才进入选区。没有膨胀、闭运算、补点或按模型结果选阈值。先比较16/24/32的面积统计并查看三组输入／掩膜叠加图，再冻结24标准与实现。中位选区从16.7277%降至1.6545%。这排除了实际变化弱的区域，但不能声称阈值等同于人类对明显划痕的全部判断；它也包含明显散点与磨损。\n\n'
    report+='模型、底模、权重、分辨率、BF16 UNet／FP32 VAE、强度0.95、30计划步／28实际步、CFG7.5、种子42全部沿用。87张有破损图新推理，29张原样图空掩膜直接返回，没有新训练。最终写回仅发生在新选区内，微弱纹理按用户要求原样保留，因此不能把这些区外残留算作本轮模型漏修。\n\n'
    report+='输入、自动选区、旧全部alpha选区、新明显选区四种结果都在相同明显区域重新计分，避免因缩小评价区域而错误声称改善；同时保留全有效破损指标。未注入区域零误差及选区外零变化由已知合成区域和硬写回保证，不代表模型学到了正常保护。弱纹理指标应与输入一致。当前数据仍是29来源开发集和共享素材，不是独立实拍盲测。\n\n'
    report+='视觉复查（抽样，不是逐张全量人工验收）：\n\n'+'\n'.join('- '+k+'：'+note for k,note in review['cases'].items())+'\n\n'
    report+='所有116份输出完成文件哈希、尺寸、实际步数、选区外像素不变及PNG指标重算核验。旧冻结数据、实验和模型未改；本轮不自动部署或追加训练。\n\n[全部新掩膜和修复结果](../artifacts/evaluations/visible_damage1024_20261111/index.html) · [下载结果包](../artifacts/evaluations/visible_damage1024_20261111/visible_results.zip)。\n'
    rp=ROOT/'docs/visible_damage1024_20261111.md';rp.write_text(report,encoding='utf-8')
    completion=dict(status='completed',outputs=116,inferences=87,identity_passthrough=29,threshold=24,no_dilation=True,
        outside_selected_changes=0,training=False,production_changed=False,quality_decision=review['decision'],
        quality_accepted=review['quality_accepted'],protocol_sha256=sha(OUT/'protocol.json'))
    write(OUT/'completion.json',completion)
    page=gallery(rows,headline).replace('</header>','<p><a href="visible_results.zip">下载结果、输入和实际掩膜</a></p></header>',1)
    (OUT/'index.html').write_text(page,encoding='utf-8')
    with zipfile.ZipFile(OUT/'visible_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('index.html',gallery([r for r in rows if r['kind']!='identity'],headline,True))
        for r in rows:
            for key,path in assets(r).items():
                if r['kind']=='identity' and key!='restored':continue
                z.write(path,f'cases/{r["id"]}/{key}.png')
        for name in ['protocol.json','metrics_summary.json','mask_stats.json','mask_verification.json','verification.json','visual_review.json','completion.json']:z.write(OUT/name,name)
        for name in review['evidence']:z.write(OUT/name,name)
        z.write(OUT/'visible_repair_preview.jpg','visible_repair_preview.jpg')
        z.write(rp,'report.md')
    with zipfile.ZipFile(OUT/'visible_results.zip') as z:assert z.testzip() is None
    write(OUT/'delivery.json',dict(passed=True,archive_sha256=sha(OUT/'visible_results.zip'),gallery_sha256=sha(OUT/'index.html'),report_sha256=sha(rp)))
    state=read(ROOT/'docs/research_mainline.json');state['visible_damage_diagnosis'].update(status='completed',outputs=116,inferences=87,quality_decision=review['decision'],report='docs/visible_damage1024_20261111.md',gallery='artifacts/evaluations/visible_damage1024_20261111/index.html');write(ROOT/'docs/research_mainline.json',state)
    path=ROOT/'AGENTS.md';s=path.read_text(encoding='utf-8');s=s.replace('# Project training conventions\n\n',f"# Project training conventions\n\n- Visible-damage diagnosis complete (2026-11-11): `docs/visible_damage1024_20261111.md`; user requested excluding faint injected texture. Fixed maxRGB absolute input-reference difference>=24, no dilation; median mask16.73% ->1.65%.87 new inferences +29 passthrough. Identical visible region recomputed for input/automatic/full-alpha/new masks: new vs input MSE{vis['percent_change']:+.2f}%, vs full-alpha{old['percent_change']:+.2f}%; all-damage vs input{all_damage['percent_change']:+.2f}%. Faint outside texture unchanged by design. Threshold is operational, not100% human scratch accuracy. See visual decision; no training, deployment or automatic extension.\n\n",1);path.write_text(s,encoding='utf-8')
    path=ROOT/'README.md';s=path.read_text(encoding='utf-8');s=s.replace('# 尘拂光回（PhotoRevival）\n\n','# 尘拂光回（PhotoRevival）\n\n**仅明显破损区域修复完成：** '+headline+' [实际掩膜与结果](artifacts/evaluations/visible_damage1024_20261111/index.html) · [报告](docs/visible_damage1024_20261111.md)。\n\n',1);path.write_text(s,encoding='utf-8')
    write(OUT/'execution.json',dict(status='completed',completed=116,inferences=87))
    write(OUT/'agent_handoff.json',dict(status='completed',remaining=[],report=str(rp)))
    print(headline)

if __name__=='__main__':main()
