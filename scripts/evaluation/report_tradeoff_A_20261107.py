"""Render evidence and inspectable full photos for the three loss balances."""
from pathlib import Path
import sys,os,html,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.tradeoff_A_20261107 import OUT,PREV,HISTORY,ARMS,read,write,sha,rgb,np,torch,Image,HEAD,CONFIG,assert_inputs

def plot_tradeoff(t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams['font.family']=font.get_name();plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(12,5.2));colors={'protect':'#277b86','balance':'#a27339','repair':'#a24e5c'}
    for ax,scope,limit in zip(axes,['overall','specific'],[5,10]):
        ax.axvline(0,color='#999',lw=.8);ax.axhline(0,color='#999',lw=.8);ax.axhline(limit,color='#ba8d43',lw=1,ls='--',label=f'暂定退步参考 {limit}%')
        ax.scatter([0],[0],marker='D',s=45,color='#333');ax.annotate('现有A',(0,0),xytext=(6,6),textcoords='offset points',fontsize=10)
        for a,r in t['arms'].items():
            x=(r['ratios_vs_A']['normal_mae'] if scope=='overall' else r['pure_normal_ratio_vs_A'])*100-100
            y=(r['ratios_vs_A']['damage_mse'] if scope=='overall' else r['damage_type_ratios_vs_A']['dark'])*100-100
            ax.scatter([x],[y],s=75,color=colors[a]);ax.annotate(ARMS[a]['label'],(x,y),xytext=(7,7),textcoords='offset points',fontsize=11,color=colors[a])
        ax.set_xlabel('正常区域误差变化（%）' if scope=='overall' else '纯正常条件误差变化（%）');ax.set_ylabel('全部条件的命中破损误差变化（%）' if scope=='overall' else '暗划痕误差变化（%）');ax.grid(alpha=.18);ax.margins(.25);ax.legend(fontsize=9,loc='best')
    axes[0].set_title('总体取舍');axes[1].set_title('检查平均数掩盖的代价')
    fig.suptitle('相对现有A：左下方更好，三点不代表连续曲线',fontsize=14)
    fig.text(.5,.01,'6个历史留出来源、单次训练；合成配对误差，不是真实修复成功率。',ha='center',fontsize=10,color='#666')
    fig.tight_layout(rect=[0,.04,1,.94]);fig.savefig(OUT/'tradeoff.png',dpi=150,facecolor='white');plt.close(fig)

def report():
    p=read(OUT/'protocol.json');g=read(OUT/'summary.json');t=read(OUT/'numerical_tradeoff.json');v=read(OUT/'visual_review.json');names={'A':'现有A',**{a:r['label'] for a,r in ARMS.items()}}
    header='| 模型 | 正常误差变化 | 纯正常条件变化 | 破损误差变化 | 暗划痕变化 |\n|---|---:|---:|---:|---:|\n'
    for a in ARMS:
        r=t['arms'][a];header+=f'| {names[a]} | {(r["ratios_vs_A"]["normal_mae"]-1)*100:+.1f}% | {(r["pure_normal_ratio_vs_A"]-1)*100:+.1f}% | {(r["ratios_vs_A"]["damage_mse"]-1)*100:+.1f}% | {(r["damage_type_ratios_vs_A"]["dark"]-1)*100:+.1f}% |\n'
    types='| 类别（破损MSE） | 现有A | 偏保护 | 折中 | 偏去痕 |\n|---|---:|---:|---:|---:|\n'
    for k,label in [('bright','亮划痕'),('dark','暗划痕'),('white_loss','白缺损＋亮划痕')]:types+='| '+label+' | '+' | '.join(f'{g[k][a]["damage_mse"]["mean"]:.3f}' for a in names)+' |\n'
    per_source='| 留出来源 | 偏保护 | 折中 | 偏去痕 |\n|---|---:|---:|---:|\n'
    for source in g['all']['A']['normal_mae']['per_source']:
        per_source+='| '+source+' | '+' | '.join(' / '.join(f'{(g["all"][a][key]["per_source"][source]/g["all"]["A"][key]["per_source"][source]-1)*100:+.1f}%' for key in ['normal_mae','damage_mse']) for a in ARMS)+' |\n'
    notes='\n'.join('- '+r['id']+'：'+r['finding'] for r in v['cases'])
    selected=v['recommended_research_arm'];selection=names.get(selected,'未选择新候选')
    text=f'''# 固定完整流程输入：三档训练取舍（2026-11-07）

{v['conclusion']}

研究推荐：**{selection}**。这是当前小规模对照中的研究选择，不是产品默认已替换或真实照片普遍改善的证明。

## 配方与控制

正常结构保护优先一些，允许一方适度退步。检测器hard0.1权重与阈值、A架构、完整流程输入、目标图、有效中心、采样顺序、学习率2e-5、随机种子20261107和训练步数均固定。三档都从原A初始化，各1200次参数更新，每次2份样本。正常L1/破损MSE权重依次为：偏保护1.5/0.5、折中1/1、偏去痕0.5/1.5，梯度项均0.1。权重只是训练偏好，不保证结果按名称排序。

复用29个训练原始来源、219个有效图块，未新增独立照片；每档2400份采样，1200份正常、1200份含合成损伤。输入来自已核验的生产整图检测、最长边1024的Telea预处理和原生512分块；没有新的人脸损失或人工修复掩码。合成破损位置只用于监督。

折中档重新训练，用于检查上一轮结果能否在数值精度范围内复现；不把这次重复计作新的方法收益。三组固定最终1200步端点，不按观察结果挑选中间步数。折中档完成后，逐位一致检查因参数最大差2.98e-8而停止；保留原端点和终端日志，未重训。在评测前记录numeric_tolerance_amendment.json，将复现核验改为浮点容差，并继续核对实际像素与指标。损失配方、训练预算和取舍标准未变。

## 取舍结果

以下均相对原A，误差降低为负值。6个历史留出来源，每张4种条件；先在来源内平均再跨来源平均。不是检测误检率或真实修复成功率，不应把不同指标百分比直接相减作为净收益。

{header}

{types}

逐来源变化如下，每格为正常误差变化 / 破损误差变化：

{per_source}

预先给出的参考范围为整体命中破损误差增加不超过5%、每类增加不超过10%；在代价范围内优先较低正常误差，并查看纯正常条件、逐来源和真实案例。这是对“不过多退步”的工作解释，不是用户指定的硬阈值，也没有要求两项同时改善。

按该规则的数值初选为：{names.get(t['provisional_preferred'],'没有候选落入参考范围')}。各模型是否被另一模型同时优于、逐来源得失、参考范围检查均记录在numerical_tradeoff.json。实际研究推荐还结合下述视觉检查，不把条件筛选通过当作真实照片已修好的证据。

## 历史真实照片

60张原照片全部重新推理，按原图、现有A、偏保护、折中、偏去痕展示完整画面；三档各保留原尺寸PNG。使用同一组缓存并校验的自动检测掩码，不开启温和增强，掩码外像素完全不变。困难旧肖像仍仅为诊断回归。

重点目视核对{len(v['cases'])}张的全图与已有诊断局部：

{notes}

{v['selection_reason']}

## 边界与可复现

只有6个反复使用的留出来源，其中1个原生尺寸超过1024；三档各一个种子，没有估计训练随机性。参照图为既有目视接受来源，合成线条/白缺损不能代表所有真实老照片破损。60张是已反复查看的历史回归，重点目视样本不是随机独立盲评；不能据此估计真实修复成功率。

protocol.json冻结来源、配方、预算和参考选择规则；schedule.json冻结顺序；三档training.json记录窗口平均损失和端点；paired_records.json保存96条配对结果；summary.json包含来源平均、分类与分辨率分组；visual_review.json记录视觉判断；decision.json记录研究选择；verification.json和completion.json记录交付状态。

默认检测器、原A权重和网页运行流程不变。复现入口为scripts/training/tradeoff_A_20261107.py的init/train/evaluate，随后记录visual_review.json，再运行scripts/evaluation/report_tradeoff_A_20261107.py的report/verify。旧输入目录必须一起保留，研究目录不复制大批相同训练输入。
'''
    plot_tradeoff(t)
    (OUT/'report.md').write_text(text+'\n[60张完整画面对照](index.html) · [取舍图](tradeoff.png)\n',encoding='utf8')
    (ROOT/'docs/tradeoff_A_experiment_20261107.md').write_text(text+'\n[60张完整画面对照](../artifacts/evaluations/tradeoff_A_20261107/index.html) · [取舍图](../artifacts/evaluations/tradeoff_A_20261107/tradeoff.png)\n',encoding='utf8')
    write(OUT/'decision.json',dict(status='completed_research_recommendation',recommended_research_arm=selected,provisional_numeric_arm=t['provisional_preferred'],reason=v['selection_reason'],conclusion=v['conclusion'],default_changed=False,simultaneous_improvement_required=False))
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A三档训练取舍</title><style>body{font:17px system-ui;background:#f4f3ec;color:#263c35;margin:24px}header,article{background:white;padding:20px;border-radius:12px;margin:24px 0}p{line-height:1.8}img{width:100%;height:auto}a{color:#006e70;margin-right:16px}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}.result{padding:14px;border-left:5px solid #b88937;background:#fff5df}</style><header><h1>A三档训练：寻找保护与去痕的平衡点</h1><p class="result">'+html.escape(v['conclusion'])+'</p><p><b>研究推荐：'+selection+'</b>。'+html.escape(v['selection_reason'])+'</p><p>60张完整画面对照；列顺序：原图／现有A／偏保护／折中／偏去痕。固定检测器、A架构与完整流程输入，各1200次更新。未开启温和增强；产品默认未替换。</p><table><tr><th>相对现有A</th><th>正常误差</th><th>纯正常条件</th><th>命中破损误差</th><th>暗划痕误差</th></tr>'
    for a in ARMS:
        r=t['arms'][a];values=[r['ratios_vs_A']['normal_mae'],r['pure_normal_ratio_vs_A'],r['ratios_vs_A']['damage_mse'],r['damage_type_ratios_vs_A']['dark']];page+='<tr><td>'+names[a]+'</td>'+''.join(f'<td>{(x-1)*100:+.1f}%</td>' for x in values)+'</tr>'
    page+='</table><p>误差越低越好。仅6个历史留出来源，其中超过1024的1个；数字是合成配对误差，不能直接当作真实修复效果。允许适度取舍，不要求两项同时改善。</p><img src="tradeoff.png" alt="三档模型的正常保护与破损重建取舍"><p><a href="report.md">完整报告</a><a href="numerical_tradeoff.json">取舍明细</a><a href="protocol.json">冻结协议</a></p></header>'
    prior={r['id']:r for r in read(HISTORY/'historical_records.json')};rows=read(OUT/'historical_records.json');notes={r['id']:r['finding'] for r in v['cases']};order=['D070','D071','D021','D038','N134','N081','P039'];excluded={'P089','P048','N025','P015','P154','D005','D033'};rows.sort(key=lambda r:(order.index(r['id']) if r['id'] in order else 99,r['id']))
    for r in rows:
        k=r['id'];page+=f'<article id="{k}"><h2>{k}'+(' · 困难肖像诊断回归' if k in excluded else '')+'</h2><p>'+html.escape(notes.get(k,'已生成完整输出，未作独立逐例质量评分。'))+f'</p><a href="historical/{k}/comparison.jpg"><img loading="lazy" src="historical/{k}/comparison.jpg"></a><p>'
        links={'原图':r['source'],'现有A':prior[k]['outputs']['A']['path'],**{ARMS[a]['label']:r['outputs'][a]['path'] for a in ARMS}}
        for label,path in links.items():page+='<a href="'+html.escape(Path(os.path.relpath(path,OUT)).as_posix(),quote=True)+'">'+label+'原尺寸</a>'
        page+='</p></article>'
    page+='<h2>合成留出：参照／破损输入／现有A／三档</h2>'
    for r in read(PREV/'held_sources.json'):page+=f'<article><h3>{r["id"]}</h3><img loading="lazy" src="held/{r["id"]}.jpg"></article>'
    (OUT/'index.html').write_text(page+'</html>',encoding='utf8');print('Report and gallery saved',flush=True)

def verify():
    p=read(OUT/'protocol.json');assert_inputs(p);base=torch.load(HEAD,map_location='cpu',weights_only=True)['model_state'];training={};states={}
    for a in ARMS:
        t=read(OUT/a/'training.json');cp=torch.load(OUT/a/'head.pt',map_location='cpu',weights_only=True);assert cp['protocol_sha256']==sha(OUT/'protocol.json');assert sha(OUT/a/'head.pt')==t['checkpoint_sha256'];assert t['steps']==1200 and t['sampled_items']==2400 and t['sampled_sources']==29 and t['reload_max_error']==0;assert t['schedule_sha256']==sha(OUT/'schedule.json');assert t['weights']==p['arms'][a];state=cp['model_state'];states[a]=state
        assert set(state)==set(base) and all(state[k].shape==v.shape for k,v in base.items());updated=sum(not torch.equal(v,state[k]) for k,v in base.items());assert updated==22;training[a]=dict(updated_tensors=updated,reload_max_error=0,steps=1200)
    previous_state=torch.load(PREV/'full/head.pt',map_location='cpu',weights_only=True)['model_state'];parameter_error=max(float((v-previous_state[k]).abs().max()) for k,v in states['balance'].items())
    assert parameter_error==read(OUT/'balance/training.json')['balance_reproduction_parameter_max_error']<=1e-6
    assert sha(OUT/'source_before_numeric_tolerance.py')==p['code']['scripts/training/tradeoff_A_20261107.py']
    assert all(any(not torch.equal(v,states[b][k]) for k,v in states[a].items()) for a,b in [('protect','balance'),('balance','repair'),('protect','repair')])
    rows=read(OUT/'historical_records.json');assert len(rows)==60;previous={r['id']:r for r in read(HISTORY/'historical_records.json')};count=0;reproduction=[]
    for r in rows:
        assert sha(r['source'])==r['source_sha256']==previous[r['id']]['source_sha256'];x=rgb(r['source']);mp=HISTORY/'historical'/r['id']/'mask.png';assert sha(mp)==r['mask_sha256']==previous[r['id']]['mask_sha256'];m=np.array(Image.open(mp))>0
        for a,v in r['outputs'].items():
            assert sha(v['path'])==v['sha256'];z=rgb(v['path']);assert z.shape==x.shape and np.array_equal(z[~m],x[~m]);count+=1
            if a=='balance':
                diff=abs(z.astype(int)-rgb(PREV/'historical'/r['id']/'full.png').astype(int));maximum=int(diff.max());fraction=float(np.any(diff,2).mean());assert maximum<=1 and fraction<=.001;reproduction.append(dict(id=r['id'],max_channel_error=maximum,changed_pixel_fraction=fraction))
    paired=read(OUT/'paired_records.json');assert len(paired)==96;old_paired={r['id']:r for r in read(PREV/'paired_records.json') if r['arm']=='full'};paired_errors={}
    for key in ['normal_mae','damage_mse','all_damage_mse']:
        paired_errors[key]=max(abs(r[key]-old_paired[r['id']][key]) for r in paired if r['arm']=='balance' and r[key] is not None)
        assert paired_errors[key]<=(.001 if key=='normal_mae' else .02)
    links=0;page=(OUT/'index.html').read_text(encoding='utf8')
    for link in re.findall(r'(?:src|href)="([^"]+)"',page):assert (OUT/link).is_file(),link;links+=1
    write(OUT/'reproduction_audit.json',reproduction)
    visual=read(OUT/'visual_review.json');result=dict(status='passed',default_unchanged=True,training=training,shared_input_manifest_sha256=sha(PREV/'manifest.json'),shared_schedule_sha256=sha(OUT/'schedule.json'),balance_numerically_reproduces_previous_full_arm=True,balance_parameter_max_error=parameter_error,balance_paired_metric_max_abs_errors=paired_errors,balance_historical_max_channel_error=max(r['max_channel_error'] for r in reproduction),balance_historical_max_changed_pixel_fraction=max(r['changed_pixel_fraction'] for r in reproduction),historical_full_photos=60,native_outputs=count,outside_mask_unchanged=True,paired_records=96,visual_review_cases=len(visual['cases']),links=links,source_audit_inherited=read(PREV/'source_audit.json'))
    write(OUT/'verification.json',result);write(OUT/'completion.json',dict(status='completed',default_changed=False,report='report.md',gallery='index.html',decision='decision.json',verification='verification.json'));print(result,flush=True)

if __name__=='__main__':report() if sys.argv[1]=='report' else verify()
