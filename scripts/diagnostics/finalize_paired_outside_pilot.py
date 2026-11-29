"""Persist the completed pilot, its partial gains, tradeoffs and next diagnostic."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.diagnostics import evaluate_paired_outside_pilot as e


def main():
    p=e.train.frozen(); a=e.read(e.OUT/'analysis.json'); d=e.read(e.OUT/'decision.json'); s=e.read(e.OUT/'frozen_selections.json')
    t=e.read(e.OUT/'posthoc_tradeoffs.json'); v=e.read(e.OUT/'verification.json')
    assert v['status']=='passed' and d['status']=='fail' and d['primary_pass']
    rel=e.OUT.relative_to(ROOT).as_posix()
    for arm in e.ARMS:
        e.write(arm+'_research_detector.json',dict(schema='native512_detector_zoo_research_v1',arm='segformer_b0',threshold=s[arm]['threshold'],
            checkpoint=str(e.OUT/arm/'endpoint.pt'),checkpoint_sha256=s[arm]['checkpoint_sha256'],protocol=str(e.OUT/'protocol.json'),
            protocol_sha256=e.sha(e.OUT/'protocol.json'),model_implementation_sha256=e.sha(e.train.models.__file__),
            line_models_sha256=e.sha(e.train.models.lines.__file__),resize=False,tile_size=512,stride=384,research_only=True))
    # Existing histories remain in place; snapshot policy before adding the new lesson.
    policy_path=ROOT/'docs/experiment_retrospective_20261025.json'; policy=e.read(policy_path)
    e.write('policy_before_update.json',policy)
    policy['rules'].append(dict(id='paired_consistency_tradeoffs',
        rule='支持外单向约束只限制输出像素的直接梯度，仍会经共享权重改变划痕检出和分数尺度。必须以同预算新对照、原规则选阈值及统一阈值同时核验，单看选区减少不成立。修复收益与召回退步并存时保留分支，不改门槛宣布全面通过。',
        evidence=rel+'/decision.json'))
    policy['current_constraint']='不新增真实标注，保持先检测再修复；训练须有独立冻结方案，不能由复盘自动启动。'
    policy['stop_current_recipes'].append('本轮支持外成对约束lambda=1原配方扩种子/长训：先完成检出保留和底图响应诊断，再决定新方案')
    policy['last_applied_experiment']=rel+'/decision.json'
    policy_path.write_text(json.dumps(policy,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    doc_path=ROOT/'docs/scratch_detector_iteration.json'; doc=e.read(doc_path)
    assert doc==e.read(e.OUT/'iteration_before_experiment.json'),'Concurrent iteration edit requires merge'
    completed=dict(id=e.OUT.name,status='completed_verified_partial_gain',completed_date='2026-10-26',report=rel+'/completion.html',
        analysis=rel+'/analysis.json',decision_record=rel+'/decision.json',verification=rel+'/verification.json',
        training_updates=4568,updates_per_arm=2284,training_orders=1,evaluation_cases=444,new_real_annotations=0,
        primary_improvement_percent=d['primary_improvement_percent'],primary_improving_sources=d['source_improvements'],
        passes_all_frozen_gates=False,failed_guards=[c for c in d['guardrails'] if not c['passed']],
        historical54_evaluated=False,previous_main_candidate_preserved=True,product_default_changed=False,
        decision='保留候选的细弱修复与R1整体收益；R2召回及底图改动保护失败，停止原配方扩种子，不替换主线。')
    doc['updated']='2026-10-26'
    for k in ('last_completed_iteration','last_completed_experiment'): doc[k]=completed
    doc['iteration_history'].append(completed); doc['retained_research_experiments'].append(completed)
    doc['retained_additional_candidates'].append(dict(id=e.OUT.name+'_paired',status='retained_partial_repair_gain_single_order',
        use_as_next_main_training_start=False,checkpoint=rel+'/paired/endpoint.pt',checkpoint_sha256=s['paired']['checkpoint_sha256'],
        detector_config=rel+'/paired_research_detector.json',detector_config_sha256=e.sha(e.OUT/'paired_research_detector.json'),
        reported_threshold=s['paired']['threshold'],report=rel+'/completion.html',results=rel+'/analysis.json',verification=rel+'/verification.json',
        reason=completed['decision'],primary_improvement_percent=d['primary_improvement_percent']))
    doc['next_iteration']=dict(status='retention_mechanism_diagnostic_required',requires_new_real_annotations=False,
        previous_experiment=rel+'/decision.json',previous_pilot_status='completed_primary_pass_two_guards_fail',
        direction=t['next_experiment_brief']['question'],stage=t['next_experiment_brief']['next_step'],
        constraints=t['next_experiment_brief']['constraints'],brief=rel+'/posthoc_tradeoffs.json',
        training_ready=False,not_yet_executed=True,training_started=False,
        frozen_prior_r2_gate_preserved=True,historical54_role='regression_only',main_candidate_preserved=True,
        no_automatic_seed_or_coefficient_sweep=True)
    doc['research_priority']['retained_paired_repair_candidate']=rel+'/paired/endpoint.pt'
    doc['research_priority']['latest_mechanism_evidence']=rel+'/posthoc_tradeoffs.json'
    doc['research_priority']['reason']='匹配多绘制仍为检出参照；成对约束候选保留细弱修复收益。下一步先诊断既有检出保留与底图响应稳定，避免单纯加强抑制。'
    doc_path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    markdown=ROOT/'docs/scratch_detection.md'; content=markdown.read_text(encoding='utf-8')
    e.write('documentation_before_update.json',dict(path=str(markdown),sha256=e.sha(markdown)))
    start=content.index('> 2026-10-25'); end=content.index('\n\n',start)
    banner='> 2026-10-26 最新同预算成对约束小试已完成：R0/R1细弱修复MSE下降10.49%，11/12来源改善；R1整体修复MSE下降6.30%。R2召回下降0.93个百分点、底图改动保护失败，因此保留候选的局部收益，不扩本配方种子或替换产品默认。报告见 `'+rel+'/completion.html`。下一步先诊断保留原正确检出和稳定底图响应；暂不新增真实标注。现行规则见 `docs/experiment_retrospective_20261025.json`，计划见 `docs/scratch_detector_iteration.json`。下文历史数字与当时判定不追溯改写。'
    content=content[:start]+banner+content[end:]
    content+='\n\n## 2026-10-26：支持外成对响应约束小试\n\n'
    content+='从相同原生端点，各训练4轮、2284次更新；候选只加支持外单向平方概率差，按可见注入面积归一，权重1。两组都执行停止梯度底图参照并共享随机掩码，原监督、样本与选阈值规则一致。\n\n'
    content+='主目标R0/R1细弱修复MSE由0.658274降到0.589199，下降10.4934%，11/12来源改善。R0/R1/R2全体修复误差分别下降1.3192%/6.3008%/2.2385%。但R2召回由26.5896%降至25.6593%，主要在宽度2组；底图改动MSE由0.001529升至0.004673。底图3145728像素中选中数8→14，单一新增像素贡献75.95%的误差增量，绝对全图误差很小，仍如实记录未通过预定保护。细弱召回R0/R1分别下降0.3743/0.7837个百分点，处于预设子组容差内，不能说完全无召回损失。\n\n'
    content+='新对照与历史权重有最大0.0001808数值差异，以本轮新对照为主要比较。阈值0.77→0.24是原规则选择结果；统一0.77时候选明显损失召回，不把少选像素直接算成功。444例、1776次修复重放一致，无新增浮点分数缓存；两个权重和结果约48MB。仅一个训练顺序、12重复开发来源；54历史回归未重评，产品默认未改。\n\n'
    content+='保留候选与同预算对照。下一步先在训练来源诊断冻结旧模型的检出保留与底图响应约束，旧预测只是参照，不是新增真实标注；不把R2开发样本转入训练，不直接调系数追过线。\n'
    markdown.write_text(content,encoding='utf-8')
    # Concise user-facing landing report; detailed frozen report is linked below.
    table=''
    for ds,label in [('r0','R0'),('r1_matched','R1'),('r2_withheld','R2')]:
        c,n=[a[ds]['selected'][arm] for arm in e.ARMS]
        table+=f"<tr><td>{label}</td><td>{c['source_macro_recall']*100:.2f}% → {n['source_macro_recall']*100:.2f}%</td><td>{c['pixel_precision']*100:.2f}% → {n['pixel_precision']*100:.2f}%</td><td>{(1-n['repair']['whole_mse']/c['repair']['whole_mse'])*100:.2f}%</td></tr>"
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>成对约束实验结果</title><style>body{font:17px/1.7 system-ui;color:#20302c;background:#f5f8f5;max-width:1050px;margin:36px auto;padding:0 22px}h1,h2{line-height:1.35}table{border-collapse:collapse;background:white;width:100%}th,td{border:1px solid #c8d8cd;padding:12px;text-align:left}img{width:100%}a{color:#126a52}.lead{font-size:21px}</style>
<h1>有实际修复收益，召回保护仍需改进</h1><p class="lead">细弱划痕的平均修复误差下降 <strong>10.49%</strong>，12个来源中11个改善。已保留候选权重。</p>
<p>流程保持检测划痕 → 预测掩膜 → 固定Telea修复。两组同起点、相同训练样本与2284次更新，模型仍为约345万参数，没有新增真实标注。</p>
<h2>相对本轮同预算对照</h2><table><tr><th>任务</th><th>召回率</th><th>精确率</th><th>整图修复误差降低</th></tr>'''+table+'''</table>
<p>R0为原绘制任务，R1为匹配几何的另一种绘制外观，R2为未加入训练的合成探针。阈值按同一R0开发规则分别选择为0.77、0.24。细弱子组召回R0/R1分别下降0.37、0.78个百分点，整体均值改善不代表每个子组都提高。</p>
<h2>为什么暂不扩训练</h2><p>主目标通过，但R2召回下降0.93个百分点，超过预设0.5个百分点容差；未注入底图的改动MSE从0.001529升到0.004673，也超过预设保护条件。保留研究收益与未通过判定，不替换产品默认。</p>
<p>事后定位：R2退步集中在2像素宽组，召回21.64% → 20.32%；1像素宽组约38.94% → 39.00%。底图共314.6万像素，选中数8 → 14；单一新增像素贡献约76%的误差增量。绝对全图误差很小，但局部改动仍应检查。</p>
<h2>底图局部改动（事后诊断选例）</h2><p>以下选例来自底图误差增量最大的来源。64×64区域放大；没有把这些像素判为人工确认的正常标签。</p><img src="posthoc_control_crop.png" alt="新增一个选中像素造成的局部Telea改动">
<h2>下一步方向</h2><p>先在训练来源上诊断：用冻结旧检测器作行为参照，保留原本能检出的可见合成划痕，并稳定底图响应。诊断后再冻结新的单项对照；不直接加大抑制、调系数或扩大本轮训练。旧检测器预测只作参照，不是真实标注。</p>
<h2>验证与局限</h2><p>444个病例、1776次修复重放一致。新增实验约48MB，无模型下载、无新增浮点分数缓存。只有一个训练顺序、12个反复使用的开发来源，不能外推真实素材；54历史回归未重评。新对照与历史权重存在少量数值差异，全部结论以本轮新对照为准。</p>
<p><a href="index.html">完整指标、统一阈值对照与固定例图</a> · <a href="plan.json">训练前冻结计划</a> · <a href="decision.json">判定记录</a> · <a href="posthoc_tradeoffs.json">事后定位数据</a> · <a href="verification.json">核验记录</a></p></html>'''
    e.save_bytes('completion.html',page.encode('utf-8'))
    e.write('completion_record.json',dict(completed=completed,docs={str(f):e.sha(f) for f in (doc_path,policy_path,markdown)},
        output_bytes=e.train.disk_check(),scripts={str(Path(__file__)):e.sha(__file__)},
        visual_qa_inspected=['examples/r0__image-007_faint_dark.png','examples/r1_matched__image-007_faint_bright.png',
            'examples/r2_withheld__image-007_w2_d24_dark.png','posthoc_control_crop.png'],browser_layout_verified=False))
    print('FINALIZED',e.train.disk_check(),'bytes')


if __name__=='__main__': main()
