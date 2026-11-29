"""Report observed R2 miss structure and persist a bounded next-step rationale."""
from __future__ import annotations
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.diagnostics import diagnose_r2_miss_geometry as d


def main():
    d.frozen(); a=d.read(d.OUT/'analysis.json'); v=d.read(d.OUT/'verification.json'); assert v['status']=='passed'
    z=a['overall']['selected']; rr=a['repair']; repair=rr['repair']; rel=d.OUT.relative_to(ROOT).as_posix()
    share=z['events']['shared_miss']/(z['events']['shared_miss']+z['events']['lost'])
    restore_gain=100*(1-repair['restore_lost_visible']['whole_mse']/repair['paired']['whole_mse'])
    oracle_increase=100*(repair['oracle_visible']['whole_mse']/rr['input_whole_mse']-1)
    prior_sampling=ROOT/'artifacts/evaluations/segformer_synthetic_faint_sampling_20261025/observations.json'
    d.write('context_references.json',dict(prior_sampling_observations=dict(path=str(prior_sampling),sha256=d.sha(prior_sampling)),
        note='仅查阅既有历史结论，未重评54来源；不同任务数字不可横向合并。'))
    decision=dict(status='completed_shared_misses_are_primary',training_started=False,model_forward_calls=0,
        findings=dict(shared_fraction_of_candidate_fn=share,shared_miss_pixels=z['events']['shared_miss'],lost_pixels=z['events']['lost'],
            gained_pixels=z['events']['gained'],both_zero_tp_tracks=z['both_no_tp_tracks'],tracks=z['tracks'],
            new_zero_tp_tracks=z['new_no_tp_tracks'],recovered_zero_tp_tracks=z['recovered_no_tp_tracks'],
            substantial_new_axis_loss_tracks=z['substantial_new_axis_loss_tracks'],
            control_axis_radius1=z['arms']['control']['axis_radius1_source_macro'],paired_axis_radius1=z['arms']['paired']['axis_radius1_source_macro'],
            restore_lost_visible_repair_improvement_percent=restore_gain,oracle_visible_vs_input_mse_increase_percent=oracle_increase,
            oracle_visible_worse_than_input_cases=repair['oracle_visible']['worse_than_input_cases']),
        conclusion='主要缺口是两版共有的主体漏检及反向旁带覆盖不足；候选新增漏检不是大规模新整条丢失，也不能全部称作无害边缘取舍。',
        retention_constraint_priority='deferred: teacher cannot supply its own shared misses; restoring its lost TP shows only a small diagnostic repair gain, not a guaranteed training effect',
        proposed_next_direction='先定位R2生成外观与模型响应的关系，避免再次泛泛增加细弱采样。',
        stop_now=['不训练保留约束','不改变原失败门槛或候选阈值','不把低对比或旁带真值改标正常','不把R2开发病例移入训练','不更换检测→修复流程'],
        retained='保留匹配多绘制参照和成对约束候选的修复收益，产品默认不变。',
        limits=['12重复开发来源、一个训练顺序；576轨迹不是独立照片。','中心线半径1指标仅解释形态，不代替严格像素检测指标。',
            '同源对比度/宽度病例重复同一背景和轨迹，来源差异不能直接归因为背景复杂度。',
            '补回旧TP和真值Telea均不可部署，结果依赖邻域；不能视为实际可学收益或误差上下界。',
            'R2双极旁带是人为探针构造，不证明真实照片划痕都具有此形态。'])
    d.write('decision.json',decision)
    brief=dict(status='proposed_needs_separate_preregistration',question='R2中心线共有漏检是否由相邻反向旁带诱发，还是即使移去旁带仍无法从背景中识别主带？',
        necessity='现有统计区分了主体和旁带，但没有因果分离外观效应；这个区别决定是否值得改变训练绘制方式。旧细弱采样对跨绘制任务未形成完整收益，不能直接重复。',
        minimum_proposed_scope='复用12开发来源的R2峰值12组，宽度1/2×亮/暗共48病例；固定原主带像素，仅将反向旁带还原为注入前底图，做同模型配对推理。',
        main_comparison='比较相同主带真值/中心线上的检出；不比较因删除旁带而变化的全标签分母。沿用已冻结阈值。',
        decision_if_large_recovery='才进一步核查训练外观覆盖，并决定是否值得在独立训练来源构建该形态对照；不能直接用开发例训练。',
        decision_if_little_recovery='旁带不是主要解释，停止此支线；保留共同低对比/背景问题的证据，不继续为旁带调参。',
        decision_if_mixed='明确宽度/来源依赖，不把小子组作为全面成功；重新评估价值后再做任何下一步。',
        constraints='仅定位合成分布敏感性，不能证明真实划痕代表性；结果不自动授权训练或产品替换。',
        prerequisite='先查现有缓存是否已有等价单极对照；能复用则不补推理。若没有，再冻结48对输入、保护条件和资源预算。',
        budget_hint='0训练/0下载；新增推理至多48×2，不保存全量浮点分数；详细预算须另冻结。',
        training_ready=False,started=False)
    d.write('next_step_brief.json',brief)
    # Report tables use computed metrics, keeping diagnostics distinct from usable masks.
    parts=[]
    parts.append('<h1>R2 漏检诊断：共同缺口比新增退步更重要</h1>')
    parts.append(f'<p class="lead">新版漏检像素中，<strong>{share*100:.2f}%</strong> 旧版也没有检出。{z["tracks"]}条合成轨迹里，<strong>{z["both_no_tp_tracks"]}条</strong>两版都没有任何正确检出。</p>')
    parts.append('<p>本轮复用144个R2病例、12个开发来源及已有掩膜。没有训练、模型推理或下载，流程仍为检测 → 预测掩膜 → 固定Telea修复。</p>')
    parts.append('<h2>主体也漏，但总像素召回混合了不同问题</h2><table><tr><th>指标</th><th>同预算对照</th><th>成对约束候选</th></tr>')
    for key,label in [('pixel_recall_source_macro','全部可见标签像素召回'),('axis_exact_source_macro','中心轴精确像素覆盖'),('axis_radius1_source_macro','中心轴1像素邻域覆盖'),('station_coverage_source_macro','沿线位置段覆盖')]:
        parts.append(f'<tr><td>{label}</td><td>{z["arms"]["control"][key]*100:.2f}%</td><td>{z["arms"]["paired"][key]*100:.2f}%</td></tr>')
    parts.append('</table><p>R2在中心线旁加入反向明暗带。中心轴、同号主带外围、反向旁带都有真实注入像素；后两者未覆盖会降低总召回。中心轴指标用于解释，不能代替严格像素指标。</p>')
    parts.append('<table><tr><th>可见注入区域</th><th>共有漏检</th><th>候选新增漏检</th><th>候选恢复</th></tr>')
    for key,label in [('axis','生成器中心轴'),('main_side','同号主带外围'),('opposite_shoulder','反向旁带')]:
        parts.append(f'<tr><td>{label}</td><td>{z["event_parts"]["shared_miss"][key]:,}</td><td>{z["event_parts"]["lost"][key]:,}</td><td>{z["event_parts"]["gained"][key]:,}</td></tr>')
    parts.append('</table>')
    parts.append(f'<p>新增完全漏检仅{z["new_no_tp_tracks"]}条，同时恢复了原本完全漏检的{z["recovered_no_tp_tracks"]}条；另有{z["substantial_new_axis_loss_tracks"]}条中心覆盖下降至少10个百分点。新增损失主要在同号主带外围，但也有中心像素，不能全部说成无害边缘收缩。</p>')
    parts.append('<h2>低对比、宽度与来源差异</h2><table><tr><th>宽度 / 峰值 / 极性</th><th>对照中心邻域覆盖</th><th>候选中心邻域覆盖</th><th>两版完全漏检轨迹</th></tr>')
    for group,val in a['groups'].items():
        g=val['geometry']; parts.append(f'<tr><td>{html.escape(group)}</td><td>{g["arms"]["control"]["axis_radius1_source_macro"]*100:.2f}%</td><td>{g["arms"]["paired"]["axis_radius1_source_macro"]*100:.2f}%</td><td>{g["both_no_tp_tracks"]}/{g["tracks"]}</td></tr>')
    parts.append('</table><p>例如宽度2、峰值6组，候选中心覆盖约14%–16%；宽度1、峰值24组约78%–81%。宽度是生成器参数，不是可见标签的实际宽度。</p>')
    parts.append('<details><summary>全部12来源</summary><table><tr><th>来源</th><th>对照中心邻域覆盖</th><th>候选中心邻域覆盖</th><th>共同完全漏检</th></tr>')
    for sid,val in a['by_source'].items():
        g=val['geometry']; parts.append(f'<tr><td>{html.escape(sid)}</td><td>{g["arms"]["control"]["axis_radius1_source_macro"]*100:.2f}%</td><td>{g["arms"]["paired"]["axis_radius1_source_macro"]*100:.2f}%</td><td>{g["both_no_tp_tracks"]}/{g["tracks"]}</td></tr>')
    parts.append('</table><p>来源同时关联背景与轨迹，不能据此断言纹理是唯一原因；576轨迹不等于576张独立照片。</p></details>')
    parts.append('<h2>补回检出能否改善修复</h2><table><tr><th>掩膜 / 操作</th><th>平均整图MSE</th><th>比不修复更差的病例</th></tr>')
    parts.append(f'<tr><td>不修复输入</td><td>{rr["input_whole_mse"]:.6f}</td><td>—</td></tr>')
    for name,label in [('control','实际对照预测'),('paired','实际候选预测'),('restore_lost_visible','仅诊断：候选补回旧版正确检出'),('oracle_visible','仅诊断：全部准确可见标签')]:
        parts.append(f'<tr><td>{label}</td><td>{repair[name]["whole_mse"]:.6f}</td><td>{repair[name]["worse_than_input_cases"]}/144</td></tr>')
    parts.append(f'</table><p>补回旧版正确检出后，候选平均修复MSE再降{restore_gain:.2f}%；{rr["restore_changes_mask_cases"]}例掩膜改变，其中{rr["restore_vs_paired_better_cases"]}例改善、{rr["restore_vs_paired_worse_cases"]}例变差。这有局部价值，但不足以把保留约束排在共同漏检之前，也不保证能通过训练得到相同效果。</p>')
    parts.append(f'<p>全部准确标签交给Telea时，平均误差反而比不修复高{oracle_increase:.2f}%，{repair["oracle_visible"]["worse_than_input_cases"]}例变差。固定Telea不是准确掩膜下的无误差修复器；不能因此修改划痕标签。诊断掩膜不可部署，结果也不是误差上下界。</p>')
    parts.append('<h2>下一步为什么调整</h2><p>保留本轮候选的修复收益，降低“新增保留损失”的优先级。先查是否有现成的等价单极对照；如没有，再单独登记小范围的配对推理：主带像素完全不动，仅去掉反向旁带，检验中心漏检是否恢复。</p><p>这能决定该不该改变训练外观。旧实验已表明，泛泛增加细弱采样会牺牲部分短痕且没有完整跨绘制收益，因此不直接重复。R2只是合成探针，不能为追分将开发样本放入训练，也不能宣称其旁带形态代表真实素材。</p>')
    parts.append('<h2>局部图：原生256区域放大2倍</h2><p>按冻结规则选取共有漏检、新增中心损失、旁带损失等极端例和固定例；用于解释，不代表总体平均。</p>')
    for ex in d.read(d.OUT/'examples.json'):
        parts.append(f'<h3>{html.escape(ex["label"])}</h3><p>{html.escape(ex["id"])}，轨迹{ex["instance"]}</p><a href="{ex["file"]}"><img src="{ex["file"]}" alt="{html.escape(ex["label"])}"></a>')
    parts.append('<h2>核验与范围</h2><p>144输入和实例图由原冻结生成器独立重放；1152个“轨迹×工作点”用独立距离变换核验中心覆盖；288次新增诊断修复重放一致，原288次预测修复与缓存一致。先前小试两项保护未通过的判定保持原样。</p>')
    for f,label in [('plan.json','冻结诊断口径'),('analysis.json','全部分组数据'),('decision.json','结论与限制'),('next_step_brief.json','下一步必要性与最小范围'),('verification.json','核验记录')]: parts.append(f'<p><a href="{f}">{label}</a></p>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>R2漏检性质诊断</title><style>body{font:17px/1.65 system-ui;color:#21342d;background:#f6f8f5;max-width:1200px;margin:32px auto;padding:0 20px}h1,h2{line-height:1.3}.lead{font-size:22px}table{width:100%;border-collapse:collapse;background:white;margin:18px 0}th,td{padding:10px;border:1px solid #cbd8cd;text-align:left}img{width:100%;height:auto}a{color:#11624c}summary{cursor:pointer}</style>'+''.join(parts)+'</html>'
    d.store('index.html',page.encode('utf-8'))
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for key,value in attrs:
                if key in ('href','src'): assert (d.OUT/value).is_file(),value
    Links().feed(page)
    # Update current guidance; historical result files are left intact.
    path=ROOT/'docs/scratch_detector_iteration.json'; doc=d.read(path)
    assert doc==d.read(d.OUT/'iteration_before_experiment.json'),'Concurrent guidance change: merge first'
    completed=dict(id=d.OUT.name,status='completed_verified_no_training',report=rel+'/index.html',analysis=rel+'/analysis.json',
        decision_record=rel+'/decision.json',verification=rel+'/verification.json',cases=144,tracks=576,training_updates=0,
        new_model_inference_calls=0,new_real_annotations=0,previous_main_candidate_preserved=True,
        decision='候选全部FN的98.11%为共有缺口，199/576轨迹共同完全漏检；补回旧TP仅诊断性修复改善1.22%。暂不训练保留损失，优先定位R2外观敏感性。')
    doc['last_completed_diagnostic']=completed; doc['iteration_history'].append(completed)
    doc['next_iteration']=dict(status='paired_polarity_response_diagnostic_proposed',direction=brief['question'],stage=brief['minimum_proposed_scope'],
        brief=rel+'/next_step_brief.json',previous_diagnostic=rel+'/decision.json',necessity_review_completed=True,
        necessity_rationale=brief['necessity'],prerequisite=brief['prerequisite'],requires_new_real_annotations=False,
        training_ready=False,training_started=False,not_yet_executed=True,diagnostic_inputs_frozen=False,
        historical54_role='regression_only',main_candidate_preserved=True,retention_loss_priority='deferred',
        no_automatic_training=True,decision_if_supported=brief['decision_if_large_recovery'],decision_if_rejected=brief['decision_if_little_recovery'])
    doc['research_priority']['latest_mechanism_evidence']=rel+'/decision.json'
    doc['research_priority']['reason']='保留匹配多绘制与成对约束候选；当前主要缺口是共有漏检。先定位R2旁带/主带响应关系，避免未经机制判断地加保留损失或重复弱采样。'
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    policy_path=ROOT/'docs/experiment_retrospective_20261025.json'; policy=d.read(policy_path); d.write('policy_before_update.json',policy)
    policy['rules'].append(dict(id='miss_geometry_before_more_loss',rule='总体像素召回须分解为中心、主带外围及生成器特有旁带，并区分共有与新增漏检；先确认主要缺口及修复影响，再选新机制。教师不能补足自身共同漏检；固定Telea真值修复失败不得反向修改检测标签。',evidence=rel+'/decision.json'))
    policy_path.write_text(json.dumps(policy,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    md=ROOT/'docs/scratch_detection.md'; text=md.read_text(encoding='utf-8'); start=text.index('> 2026-10-26'); end=text.index('\n\n',start)
    text=text[:start]+'> 2026-10-26 最新R2漏检诊断已完成：候选FN中98.11%为两版共有；199/576合成轨迹两版完全未检出。中心邻域覆盖约52%，准确标签Telea也不保证修复改善。暂不训练保留损失，下一步先查现有等价对照，再考虑仅去旁带、固定主带像素的配对推理。报告见 `'+rel+'/index.html`。先前候选的细弱修复收益保留，小试保护条件未通过的判定不变；不新增真实标注、不改检测→修复流程。后续遵循 `docs/experiment_retrospective_20261025.json` 与 `docs/scratch_detector_iteration.json`。下文历史数字不追溯改写。'+text[end:]
    text+='\n\n## 2026-10-26：R2漏检性质诊断\n\n'
    text+='144病例、12开发来源、576轨迹；零训练、零模型推理。共同FN148125像素，候选丢失旧TP2859、恢复982；候选全部FN的98.1064%为共有。中心半径1覆盖52.7698%→52.1402%，共同零TP轨迹199，新增零TP2、恢复零TP3；新增中心覆盖下降至少10个百分点8条。中心及主带共同漏检仍存在，不能只把低总召回解释为旁带少覆盖。\n\n'
    text+='候选Telea MSE0.344115；诊断性补回旧版正确检出后0.339932，下降1.2157%，68例改善19例变差。完整可见真值Telea MSE0.649644，高于不修复0.596076约8.99%，61/144例变差。诊断掩膜不可部署，既不是可学收益保证也不是误差界；不改变检测真值。\n\n'
    text+='此前细弱采样仅改善部分指标并损伤短痕，未有完整跨绘制收益；本轮不重复该训练。后续候选是最小旁带开关对照：先查缓存等价实验，若缺失另登记12来源×两宽度×两极性、峰值12共48对；只还原反向旁带，主带输入及评价标签完全相同。结果仅判断合成外观敏感性，不证明真实代表性。\n'
    md.write_text(text,encoding='utf-8')
    d.write('completion.json',dict(status='completed_verified',report='index.html',script_sha256=d.sha(__file__),
        visual_examples_inspected=[x['file'] for x in d.read(d.OUT/'examples.json')],static_links_valid=True,browser_layout_verified=False,
        updated_docs={str(f):d.sha(f) for f in (path,policy_path,md)},output_bytes_before_record=d.size()))
    print('COMPLETE',d.size(),'bytes',flush=True)


if __name__=='__main__': main()
