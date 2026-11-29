"""Post-hoc review of verified outputs following the user's repair-first objective."""
import json, math, shutil
from scripts.diagnostics import native_point_workpoints as e
from scripts.diagnostics.experiment_preflight import check

OUT=e.ROOT/'artifacts/evaluations/native_point_repair_objective_review_20261029'

def main():
    assert not OUT.exists()
    p=e.frozen()
    assert e.read(e.OUT/'delivery_verification.json')['status']=='passed'
    assert e.sha(e.OUT/'records.jsonl')==e.read(e.OUT/'verification.json')['records_sha256']
    plan=dict(p['plan'])
    plan.update(question='Under the user-requested repair-first objective, which existing workpoints merit visual comparison?',
        decision_if_supported='Retain repair-first research candidates for visual review; detection recall is diagnostic, not a stand-alone veto.',
        decision_if_rejected='Retain failures; do not infer model incapacity or automatically launch training.',
        necessity='User explicitly prioritizes restoration quality after seeing recall-guarded results. Reuse existing verified scores; no new compute experiment is necessary.',
        cache_inputs=[str((e.OUT/'records.jsonl').relative_to(e.ROOT))],
        stop_conditions=['Cached scalar review only; no model calls, new thresholds, training or default changes.'],
        output_directory=str(OUT.relative_to(e.ROOT)))
    errors=check(plan);assert not errors,errors
    e.write(OUT/'plan.json',plan)
    e.write(OUT/'preflight.json',dict(status='passed',errors=errors))
    e.write(OUT/'protocol.json',dict(status='post_hoc_user_directed_objective_change',
        user_instruction='我觉得我们应该以修复效果为目标',
        primary='Source-macro full-image repair MSE on all native mixed cases, with matched and held-out appearances included. Equal source weighting; same frozen condition frequencies.',
        secondary='Visible-damage and point repair error, normal-proxy change, sparse/dense slices, source regressions, legacy line repair; input/no-op reference. Precision/recall are explanatory metrics.',
        decision='Rank numerical candidates; retain the expanded .80/.95 repair tradeoff for visual review if not dominated. No visual-quality or real-photo superiority claim.',
        limitation='Objective changed after prior results were observed. This does not retroactively pass old gates or establish independent generalization.',
        source_record_sha256=e.sha(e.OUT/'records.jsonl')))
    rows=[json.loads(s) for s in (e.OUT/'records.jsonl').read_text().splitlines()]
    curves={};checks=0
    for arm in e.ARMS:
        for t in e.THRESHOLDS:
            rr=[r for r in rows if r['arm']==arm and r['threshold']==t]
            mixed=[r for r in rr if r['kind']=='native_v2' and r['condition'] in ('line_then_spot','spot_then_line')]
            assert len(mixed)==288
            parts={'all_mixed':mixed,'sparse':[r for r in mixed if r['density']=='sparse'],
                'dense':[r for r in mixed if r['density']=='dense']}
            parts.update({s:[r for r in rr if e.old.belongs(r,s)] for s in
                ['matched_mixed','heldout_mixed','legacy_line','matched_control','matched_spot_only','heldout_spot_only']})
            stats={s:e.old.metrics.summarize(v) for s,v in parts.items()}
            # Independent full-image aggregation from per-image integer SSE, equal by source.
            for s,entries in parts.items():
                sources=sorted({r['source_id'] for r in entries})
                values=[]
                for sid in sources:
                    src=[r for r in entries if r['source_id']==sid]
                    value=math.fsum(r['regions']['full']['sse']/(3*r['regions']['full']['pixels']) for r in src)/len(src)
                    assert math.isclose(value,stats[s]['per_source'][sid]['full_mse'],abs_tol=1e-10)
                    values.append(value);checks+=1
                assert math.isclose(math.fsum(values)/len(values),stats[s]['macro']['full_mse'],abs_tol=1e-10)
                checks+=1
            curves[f'{arm}@{t}']=stats
    e.write(OUT/'analysis.json',curves)
    base=curves['expanded@0.39']['all_mixed'];comparison={}
    for t in [.8,.95]:
        stat=curves[f'expanded@{t}']['all_mixed'];wins=[];losses=[]
        for sid,v in stat['per_source'].items():
            delta=v['full_mse']-base['per_source'][sid]['full_mse']
            (wins if delta<0 else losses).append(dict(source_id=sid,full_mse_delta=delta))
        comparison[str(t)]=dict(full_mse_reduction=1-stat['macro']['full_mse']/base['macro']['full_mse'],
            improving_sources=len(wins),non_improving_sources=losses,
            versus_equal_threshold_control=1-stat['macro']['full_mse']/curves[f'control@{t}']['all_mixed']['macro']['full_mse'])
    ranking=sorted(curves,key=lambda k:curves[k]['all_mixed']['macro']['full_mse'])
    decision=dict(status='completed_verified_repair_first_reassessment',primary_ranking=ranking,
        prioritized_visual_candidates=['expanded@0.8','expanded@0.95'],comparisons=comparison,
        conclusion='Expanded .95 has lowest full-image MSE in the sampled grid; .80 has less visible-damage residual. Both deserve repair-quality review despite recall loss. No single numerical metric establishes visual quality.',
        no_training=True,model_inference_calls=0,product_default_changed=False,
        old_gates_unchanged=True,new_blind_test=False,visual_review_performed=False)
    e.write(OUT/'decision.json',decision)
    table=''
    for key in ['line@0.39','control@0.95','expanded@0.39','expanded@0.8','expanded@0.95']:
        m=curves[key]['all_mixed']['macro']
        table+=f'<tr><td>{key}</td><td>{m["full_mse"]:.3f}</td><td>{m["any_mse"]:.2f}</td><td>{m["spot_mse"]:.2f}</td><td>{m["normal_proxy_mse"]:.3f}</td></tr>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>以修复效果为目标的重新评价</title><style>body{font:17px/1.7 system-ui;max-width:1000px;margin:40px auto;padding:0 20px;color:#253348}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd}th{background:#eef3f7}a{color:#1464a0}</style><h1>以修复效果为目标，重新评价现有候选</h1><p>2026-10-29 · 用户调整目标后的事后分析 · 复用已有结果，无新推理或训练</p><p>最终目标是破损减少、内容保真、正常区域少被误改。召回率用于解释残留，不能单独否决实际修复更好的候选。上一轮保护条件及失败结论保留，本页使用新目标重新排序，不改写历史。</p><h2>全部混合场景的来源宏平均</h2><p>12个历史开发来源，288个混合逻辑条件，包含匹配与外观留出；所有误差越低越好。未处理输入整图MSE为135.328。本表范围比上一轮只列匹配混合更广，数值不能直接混用。</p><table><tr><th>权重／阈值</th><th>整图MSE</th><th>可见破损MSE</th><th>点区域MSE</th><th>正常代理MSE</th></tr>'''+table+'''</table><p>0.95是当前五点网格中整图误差最低的570来源设置；0.80对可见破损修复更好，而正常区域误改更多。两者进入效果复核优先名单，召回下降不再自动淘汰。</p><h2>尚不能下的结论</h2><p>整图MSE可能偏向大面积背景，破损区误差也不能完整代表人脸、纹理、接缝及视觉伪影。当前只重算已保存数值，尚未进行这两个阈值的输出图目视比较，不宣布真实照片质量提升或切换应用默认。历史开发集不是独立盲测。</p><p><a href="analysis.json">各场景、各来源结果</a> · <a href="decision.json">新目标下的判断</a> · <a href="protocol.json">范围和口径</a> · <a href="verification.json">核验记录</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf8')
    e.write(OUT/'verification.json',dict(status='passed',source_record_sha256=e.sha(e.OUT/'records.jsonl'),
        independent_full_mse_checks=checks,old_records_modified=False,new_inference_calls=0))
    statepath=e.ROOT/'docs/scratch_detector_iteration.json';timeline=e.ROOT/'docs/scratch_detection.md'
    policy=e.ROOT/'docs/experiment_retrospective_20261025.json'
    for src in [statepath,timeline,policy]:shutil.copy2(src,OUT/('before_'+src.name))
    state=e.read(statepath)
    entry=dict(id=OUT.name,status=decision['status'],completed_date='2026-10-29',
        report=str((OUT/'index.html').relative_to(e.ROOT)),decision_record=str((OUT/'decision.json').relative_to(e.ROOT)),
        verification=str((OUT/'verification.json').relative_to(e.ROOT)),training_updates=0,model_inference_calls=0,
        product_default_changed=False,visual_candidates=decision['prioritized_visual_candidates'])
    state['policy']['primary_objective']='最终修复效果：残留破损、内容保真、正常区误改和伪影；检测精确率／召回用于解释，不作独立硬否决。'
    state['policy']['latest_objective_instruction']='用户2026-10-29：我觉得我们应该以修复效果为目标'
    state['last_completed_diagnostic']=entry;state['iteration_history'].append(entry)
    state['repair_first_priority']=dict(candidates=decision['prioritized_visual_candidates'],status='pending_visual_quality_review',
        evidence=entry['decision_record'],product_default_changed=False)
    state['next_iteration']['repair_objective_priority']=state['repair_first_priority']
    statepath.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    pol=e.read(policy);pol['rules'].append(dict(id='repair_outcome_primary_20261029',
        rule=state['policy']['primary_objective']+' 整图与破损区误差、分来源退步及视觉核验共同评价；不得只靠低整图MSE或高召回判断质量。旧冻结门槛不回改，改目标后的复评注明事后性质。',
        source=state['policy']['latest_objective_instruction'],evidence=entry['decision_record']))
    policy.write_text(json.dumps(pol,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    with timeline.open('a',encoding='utf8') as f:
        f.write('\n\n## 2026-10-29：用户明确以修复效果为目标后的重新评价\n\n用户指出最终应以修复效果为目标。召回／精度改为诊断量，不再独立否决实际修复改善；最终同时看残留、正常区误改、内容保真和伪影。原冻结实验及门槛保留，本轮是用户调整目标后的事后重新评价，无新推理或训练。\n\n将12来源的全部288个混合条件（含匹配及外观留出）按来源等权汇总：570模型0.39/0.80/0.95整图MSE30.2134/15.8939/14.0282，可见破损MSE347.9064/329.1096/384.5664，正常代理MSE19.0039/4.9792/1.1959。0.95整图最好，0.80破损区更好，两者保留为效果目视复核优先候选，不能因召回下降全部淘汰。未处理输入整图MSE135.3285；8来源同0.95为14.9587。\n\n尚未目视检查这两个新阈值输出，不宣布视觉或真实泛化改善，也不自动接入默认。新汇总含外观留出，不能与上轮仅匹配混合数值混用。完整分场景／分来源、核验及限制见`artifacts/evaluations/native_point_repair_objective_review_20261029/index.html`。\n')
    e.write(OUT/'completion.json',dict(status='completed_verified',model_inference_calls=0,training_updates=0,
        product_default_changed=False,files={q.name:e.sha(q) for q in OUT.iterdir() if q.is_file()}))
    print(json.dumps(decision,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
