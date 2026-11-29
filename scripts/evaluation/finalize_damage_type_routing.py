"""Verify report panels and record the bounded routing decision."""
from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path
import ast
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import damage_type_routing as exp
OUT=exp.OUT
read,write,sha,rel,image=exp.read,exp.write,exp.sha,exp.rel,exp.image


def finalize():
    import cv2
    import numpy as np
    from PIL import Image
    p=exp.frozen();v=read(OUT/'verification.json')
    assert v['status']=='passed' and not (OUT/'completion.json').exists()
    for name,digest in v['hashes'].items():assert sha(OUT/name)==digest
    a,d,interpretation=(read(OUT/n) for n in ('analysis.json','decision.json','interpretation.json'))
    recipe=read(OUT/'research_recipe.json')
    for cfg in (recipe['line_detector_config'],recipe['point_detector_config']):
        assert sha(Path(cfg['checkpoint']))==cfg['checkpoint_sha256']
        assert sha(Path(cfg['protocol']))==cfg['protocol_sha256']
    _,_,_,points,lines=exp.load_context()
    rows=read(OUT/'evaluation_records.json');index={(r['arm'],r['kind'],r['id']):r for r in rows}
    boards=read(OUT/'boards.json');panels=0
    for item in boards:
        path=ROOT/item['path'];assert sha(path)==item['sha256']
        board=np.asarray(Image.open(path).convert('RGB'));assert board.shape==(1738,1572,3)
        kind,rid=item['kind'],item['case_id'];row=index['line',kind,rid]
        x=image(ROOT/row['input_path'])
        clean=x if kind=='point_control' else image(ROOT/points[rid]['clean_path']) if kind=='point' else image(lines[rid]['clean_path'])
        assert np.array_equal(board[78:590,10:522],x)
        assert np.array_equal(board[78:590,1050:1562],clean);panels+=2
        for i,arm in enumerate(exp.ARMS):
            mask=image(ROOT/index[arm,kind,rid]['mask']['path'],True)
            repair=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
            left=10+520*i
            assert np.array_equal(board[1194:1706,left:left+512],repair);panels+=1
    notes=[
        'photo-0743：两种组合都大幅减少暗点；筛选后仍有部分残点，与底图仍不完全一致。',
        'photo-0649：密集暗点修复收益明显，两种组合目视差别较小；不可凭此训练图认定留出可靠。',
        'photo-0110：人像及地面暗点减少；筛选后左下较大区域残点较多，说明过滤也损失有效候选。',
        'photo-0704：两种组合均有棕色破损残留；筛选没有解决此类弱色损伤漏检。',
        '留出image-007 medium：主要亮色破损仍有残留，屋瓦树枝处的新增候选在筛选后仍然存在。',
        '留出image-272 medium：树叶屋瓦地面纹理被选中，简单形状规则后仍保留大量此类候选。',
        'image-272底图：直接合并与形状筛选均会选中手写数字、树叶和地砖，修复使部分结构细节变平。',
        '线状第一例：三组均保留原线状检出；两种组合在屋顶与树枝周边增加候选，存在额外细节改动。',
    ]
    write(OUT/'visual_review.json',{'status':'reviewed','method':'All eight PNG boards inspected with local view_image; no browser rendering test.',
        'native_image_and_repair_panels_verified':panels,'observations_are_not_annotations':True,
        'layout':'Chinese titles and all nine panels visible; no clipping observed.',
        'boards':[dict(id=b['id'],sha256=b['sha256'],observation=n) for b,n in zip(boards,notes)]})
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.links=[]
        def handle_starttag(self,tag,attrs):
            self.links.extend(value for key,value in attrs if key in ('src','href'))
    links=Links();links.feed((OUT/'index.html').read_text(encoding='utf-8'))
    for name in links.links:assert (OUT/name).is_file(),name
    script_paths=[ROOT/'scripts/evaluation'/name for name in ('damage_type_routing.py','verify_damage_type_routing.py','report_damage_type_routing.py','finalize_damage_type_routing.py')]
    for path in script_paths:
        source=path.read_text(encoding='utf-8');ast.parse(source)
        assert all(line.rstrip()==line for line in source.splitlines())
    iteration_path=ROOT/'docs/scratch_detector_iteration.json';policy_path=ROOT/'docs/experiment_retrospective_20261025.json'
    iteration,policy=read(iteration_path),read(policy_path)
    assert iteration==read(OUT/'iteration_before.json')
    assert policy==read(OUT/'policy_before.json')
    main_before=deepcopy(iteration['current_iteration_candidate']);stop_before=deepcopy(policy['latest_user_direction_decision'])
    r,u,b=(a[arm]['heldout'] for arm in ('routed','union','line'))
    entry={'id':OUT.name,'status':'completed_verified_limited_routing_gain_not_promoted','completed_date':'2026-10-27',
        'report':rel(OUT/'index.html'),'analysis':rel(OUT/'analysis.json'),'decision_record':rel(OUT/'decision.json'),
        'verification':rel(OUT/'verification.json'),'interpretation':rel(OUT/'interpretation.json'),
        'recipe':rel(OUT/'research_recipe.json'),'training_updates':0,'new_neural_inference_calls':0,'downloads':0,
        'rule_selection_sources':4,'heldout_sources':12,'rule_candidates':9,'selected_rule':d['rule'],
        'evaluation_conditions':660,'passes_all_frozen_gates':d['all_gates_passed'],
        'point_recall':r['source_macro_recall'],'point_evaluable_precision':r['pixel_precision'],
        'point_mse_reduction_vs_line':interpretation['point_mse_reduction_vs_line'],
        'retained_extra_point_tp_vs_union':d['retained_extra_point_tp_vs_union'],
        'line_recall':a['routed']['line']['source_macro_recall'],'line_precision':a['routed']['line']['precision'],
        'control_fpr_reduction_vs_union':interpretation['control_fpr_reduction_vs_union'],
        'failed_guards':[key for key,passed in d['checks'].items() if not passed],
        'historical54_evaluated':False,'product_default_changed':False,'automatic_followup':False}
    assert not any(x['id']==entry['id'] for x in iteration['iteration_history'])
    iteration['updated']='2026-10-27';iteration['iteration_history'].append(entry)
    iteration['last_completed_experiment']=entry;iteration['last_completed_diagnostic']=entry
    iteration['retained_research_experiments'].append(entry)
    iteration.setdefault('retained_routing_recipes',[]).append({'id':OUT.name,'recipe':rel(OUT/'research_recipe.json'),
        'status':'research_comparison_only_not_default','report':rel(OUT/'index.html'),
        'reason':'保留两权重分工和简单形状过滤的有限收益证据；最终线状精确率与修复保护未过，不能作为默认组合。'})
    iteration['next_iteration']={'status':'routing_diagnostic_complete_no_automatic_followup',
        'reason':'冻结原线状权重保住召回；点状新增候选仍污染最终精确率和修复。简单面积/形状筛选不足，停止本轮规则网格扩展。',
        'candidate_direction':'若后续继续，应先提出能利用图像上下文区分正常纹理与损伤的新机制；不是继续在留出集调面积阈值。尚未启动。',
        'training_ready':False,'training_started':False,'no_automatic_training':True,'no_automatic_analysis':True,
        'main_candidate_preserved':True,'product_default_changed':False,'stopped_weak_longline_direction_remains_stopped':True}
    iteration['research_priority']['latest_routing_evidence']=rel(OUT/'interpretation.json')
    policy['rules'].append({'id':'frozen_expert_weights_do_not_preserve_combined_precision',
        'rule':'保留原模型权重和原掩码只能保证已有检出不被删除，不能保证合并结果精确率或修复质量。类别分工必须评估新增候选的误改；几何紧凑不等于破损语义。规则只从训练来源选择并先锁定，禁止用合成真值代替实际类别选择器。',
        'evidence':rel(OUT/'interpretation.json')})
    policy['last_applied_experiment']=rel(OUT/'decision.json');policy['last_applied_diagnostic']=rel(OUT/'verification.json')
    assert iteration['current_iteration_candidate']==main_before and policy['latest_user_direction_decision']==stop_before
    doc=ROOT/'docs/scratch_detection.md';original=doc.read_text(encoding='utf-8');doc_before_sha=sha(doc)
    title='# 自动划痕检测\n\n';heading='## 2026-10-27 两份权重按候选形状分工'
    assert original.startswith(title) and heading not in original
    banner='> 2026-10-27 两份权重分工回放完成：4训练来源选择9套形状规则之一，锁定后评估12留出来源。点状召回0.28%→41.67%，点状MSE下降46.07%；线状召回保留，但最终线状精确率94.87%→39.73%。过滤仅将直接合并的底图候选率降低8.25%，不足接入。报告：`artifacts/evaluations/damage_type_routing_20261027/index.html`。无训练、无新模型推理、无下载，默认不变，不自动扩展规则。\n\n'
    addition='''
## 2026-10-27 两份权重按候选形状分工

为验证不同破损类别使用不同权重，复用冻结原线状模型和点状小样本分支的既有预测，比较原线状、直接并集、筛选点状组件后并集三组。原线状掩码完整保留；点状掩码的8连通组件按面积/跨度/长宽比/填充率筛选。路由函数只读取两份预测掩码，不读取真值或参考底图。最终掩码固定Telea半径3。

规则预设9种，仅4训练来源12张损伤图及4底图用于选择。训练侧保留新增正确像素≥70%、底图候选率≤0.2%后，按来源宏平均F0.5选中面积≤256、跨度≤32、长宽比≤3、填充率≥0.2；写入哈希锁定，再评估既有12留出来源。未做留出规则搜索。

| 留出指标 | 原线状 | 直接合并 | 形状筛选后合并 |
|---|---:|---:|---:|
| 点状来源宏平均召回 | 0.28% | 44.20% | 41.67% |
| 点状可评区域精确率 | 38.40% | 51.26% | 54.36% |
| 点状Telea MSE | 951.0320 | 505.0910 | 512.8888 |
| 未注入区域MSE | 0.0960 | 20.0383 | 17.6630 |
| 无新增损伤底图候选率 | 0.0091% | 0.7732% | 0.7095% |
| 线状回归召回 | 88.45% | 89.88% | 89.28% |
| 线状回归精确率 | 94.87% | 34.60% | 39.73% |
| 线状Telea全图MSE | 1.2479 | 15.7848 | 14.1254 |

形状筛选保留直接合并95.04%的新增正确点状像素，点状精确率提高3.09个百分点；底图候选率只下降8.25%，未注入MSE只下降11.85%。保留局部收益，但预设精确率、误改与线状修复保护未通过。不能把“原权重未改变”解释为“最终组合质量不变”。本轮规则网格结束，不自动扩大搜索或训练路由器；默认仍不变。

独立SciPy连通组件实现复核9套规则；660条预测/Telea指标和来源宏平均核验通过，原线状掩码全部保留。全部8组对照图已目视检查。无新训练、神经网络推理、下载或概率缓存。既有12来源曾反复使用，不称盲测；合成几何标签不是真实损伤语义真值，底图候选率也不是人审正常区误检率。点状512旧图与线状原生512图分开统计，不跨域合并指标。

报告及可复现研究组合配置：`artifacts/evaluations/damage_type_routing_20261027/`。这只是简单形状分工的有限结果，不否定其它类别选择方法；后续若继续须先解释新机制如何区分正常纹理与破损，不再仅凭紧凑形状追加选区。
'''
    # All checks completed before mutating the experiment index.
    iteration_path.write_text(json.dumps(iteration,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    policy_path.write_text(json.dumps(policy,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    doc.write_text(title+banner+original[len(title):]+addition,encoding='utf-8')
    write(OUT/'delivery_verification.json',{'status':'passed','local_links_checked':len(links.links),
        'native_panels_verified':panels,'boards_reviewed':len(boards),'html_browser_render_tested':False,
        'script_syntax_and_whitespace_checked':True,'main_candidate_preserved':True,'user_stop_preserved':True,
        'doc_before_sha256':doc_before_sha,'docs_after':{rel(q):sha(q) for q in (iteration_path,policy_path,doc)}})
    completion={'status':'completed_verified_retained_not_promoted','report':rel(OUT/'index.html'),
        'training_updates':0,'neural_inference_calls':0,'downloads':0,'default_changed':False,'automatic_followup':False,
        'bytes_before_completion':sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file()),
        'disk_free_bytes':shutil.disk_usage(ROOT).free,
        'files':{name:sha(OUT/name) for name in ('protocol.json','selection.json','analysis.json','decision.json','interpretation.json',
            'verification.json','evaluation_records.json','research_recipe.json','boards.json','visual_review.json','delivery_verification.json','index.html')},
        'scripts':{rel(q):sha(q) for q in script_paths}}
    write(OUT/'completion.json',completion);exp.frozen()
    print(json.dumps({'status':completion['status'],'new_output_MB':sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())/1e6,
        'point_MSE_reduction_pct':100*interpretation['point_mse_reduction_vs_line'],'controls_reduction_pct':100*interpretation['control_fpr_reduction_vs_union']},ensure_ascii=False))


if __name__=='__main__':finalize()
