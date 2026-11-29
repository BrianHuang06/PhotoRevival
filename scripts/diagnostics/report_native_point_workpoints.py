"""Record partial benefits separately from failed frozen acceptance gates."""
import json, shutil
from scripts.diagnostics import native_point_workpoints as e

def main():
    e.frozen(); assert e.read(e.OUT/'delivery_verification.json')['status']=='passed'
    a=e.read(e.OUT/'analysis.json'); base=a['expanded']['0.39']['matched_mixed']['macro']
    tradeoffs=[]
    for t in e.THRESHOLDS:
        m=a['expanded'][str(t)]['matched_mixed']['macro']
        tradeoffs.append(dict(threshold=t,point_recall=m['spot_selection'],precision=m['precision'],
            full_mse=m['full_mse'],point_mse=m['spot_mse'],outside_mse=m['outside_support_mse'],
            full_reduction=1-m['full_mse']/base['full_mse'],point_reduction=1-m['spot_mse']/base['spot_mse'],
            heldout_recall=a['expanded'][str(t)]['heldout_mixed']['macro']['spot_selection']))
    result=dict(status='completed_verified_partial_repair_gain_no_qualified_workpoint',expanded_tradeoffs=tradeoffs,
        conclusion='Higher thresholds substantially reduce false-edit cost but lose point detection, especially held-out appearance. No sampled single-model threshold meets frozen recall and legacy-line protection.',
        limitations=['Twelve historical development sources, not a new blind test.',
            'Five discrete thresholds do not rule out every intermediate threshold.',
            'Single-model curves only: newly thresholded unions were not evaluated. No conclusion that all routing or union recipes fail.',
            'Failure of joint gates does not prove architecture or data are incapable; no automatic justification for a refinement head.',
            'Fallback .39 in selection.json is not a recommended or passing threshold. Zero fallback improvements in decision.json do not erase other thresholds partial benefits.'],
        next_action='Close the bounded threshold check; retain curves and partial gains. No automatic extra sweep or training.',
        training_updates=0,product_default_changed=False)
    e.write(e.OUT/'interpretation.json',result)
    tr=''.join(f'<tr><td>{r["threshold"]}</td><td>{r["point_recall"]:.2%}</td><td>{r["precision"]:.2%}</td><td>{r["full_mse"]:.3f}</td><td>{r["point_mse"]:.2f}</td><td>{r["outside_mse"]:.3f}</td><td>{r["heldout_recall"]:.2%}</td></tr>' for r in tradeoffs)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>工作点检查结论</title><style>body{font:17px/1.7 system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#263342}table{border-collapse:collapse;width:100%;font-size:15px}th,td{padding:10px;border-bottom:1px solid #ddd;text-align:right}th{background:#eef3f7}h1{font-size:28px}a{color:#1265a8}</style><h1>570 来源模型：阈值可以减轻误修，但未保住全部检出</h1><p>2026-10-29 · 已完成且核验通过 · 无训练／无默认替换</p><p>冻结三份权重、五个阈值，评估12个历史开发来源的876个逻辑条件。共1584次模型推理、13140条固定Telea修复计分。没有按效果换图或扩大阈值网格。</p><h2>570来源模型的实际取舍</h2><table><tr><th>阈值</th><th>匹配点召回</th><th>整体精度</th><th>整图MSE</th><th>点区域MSE</th><th>未注入MSE</th><th>外观留出点召回</th></tr>'''+tr+'''</table><p>0.60、0.80均有实际修复收益；0.95的整图误差更低，但点区域误差反而高于0.39。不能只看整图均值。所有指标按来源等权，未注入区域只是正常代理。</p><h2>判断</h2><p>在本轮五个阈值中，没有单模型工作点同时满足共同点召回底线约93.15%及旧线状精度／召回保护。提高阈值带来的修复改善与漏检增加同时保留，不将回退值0.39解释为合格推荐。原线状权重、570来源权重和应用默认均保留。</p><p>这只是有限阈值诊断：未检查所有中间阈值，也未重做调整阈值后的双模型并集；不能据此宣称所有组合无效或必须换架构。历史12来源仍是开发集，软斑是外观留出，不是独立真实盲测。</p><h2>核验与下一步</h2><p>2628条历史0.39记录的掩码、修复图哈希和整数误差全部一致；独立汇总核对101790个来源及宏平均字段。当前关闭这一轮阈值检查，不自动追加扫参或精修头训练。</p><p><a href="index.html">三模型完整数值表</a> · <a href="interpretation.json">结论与限制</a> · <a href="protocol.json">冻结协议</a> · <a href="aggregate_verification.json">独立核验</a></p></html>'''
    (e.OUT/'review.html').write_text(page,encoding='utf8')
    statepath=e.ROOT/'docs/scratch_detector_iteration.json';docpath=e.ROOT/'docs/scratch_detection.md'
    shutil.copy2(statepath,e.OUT/'iteration_before_workpoint_review.json')
    shutil.copy2(docpath,e.OUT/'scratch_detection_before_workpoint_review.md')
    state=e.read(statepath)
    entry=dict(id='native_point_workpoints_20261029',status=result['status'],completed_date='2026-10-29',
        report=str((e.OUT/'review.html').relative_to(e.ROOT)),decision_record=str((e.OUT/'interpretation.json').relative_to(e.ROOT)),
        verification=str((e.OUT/'delivery_verification.json').relative_to(e.ROOT)),training_updates=0,
        model_inference_calls=1584,repair_records=13140,product_default_changed=False,
        next_action=result['next_action'],limitations=result['limitations'])
    state['updated']='2026-10-29';state['last_completed_diagnostic']=entry;state['iteration_history'].append(entry)
    state['latest_workpoint_diagnostic']=entry
    state['next_iteration']['latest_workpoint_check']=str((e.OUT/'interpretation.json').relative_to(e.ROOT))
    statepath.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    with docpath.open('a',encoding='utf8') as f:
        f.write('\n\n## 2026-10-29：三份固定权重的有限工作点检查\n\n原线状、8来源、570来源各检查0.20/0.39/0.60/0.80/0.95五个预设阈值。复用12历史开发来源、876逻辑条件，完成1584次推理及13140条Telea半径3计分。协议先冻结，既有实验未改写，无训练、下载或默认替换。\n\n570模型阈值0.39→0.60：匹配点召回94.74%→92.26%，精度52.60%→62.97%，整图MSE30.3874→20.2523，点区域MSE367.5225→328.1305，未注入MSE20.8622→11.5941；外观留出点召回55.58%→46.40%。0.80整图MSE13.6701、点MSE301.6259，但匹配点召回87.95%、外观留出35.80%。保留明显修复收益与漏检代价。\n\n两候选均无单模型阈值同时满足共同点召回底线93.15%和原线状召回／精度保护。selection中的0.39仅为无合格候选时的回退，不是通过门槛；decision中的回退零收益不代表其它阈值没有局部收益。没有改门槛推广候选。仅检查五个离散点，未重做变阈值后的双模型并集，不能否定所有阈值、融合或模型能力。\n\n2628条历史基线记录及其来源汇总完全重现；独立核对101790个来源／宏平均字段。首次独立核验完成检查后因completion独占写入保护报错，原记录保留，另用delivery_verification记录最终通过。关闭本轮，不自动扩大网格或训练精修头；停止的弱长线与局部加权决定保持。报告：`artifacts/evaluations/native_point_workpoints_20261029/review.html`。\n')
    e.write(e.OUT/'review_delivery.json',dict(status='passed',files={n:e.sha(e.OUT/n) for n in ['review.html','interpretation.json','delivery_verification.json']},
        current_state_sha256=e.sha(statepath),timeline_sha256=e.sha(docpath),defaults_changed=False))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
