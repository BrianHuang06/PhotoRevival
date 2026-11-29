"""Bounded, source-macro workpoint diagnosis; no training or default changes."""
from pathlib import Path
import argparse, collections, json, time, shutil, html
import numpy as np
from scripts.evaluation import evaluate_native_point_coverage as old
from scripts.diagnostics.experiment_preflight import check

ROOT = old.ROOT
OUT = ROOT / 'artifacts/evaluations/native_point_workpoints_20261029'
THRESHOLDS = [.20, .39, .60, .80, .95]
ARMS = ['line', 'control', 'expanded']
read, write, sha = old.read, old.write, old.sha

def freeze():
    assert not OUT.exists()
    prior = old.exp.frozen()
    rows = old.manifest()
    cfg = old.configs()
    roles = prior['source_roles']
    assert set(r['source_id'] for r in rows) == set(roles['selection'])
    plan = dict(schema='scratch-experiment-plan-v1', stage='diagnostic',
        question='Can existing point detectors reduce false edits at retained point recall with one bounded global threshold check?',
        decision_if_supported='Retain a calibrated research recipe; no default replacement; compare equally calibrated control.',
        decision_if_rejected='Close this five-threshold check; no automatic training, erosion, routing or wider sweep.',
        hypothesis_evidence=['artifacts/evaluations/native_point_coverage_pilot_20261027/decision.json',
            'artifacts/evaluations/native_point_local_constraint_review_20261027/decision.json'],
        necessity='New binary weights retained inherited .39. Determine whether costly false positives have separable scores before any new training. This is a new authorized diagnostic, not a rewrite of prior failed gates.',
        pipeline='detect_then_repair',new_real_annotations=False,historical54_role='regression_only',
        teacher_is_ground_truth=False,source_lineage_check='Reuse frozen native512 and legacy development inputs; verify pixel hashes; twelve previously observed sources.',
        label_semantics='Visible synthetic injection only; native uncertainty ignored. Normal proxy is not real-photo clean truth.',
        sources=roles,sources_verified_against_manifest=True,overwrite_historical_outputs=False,
        runs=[],run_count=0,total_updates=0,cache_inputs=[str(Path(c['checkpoint']).relative_to(ROOT)) for c in cfg.values()],
        resources=dict(estimated_new_bytes=60000000,max_new_bytes=100000000,minimum_free_bytes=5000000000,
            cache_retention='Streaming scores; scalar records and 4 fixed visual examples only. No float maps or new weights.'),
        stop_conditions=['Fixed 3 weights x5 thresholds x876 logical conditions; no expansion.',
            'Stop on nonfinite output, hash mismatch, baseline replay mismatch, >100MB outputs or <5GB free.'],
        output_directory=str(OUT.relative_to(ROOT)))
    errors = check(plan)
    assert not errors, errors
    protocol = dict(thresholds=THRESHOLDS,models=cfg,rows=rows,plan=plan,
        selection='Use matched mixed development only; for control/expanded require common point recall floor=min(their .39 recalls)-.01. Require legacy recall >=original line .39 minus .01 and precision minus .005. Choose smallest matched full MSE; tie choose higher threshold. If none, retain .39 as fallback, not a passing selection.',
        gates=dict(full_mse_reduction=.10,outside_mse_reduction=.10,point_mse_max_increase=.01,
            improving_sources=8,heldout_point_recall_max_drop=.01,slice_full_mse_max_increase=.01),
        rationale='10% reduction is a material diagnostic gain relative to measured false-edit cost; one percentage point recall loss caps shrinkage, 1% repair slack protects slices. Engineering gates, not statistical significance.',
        evaluation_scope='All 12 historical development sources; soft_pit is held-out appearance only, not an independent blind test. No54, real annotations, training or deployment.',
        references={str(Path(__file__).resolve().relative_to(ROOT)):sha(__file__),
            **{str(Path(c['checkpoint']).relative_to(ROOT)):c['checkpoint_sha256'] for c in cfg.values()}},
        prior_protocol_sha256=sha(old.OUT/'protocol.json'))
    write(OUT/'plan.json',plan);write(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'))
    write(OUT/'preflight.json',dict(status='passed',errors=errors))
    print('Frozen 1584 model calls, 13140 scored conditions, five thresholds.',flush=True)

def frozen():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    for path,h in p['references'].items(): assert sha(ROOT/path)==h,path
    old.exp.frozen()
    return p

def run():
    import torch, cv2
    from photo_revival import detector_zoo_models as models
    p=frozen();old.exp.configure()
    assert not (OUT/'started.json').exists()
    write(OUT/'started.json',dict(time=time.time(),gpu=torch.cuda.get_device_name(0)))
    groups=collections.defaultdict(list)
    for r in p['rows']:groups[r['input_pixel_sha256']].append(r)
    historical={(r['arm'],r['id']):r for r in read(old.OUT/'evaluation_records.json')}
    count=baseline=0;started=time.time(); hist={}; audit=[]
    with (OUT/'records.jsonl').open('w',encoding='utf8') as f:
        for arm,cfg in p['models'].items():
            model=old.exp.load_model(cfg['checkpoint'])
            for idx,(key,rr) in enumerate(groups.items()):
                x=old.load(rr[0],False);assert old.digest(x)==key
                with torch.inference_mode():score=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
                assert np.isfinite(score).all()
                masks={t:(score>=t).astype('uint8')*255 for t in p['thresholds']}
                for row in rr:
                    xx,clean,labels=old.load(row);assert np.array_equal(x,xx)
                    for t,mask in masks.items():
                        m=old.metrics.measure(x,clean,labels,mask)
                        if t==.39:
                            ref=historical[arm,row['id']]
                            for field in m:assert m[field]==ref[field],(arm,row['id'],field)
                            baseline+=1
                        if idx==0:
                            pred=mask>0;y=labels['any_visible'];valid=~labels['ignore_any']
                            tp=int(np.count_nonzero(pred[y & valid]));fp=int(np.count_nonzero(pred[~y & valid]))
                            restored=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
                            delta=restored.astype('int32')-clean.astype('int32')
                            assert tp==m['counts']['tp'] and fp==m['counts']['fp']
                            assert int(np.einsum('ijk,ijk->',delta.astype('int64'),delta.astype('int64')))==m['regions']['full']['sse']
                            audit.append([arm,t,row['id']])
                        rec={**{k:v for k,v in row.items() if k!='row'},'arm':arm,'threshold':t,**m}
                        f.write(json.dumps(rec,separators=(',',':'))+'\n');count+=1
                    if old.belongs(row,'matched_mixed') or old.belongs(row,'heldout_mixed'):
                        family='heldout' if old.belongs(row,'heldout_mixed') else 'matched'
                        for region,sel in [('positive',labels['any_visible'] & ~labels['ignore_any']),('normal_proxy',labels['normal_proxy'])]:
                            hkey=f'{arm}/{family}/{row["source_id"]}/{region}'
                            bins=np.histogram(score[sel],bins=np.linspace(0,1,101))[0]
                            hist[hkey]=(np.array(hist.get(hkey,[0]*100))+bins).tolist()
                if (idx+1)%48==0:
                    f.flush();assert shutil.disk_usage(ROOT).free>5e9
                    assert sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())<1e8
                    print(arm,idx+1,'/',len(groups),'elapsed',round(time.time()-started),flush=True)
            del model;torch.cuda.empty_cache()
    write(OUT/'score_histograms.json',dict(bins=list(np.linspace(0,1,101)),source_histograms=hist))
    write(OUT/'verification.json',dict(status='passed',historical_baseline_rows_exact=baseline,
        independent_count_sse_samples=audit,records=count,model_calls=3*len(groups),
        no_training=True,seconds=time.time()-started,records_sha256=sha(OUT/'records.jsonl')))
    frozen()

def summarize():
    p=frozen();v=read(OUT/'verification.json');assert sha(OUT/'records.jsonl')==v['records_sha256']
    rows=[json.loads(s) for s in (OUT/'records.jsonl').read_text().splitlines()]
    summary={}
    for arm in ARMS:
        summary[arm]={str(t):{s:old.metrics.summarize([r for r in rows if r['arm']==arm and r['threshold']==t and old.belongs(r,s)]) for s in old.SUBSETS} for t in THRESHOLDS}
    write(OUT/'analysis.json',summary)
    def m(a,t,s='matched_mixed'):return summary[a][str(t)][s]['macro']
    floor=min(m(a,.39)['spot_selection'] for a in ['control','expanded'])-.01
    orig=m('line',.39,'legacy_line');selection={};decisions={}
    for arm in ['control','expanded']:
        qualified=[t for t in THRESHOLDS if m(arm,t)['spot_selection']>=floor and m(arm,t,'legacy_line')['recall']>=orig['recall']-.01 and m(arm,t,'legacy_line')['precision']>=orig['precision']-.005]
        t=min(qualified,key=lambda t:(m(arm,t)['full_mse'],-t)) if qualified else .39
        selection[arm]=dict(threshold=t,qualified_thresholds=qualified,fallback=not bool(qualified))
        b,c=m(arm,.39),m(arm,t)
        improved=sum(summary[arm][str(t)]['matched_mixed']['per_source'][s]['full_mse']<r['full_mse'] for s,r in summary[arm]['0.39']['matched_mixed']['per_source'].items())
        checks=dict(selection_pass=bool(qualified),full_gain=c['full_mse']<=b['full_mse']*.9,
            outside_gain=c['outside_support_mse']<=b['outside_support_mse']*.9,
            point_repair=c['spot_mse']<=b['spot_mse']*1.01,source_wins=improved>=8,
            heldout_recall=m(arm,t,'heldout_mixed')['spot_selection']>=m(arm,.39,'heldout_mixed')['spot_selection']-.01)
        for s in ['matched_mixed_sparse','matched_mixed_dense','heldout_mixed','legacy_line','matched_control']:
            checks[s]=m(arm,t,s)['full_mse']<=m(arm,.39,s)['full_mse']*1.01+1e-4
        decisions[arm]=dict(checks=checks,all_passed=all(checks.values()),improving_sources=improved,
            full_mse_reduction=1-c['full_mse']/b['full_mse'],outside_mse_reduction=1-c['outside_support_mse']/b['outside_support_mse'])
    write(OUT/'selection.json',dict(common_point_recall_floor=floor,selection=selection,scope=p['evaluation_scope']))
    write(OUT/'decision.json',dict(status='completed_bounded_diagnostic',decisions=decisions,selection=selection,
        product_default_changed=False,automatic_training=False,threshold_scope=THRESHOLDS,
        limitation='Failure at five points does not prove no intermediate threshold exists, nor insufficient model capacity. Development-selected results are not independent test evidence.'))
    table=[]
    for a in ARMS:
        for t in THRESHOLDS:
            c=m(a,t);o=m(a,t,'legacy_line');h=m(a,t,'heldout_mixed')
            table.append(f'<tr><td>{a}</td><td>{t}</td><td>{100*c["spot_selection"]:.2f}%</td><td>{100*c["precision"]:.2f}%</td><td>{c["full_mse"]:.4f}</td><td>{c["spot_mse"]:.2f}</td><td>{c["outside_support_mse"]:.4f}</td><td>{100*h["spot_selection"]:.2f}%</td><td>{100*o["precision"]:.2f}%</td></tr>')
    page='<meta charset="utf-8"><title>点状检测工作点诊断</title><style>body{font:16px system-ui;margin:40px;max-width:1400px}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #ccc}pre{white-space:pre-wrap}</style><h1>点状检测工作点诊断 · 2026-10-29</h1><p>三份固定权重，五个预设阈值；12个历史开发来源，876逻辑条件。固定Telea半径3。无训练、无默认切换。指标是来源宏平均；未注入区只是正常代理。</p><table><tr><th>权重</th><th>阈值</th><th>匹配点召回</th><th>整体精确率</th><th>整图MSE</th><th>点MSE</th><th>未注入MSE</th><th>外观留出点召回</th><th>旧线精确率</th></tr>'+''.join(table)+'</table><h2>冻结规则与结果</h2><pre>'+html.escape(json.dumps(dict(selection=selection,decisions=decisions),ensure_ascii=False,indent=2))+'</pre><p>全量切片与逐来源结果：analysis.json；原始整数计分：records.jsonl；分数分布：score_histograms.json。开发集选择不等于独立测试，五点失败不证明所有阈值或新模型都无效。</p>'
    (OUT/'index.html').write_text(page,encoding='utf8')
    write(OUT/'completion.json',dict(status='completed_verified',training_updates=0,product_default_changed=False,
        artifact_hashes={q.name:sha(q) for q in OUT.iterdir() if q.is_file() and q.name!='completion.json'}))
    print(json.dumps(dict(selection=selection,decisions=decisions),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','run','summarize']);a=p.parse_args()
    globals()[a.phase]()
