"""Independent SciPy component replay and integer-metric audit of fixed routing."""
from pathlib import Path
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.evaluation import damage_type_routing as exp
read, write, sha, image = exp.read, exp.write, exp.sha, exp.image
OUT = exp.OUT


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (a, b)


def independent_route(line, spot, rule):
    from fractions import Fraction
    import numpy as np
    from scipy import ndimage
    labels, n = ndimage.label(spot > 0, np.ones((3,3), dtype=int))
    sizes = np.bincount(labels.ravel(), minlength=n+1)
    keep = np.zeros(n+1, bool)
    fill = Fraction(str(rule['min_fill']))
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        h = box[0].stop-box[0].start; w = box[1].stop-box[1].start
        keep[i] = (rule['min_area'] <= sizes[i] <= rule['max_area'] and max(h,w) <= rule['max_span']
                   and max(h,w) <= rule['max_aspect']*min(h,w)
                   and int(sizes[i])*fill.denominator >= fill.numerator*w*h)
    return (line > 0) | keep[labels]


def verify():
    import cv2
    import numpy as np
    p = exp.frozen(); selection = read(OUT/'selection.json')
    assert sha(OUT/'selection.json') == (OUT/'selection.sha256').read_text().strip()
    assert read(OUT/'evaluation_started.json')['selection_sha256'] == sha(OUT/'selection.json')
    pp, parent, indexed, point_rows, line_rows = exp.load_context()
    point_arrays = {key: exp.prior.data.arrays(row) for key,row in point_rows.items()}
    training = [r for r in parent if r['arm'] == 'frozen' and r['cohort'] == 'train']
    assert len(training) == 16 and selection['selection_input_ids'] == [r['id'] for r in training]
    assert set(selection['selection_sources']) == set(p['train_sources'])
    assert not set(selection['selection_sources']) & set(p['heldout_sources'])
    recomputed_rules = []
    for rule, reported in zip(p['rules'], selection['results']):
        assert rule == reported['rule']
        by_source = {s: [0,0,0] for s in p['train_sources']}
        selected = pixels = union_gain = routed_gain = 0
        for r in training:
            l = image(ROOT/r['mask']['path'], True) > 0
            s = image(ROOT/indexed['spot',r['kind'],r['id']]['mask']['path'], True) > 0
            q = independent_route(l,s,rule)
            if r['kind'] == 'point':
                _,_,_,_,y,ignore,*_ = point_arrays[r['id']]
                vals = [int((q&y).sum()),int((q&~y&~ignore).sum()),int((~q&y).sum())]
                by_source[r['source_id']] = [a+b for a,b in zip(by_source[r['source_id']],vals)]
                union_gain += int(((l|s)&y&~l).sum()); routed_gain += int((q&y&~l).sum())
                old = next(t for t in reported['point_counts'] if t['id'] == r['id'])
                assert vals == [old[k] for k in ('tp','fp','fn')]
            else:
                selected += int(q.sum()); pixels += q.size
        score = sum((1.25*tp/(1.25*tp+fp+.25*fn) if tp+fp+fn else 0.) for tp,fp,fn in by_source.values())/4
        fpr = selected/pixels; retained = routed_gain/union_gain
        eligible = fpr <= p['selection']['admissible_control_fpr_max'] and retained >= p['selection']['minimum_retained_extra_point_tp_vs_union']
        close(score,reported['source_macro_f0_5']); close(fpr,reported['control_fpr']);close(retained,reported['retained_extra_point_tp'])
        assert eligible == reported['eligible']
        recomputed_rules.append((eligible,score,fpr,rule))
    pool = [r for r in recomputed_rules if r[0]] or recomputed_rules
    best = sorted(pool,key=lambda r:(-r[1],r[2],r[3]['max_area'],r[3]['max_aspect']))[0]
    assert best[3] == selection['rule'] and best[0] == selection['selected_eligible']
    rows = read(OUT/'evaluation_records.json'); a = read(OUT/'analysis.json'); d = read(OUT/'decision.json')
    assert len(rows) == 660 and len({(r['arm'],r['kind'],r['id']) for r in rows}) == 660
    replayed = 0
    for r in rows:
        assert sha(ROOT/r['mask']['path']) == r['mask']['sha256']
        mask = image(ROOT/r['mask']['path'], True)
        assert np.isin(mask,[0,255]).all()
        pred = mask > 0
        l = image(ROOT/indexed['frozen',r['kind'],r['id']]['mask']['path'], True) > 0
        s = image(ROOT/indexed['spot',r['kind'],r['id']]['mask']['path'], True) > 0
        expected = l if r['arm'] == 'line' else l|s if r['arm'] == 'union' else independent_route(l,s,selection['rule'])
        assert np.array_equal(pred,expected)
        assert not np.any(l&~pred) and not np.any(pred&~(l|s))
        assert r['added_pixels'] == int((pred&~l).sum()) and r['removed_line_pixels'] == 0
        x = image(ROOT/r['input_path']); assert sha(ROOT/r['input_path']) == r['input_sha256']
        repaired = cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
        assert np.array_equal(repaired[~pred],x[~pred])
        if r['kind'] == 'point':
            xx,clean,support,native,y,ignore,labels,components,_ = point_arrays[r['id']]
            assert np.array_equal(x,xx)
            vals = [int(z.sum()) for z in (pred&y,pred&~y&~ignore,~pred&y,~pred&~y&~ignore)]
            assert vals == [r[k] for k in ('tp','fp','fn','tn')]
            q = np.square(repaired.astype(np.int64)-clean.astype(np.int64));before=np.square(x.astype(np.int64)-clean)
            for key,arr,region in [('point_mse',q,y),('uninjected_mse',q,~support),('input_point_mse',before,y)]:
                close(int(arr[region].sum())/(int(region.sum())*3),r[key])
            close(int(q.sum())/q.size,r['full_mse']);close(int(before.sum())/before.size,r['input_full_mse'])
            overlap = np.bincount(labels[pred&y],minlength=int(labels.max())+1)
            assert r['hits'] == sum(overlap[c['label']] >= math.ceil(c['area']/2) for c in components)
            assert r['components'] == len(components)
        elif r['kind'] == 'point_control':
            assert r['selected_valid'] == int(pred.sum()) and r['valid_pixels'] == pred.size
            close(int(np.square(repaired.astype(np.int64)-x).sum())/x.size,r['full_mse'])
        else:
            lr = line_rows[r['id']];clean=image(lr['clean_path'])
            y=image(lr['files']['truth']['path'],True)>0;valid=image(lr['files']['ignore']['path'],True)==0
            vals=[int(z.sum()) for z in (pred&y&valid,pred&~y&valid,~pred&y&valid,~pred&~y&valid)]
            assert vals == [r[k] for k in ('tp','fp','fn','tn')]
            close(int(np.square(repaired.astype(np.int64)-clean).sum())/x.size,r['full_mse'])
        replayed += 1
    for arm in exp.ARMS:
        for cohort in ('train','heldout'):
            rr=[r for r in rows if r['arm']==arm and r['cohort']==cohort and r['kind']=='point']
            cc=[r for r in rows if r['arm']==arm and r['cohort']==cohort and r['kind']=='point_control']
            aa=a[arm][cohort]; recalls=[];instances=[]
            for sid,summary in aa['per_source'].items():
                src=[r for r in rr if r['source_id']==sid];tp=sum(r['tp'] for r in src);fn=sum(r['fn'] for r in src);fp=sum(r['fp'] for r in src)
                recall=tp/(tp+fn);instance=sum(r['hits'] for r in src)/sum(r['components'] for r in src)
                recalls.append(recall);instances.append(instance)
                close(recall,summary['recall']);close(tp/(tp+fp) if tp+fp else 0.,summary['precision']);close(instance,summary['instance_recall50'])
                for key in ('point_mse','full_mse','uninjected_mse','input_point_mse','input_full_mse'):
                    close(sum(r[key] for r in src)/len(src),summary[key])
            close(sum(recalls)/len(recalls),aa['source_macro_recall']);close(sum(instances)/len(instances),aa['source_macro_instance_recall50'])
            tp,fp=(sum(r[k] for r in rr) for k in ('tp','fp'));close(tp/(tp+fp) if tp+fp else 0.,aa['pixel_precision'])
            for key in ('point_mse','full_mse','uninjected_mse','input_point_mse','input_full_mse'):
                close(sum(v[key] for v in aa['per_source'].values())/len(aa['per_source']),aa[key])
            close(sum(r['selected_valid'] for r in cc)/sum(r['valid_pixels'] for r in cc),aa['control_fpr'])
            close(sum(r['full_mse'] for r in cc)/len(cc),aa['control_mse'])
        ll=[r for r in rows if r['arm']==arm and r['kind']=='line'];la=a[arm]['line']
        tp,fp=(sum(r[k] for r in ll) for k in ('tp','fp'));close(tp/(tp+fp),la['precision'])
        sr=[]
        for sid in sorted({r['source_id'] for r in ll}):
            ss=[r for r in ll if r['source_id']==sid];tp=sum(r['tp'] for r in ss);fn=sum(r['fn'] for r in ss)
            sr.append(tp/(tp+fn))
        close(sum(sr)/len(sr),la['source_macro_recall']);close(sum(r['full_mse'] for r in ll)/len(ll),la['full_mse'])
    # Reconstruct every frozen numeric gate explicitly, without the decision helper.
    b,u,r=(a[arm]['heldout'] for arm in ('line','union','routed'));bl,rl=a['line']['line'],a['routed']['line'];g=p['gates']
    extra=(r['counts']['tp']-b['counts']['tp'])/(u['counts']['tp']-b['counts']['tp'])
    expected_checks=[selection['selected_eligible'],r['source_macro_recall']-b['source_macro_recall']>=g['point_recall_gain_vs_line'],
        extra>=g['retained_extra_point_tp_vs_union_min'],r['pixel_precision']>=g['point_precision_min'],
        r['point_mse']<=b['point_mse']*(1-g['point_mse_reduction_vs_line_min']),r['full_mse']<=b['full_mse']*(1+g['full_mse_relative_increase_vs_line_max']),
        r['uninjected_mse']<=b['uninjected_mse']*(1+g['uninjected_relative_increase_vs_line_max'])+g['uninjected_absolute_slack'],
        r['control_fpr']<=g['control_fpr_max'],bl['source_macro_recall']-rl['source_macro_recall']<=g['line_recall_loss_max'],
        bl['precision']-rl['precision']<=g['line_precision_loss_max'],rl['full_mse']<=bl['full_mse']*(1+g['line_full_mse_relative_increase_max']),
        r['control_fpr']<=u['control_fpr']*(1-g['control_fpr_reduction_vs_union_min']),r['uninjected_mse']<=u['uninjected_mse']*(1-g['uninjected_mse_reduction_vs_union_min'])]
    assert list(d['checks'].values()) == expected_checks and d['all_gates_passed'] == all(expected_checks)
    close(extra,d['retained_extra_point_tp_vs_union'])
    exp.frozen()
    write(OUT/'verification.json', {'status':'passed','independent_component_implementation':'scipy.ndimage.label/find_objects',
        'training_rules_replayed':len(recomputed_rules),'mask_and_Telea_records_replayed':replayed,
        'line_mask_subset_and_union_superset_verified':True,'integer_metrics_and_source_macro_verified':True,
        'all_gates_verified':True,'heldout_rule_tuning':False,'neural_inference_calls':0,
        'hashes':{name:sha(OUT/name) for name in ('protocol.json','selection.json','evaluation_records.json','analysis.json','decision.json')}})
    print('PASS: nine training-only rules,660masks/Telea metrics,source averages and all gates.',flush=True)


if __name__ == '__main__':
    verify()
