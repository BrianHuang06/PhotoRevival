"""No-training, no-detector-inference audit of frozen development score caches.

Only the 12 development sources are measured. Synthetic-support-gated mask
interventions are explanatory diagnostics and cannot be deployed on real photos.
"""
from __future__ import annotations
import ast
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.diagnostics.experiment_preflight import check
from scripts.training.scratch_research_renderers import trace_r0, transformed

OUT = ROOT / "artifacts/evaluations/segformer_retention_feasibility_20261025"
MATCHED = ROOT / "artifacts/evaluations/segformer_geometry_matched_rendering_20261025"
RESEARCH = ROOT / "artifacts/evaluations/segformer_render_boundary_comparison_20261025"
NATIVE = ROOT / "artifacts/evaluations/segformer_original_pixel_crops_20261024"
PLAN = ROOT / "artifacts/reviews/experiment_retrospective_20261025/next_diagnostic_plan.json"
ARMS = {"frozen": RESEARCH / "frozen", "control": RESEARCH / "control_s1", "matched": MATCHED / "matched_s1"}
SIZE = 512 * 512


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).copy()


def gray(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > 0


def local_generator(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {"np": np, "cv2": cv2, "Image": Image, "ImageDraw": ImageDraw}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def counts(mask, truth, ignore):
    return {"tp": int((mask & truth).sum()), "fp": int((mask & ~truth & ~ignore).sum()),
            "fn": int((~mask & truth).sum()), "tn": int((~mask & ~truth & ~ignore).sum())}


def restored(image, mask):
    result = cv2.inpaint(image, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA) if mask.any() else image.copy()
    result[~mask] = image[~mask]
    assert np.array_equal(result[~mask], image[~mask])
    return result


def error_map(image, clean):
    return ((image.astype(np.float64) - clean.astype(np.float64)) ** 2).mean(2)


def regional(error, regions):
    result = {"whole_mse": float(error.mean())}
    for name, mask in regions.items():
        result[name + "_whole_contribution"] = float(error[mask].sum() / SIZE)
        result[name + "_mse"] = float(error[mask].mean()) if mask.any() else None
    assert abs(sum(result[k + "_whole_contribution"] for k in regions) - result["whole_mse"]) < 1e-10
    return result


def overlay(image, mask, color):
    out = image.copy()
    out[mask] = np.rint(.45 * out[mask] + .55 * np.array(color)).astype(np.uint8)
    return out


def board(row, image, clean, truth, masks, repairs, regions):
    canvas = Image.new("RGB", (2048, 1088), (24, 27, 31)); draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    panels = [("合成前底图", clean), ("注入后输入", image),
              ("绿色：可见注入标签", overlay(image, truth, (20, 230, 90))),
              ("红：支撑外新增；蓝：旧模型检出的注入", overlay(overlay(image, masks['matched'] & ~masks['frozen'] & regions['outside'], (255,40,40)), truth & masks['frozen'], (50,150,255))),
              ("旧模型预测→Telea", repairs['frozen']), ("同预算常规续训→Telea", repairs['control']),
              ("匹配多绘制→Telea", repairs['matched']), ("仅诊断：删除支撑外新增选区→Telea", repairs['remove_extra_outside'])]
    for i, (label, panel) in enumerate(panels):
        x, y = (i % 4) * 512, (i // 4) * 544
        draw.text((x+7, y+6), label, font=font, fill="white"); canvas.paste(Image.fromarray(panel), (x,y+32))
    path = OUT / "examples" / (row['id'] + '.png'); path.parent.mkdir(exist_ok=True)
    canvas.save(path)
    return str(path.relative_to(OUT)).replace('\\','/')


def aggregate(rows):
    arms = {}
    for arm in ARMS:
        cells = [r['arms'][arm] for r in rows]
        sums = {k: sum(c['counts'][k] for c in cells) for k in ('tp','fp','fn','tn')}
        per_source = []
        for sid in sorted({r['source_id'] for r in rows}):
            chosen = [r['arms'][arm]['counts'] for r in rows if r['source_id'] == sid]
            tp, fn = sum(c['tp'] for c in chosen), sum(c['fn'] for c in chosen)
            if tp+fn: per_source.append(tp/(tp+fn))
        arms[arm] = {'counts':sums,'source_macro_recall':float(np.mean(per_source)) if per_source else None,
                     'pixel_precision':sums['tp']/(sums['tp']+sums['fp']) if sums['tp']+sums['fp'] else None,
                     'repair':{k:float(np.mean([c['repair'][k] for c in cells if c['repair'][k] is not None]))
                               if any(c['repair'][k] is not None for c in cells) else None for k in cells[0]['repair']}}
    return arms


def run():
    start = time.perf_counter(); cv2.setNumThreads(2)
    plan = read(PLAN); assert not check(plan), check(plan)
    assert not OUT.exists(), "Use a new immutable diagnostic output directory"
    p = read(MATCHED/'protocol.json'); native = read(NATIVE/'sources.json')
    sources = {r['source_id']:r for r in native['rows'] if r['split']=='development'}
    cases = p['evaluation']['development']; ids = {r['source_id'] for r in cases}
    assert len(ids)==12 and len(cases)==156 and ids==set(plan['sources']['selection'])
    assert not ids & set(plan['sources']['regression'])
    chosen = read(RESEARCH/'frozen_selections.json'); chosen['matched_s1']=read(MATCHED/'frozen_selections.json')['matched_s1']
    selection = {'frozen':chosen['frozen'], 'control':chosen['control_s1'], 'matched':chosen['matched_s1']}
    thresholds = {a:s['threshold'] for a,s in selection.items()}
    record_maps = {}
    for arm, folder in ARMS.items():
        assert sha(folder/'development/records.json') == selection[arm]['records_sha256']
        rows = read(folder/'development/records.json'); record_maps[arm]={r['id']:r for r in rows}
        assert len(rows)==156 and set(record_maps[arm])=={r['id'] for r in cases}
    generator_paths = [ROOT/'scripts/training/compare_segformer_scratch_lines.py', ROOT/'scripts/training/refine_segformer_fragments.py']
    for path in generator_paths + [ROOT/'scripts/training/scratch_research_renderers.py', ROOT/'scripts/training/compare_detector_zoo.py']:
        # compare_detector_zoo is the inherited loss implementation, frozen through its parent record.
        if str(path) in p['scripts']: assert sha(path)==p['scripts'][str(path)]
    line = local_generator(generator_paths[0], 'line_pair'); fragment = local_generator(generator_paths[1], 'fragment_pair')
    fixed_examples = [r['id'] for r in cases if (r['source_id']==sorted(ids)[0] and r['group'] in ('control','thin_bright','faint_dark')) or (r['source_id']==sorted(ids)[1] and r['group']=='faint_bright')]
    assert len(fixed_examples)==4
    OUT.mkdir(parents=True)
    protocol = {'schema':'renderer-retention-cache-diagnostic-v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'parent_plan_sha256':sha(PLAN),'parent_protocol_sha256':sha(MATCHED/'protocol.json'), 'script_sha256':sha(__file__),
        'sources':sorted(ids),'cases':len(cases),'arms':{a:str(f) for a,f in ARMS.items()}, 'thresholds':thresholds,
        'common_threshold':.39,'common_threshold_scope':'detection only; never tuned in this diagnostic',
        'score_selection':'first predeclared training order only; not independent replication',
        'regions':'visible truth; invisible rendering support (dev ignore); native ignore outside support; remaining outside support. Disjoint, exhaustive.',
        'repair':'Telea3 at existing selected thresholds; uint8 RGB, predicted-mask writeback',
        'interventions':['matched mask, substituting frozen mask only on known eligible outside support','matched mask, removing extra selected pixels only on known eligible outside support'],
        'intervention_limit':'Requires synthetic support and is only an explanatory mask intervention, NOT deployment, upper bound, or learned gain.',
        'gradient_scope':'Analytic output-logit derivative directions of negative BCE p and soft-target BCE p-teacher; not weight gradients or training outcomes.',
        'examples':fixed_examples,'budget':plan['resources'],'training_runs':0,'detector_inference_calls':0,'historical54_scored':False,
        'limitations':['Only old R0 development styles; cannot establish preservation of R1/R2 improvement.','Native background may contain real damage; outside response is not human-certified false positive.']}
    write('protocol.json',protocol); (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'))
    files = {}; verified_scores=set(); bases={}; base_scores={}; native_ignores={}
    def verify(path, digest=None):
        path=Path(path); result=sha(path)
        if digest is not None: assert result==digest, str(path)
        files[str(path)]=result
    def score(arm, row):
        path=ARMS[arm]/'development/scores'/(row['id']+'.npz')
        verify(path,record_maps[arm][row['id']]['score_sha256']); verified_scores.add(str(path))
        with np.load(path,allow_pickle=False) as z: value=z['score'].copy()
        assert value.shape==(512,512) and value.dtype==np.float32 and np.isfinite(value).all() and value.min()>=0 and value.max()<=1
        return value
    controls={r['source_id']:r for r in cases if r['control']}
    for sid, source in sources.items():
        for key in ('clean','original','ignore'):
            verify(source[key+'_path'],source[key+'_sha256'])
        clean=rgb(source['clean_path']); original=rgb(source['original_path'])
        x0,y0,x1,y1=source['native_crop_box']; assert np.array_equal(clean,original[y0:y1,x0:x1])
        bases[sid]=clean; native_ignores[sid]=gray(source['ignore_path'])
        base_scores[sid]={arm:score(arm,controls[sid]) for arm in ARMS}
    records=[]; examples=[]; repair_calls=0
    for index,row in enumerate(cases):
        for item in row['files'].values(): verify(item['path'],item['sha256'])
        clean=bases[row['source_id']]; image=rgb(row['files']['input']['path'])
        truth=gray(row['files']['truth']['path']); invisible=gray(row['files']['ignore']['path']); support=truth|invisible
        diff=np.abs(image.astype(np.int16)-clean.astype(np.int16)).max(2)
        assert np.array_equal(truth,diff>=3) and not (truth&invisible).any() and np.all(diff[~support]==0)
        if row['control']: replay=(clean,np.zeros((512,512),bool),np.zeros((512,512),bool))
        else: replay=(fragment if row['group'].split('_')[0] in ('short','broken','faint') else line)(clean,row['seed'],row['group'])
        assert all(np.array_equal(a,b) for a,b in zip((image,truth,invisible),replay)), row['id']
        native_ig=native_ignores[row['source_id']] & ~support
        regions={'visible':truth,'subvisible':invisible,'native_ignore':native_ig,'outside':~support & ~native_ig}
        assert np.all(sum(m.astype(np.uint8) for m in regions.values())==1)
        scores={a:score(a,row) for a in ARMS}; masks={a:s>=thresholds[a] for a,s in scores.items()}
        repairs={a:restored(image,masks[a]) for a in ARMS}; repair_calls+=3
        errors={a:error_map(im,clean) for a,im in repairs.items()}
        rec={k:row[k] for k in ('id','source_id','group','control')}; rec['region_pixels']={k:int(m.sum()) for k,m in regions.items()}
        rec['input_repair']=regional(error_map(image,clean),regions); rec['arms']={}
        for a,s in scores.items():
            c=counts(masks[a],truth,invisible); original=record_maps[a][row['id']]
            if row['control']: assert int(masks[a].sum())==original['selected'][str(thresholds[a])]
            else: assert c==original['curve'][str(thresholds[a])]
            fixed=counts(s>=.39,truth,invisible)
            if not row['control']: assert fixed==original['curve']['0.39']
            rec['arms'][a]={'counts':c,'fixed039_counts':fixed,'selected_pixels':int(masks[a].sum()),'repair':regional(errors[a],regions),
                'score_region_means':{k:float(s[m].mean()) if m.any() else None for k,m in regions.items()}}
        rec['comparisons']={}
        for ref in ('frozen','control'):
            new=masks['matched'] & ~masks[ref]; lost=~masks['matched'] & masks[ref]
            extra=new & regions['outside']; same=regions['outside'] & masks['matched'] & masks[ref]
            already_base=extra & (base_scores[row['source_id']]['matched']>=thresholds['matched'])
            delta=errors['matched']-errors[ref]
            rec['comparisons'][ref]={'new_by_region':{k:int((new&m).sum()) for k,m in regions.items()},
                'lost_by_region':{k:int((lost&m).sum()) for k,m in regions.items()},
                'outside_extra_already_selected_on_base':int(already_base.sum()),'outside_extra_only_on_injected':int((extra&~already_base).sum()),
                'outside_error_difference_contributions':{'new_selected':float(delta[extra].sum()/SIZE),'both_selected':float(delta[same].sum()/SIZE),
                    'lost_selected':float(delta[lost&regions['outside']].sum()/SIZE),'neither_selected':float(delta[regions['outside']&~masks['matched']&~masks[ref]].sum()/SIZE)},
                'teacher_rejected_matched_true_positive':int((truth&masks['matched']&~masks[ref]).sum()),
                'teacher_lower_on_matched_true_positive':int((truth&masks['matched']&(scores['matched']>scores[ref])).sum())}
            sums=rec['comparisons'][ref]['outside_error_difference_contributions']
            assert abs(sum(sums.values())-float(delta[regions['outside']].sum()/SIZE))<1e-10
        swap=masks['matched'].copy(); swap[regions['outside']]=masks['frozen'][regions['outside']]
        removal=masks['matched'] & ~(regions['outside'] & ~masks['frozen'])
        for name, mask in [('swap_teacher_outside',swap),('remove_extra_outside',removal)]:
            assert np.array_equal(mask[~regions['outside']],masks['matched'][~regions['outside']])
            repairs[name]=restored(image,mask); repair_calls+=1
            rec[name]={'counts':counts(mask,truth,invisible),'repair':regional(error_map(repairs[name],clean),regions)}
            assert rec[name]['counts']['tp']==rec['arms']['matched']['counts']['tp']
        p0=scores['matched'].astype(np.float64); t=scores['frozen'].astype(np.float64); area=regions['outside']; n=int(area.sum())
        rec['output_gradient_diagnostic']={'outside_pixels':n,'soft_target_opposes_zero_bce_pixels':int(((p0<t)&area).sum()),
            'soft_target_agrees_pixels':int(((p0>t)&area).sum()),'zero_bce_gradient_L1':float(p0[area].mean()),
            'teacher_bce_gradient_L1':float(np.abs(p0[area]-t[area]).mean()),
            'teacher_bce_upward_L1':float(np.maximum(t[area]-p0[area],0).mean()),
            'teacher_bce_downward_L1':float(np.maximum(p0[area]-t[area],0).mean())}
        if row['id'] in fixed_examples: examples.append({'id':row['id'],'path':board(row,image,clean,truth,masks,repairs,regions)})
        records.append(rec)
        if (index+1)%13==0: print('DEVELOPMENT',index+1,'/156',round(time.perf_counter()-start,1),'s',flush=True)
        assert shutil.disk_usage(ROOT).free>plan['resources']['minimum_free_bytes']
    assert len(verified_scores)==468
    # Small deterministic training-label audit, without detector predictions or updates.
    jobs=read(MATCHED/'training_manifest.json'); train_sources={r['source_id']:r for r in p['train']}
    selected_jobs=[]; seen=set()
    for job in jobs:
        key=(job['group'],job['r1'],train_sources[job['source_id']]['ignore_pixels']>0)
        if key not in seen: seen.add(key); selected_jobs.append(job)
    audit=[]
    for job in selected_jobs:
        ref=train_sources[job['source_id']]; verify(ref['clean_path'],ref['clean_sha256']); verify(ref['ignore_path'],ref['ignore_sha256'])
        original=rgb(ref['clean_path']); clean=transformed(original,job)
        image,truth,invisible,_,_=trace_r0(original,job)
        native=transformed(gray(ref['ignore_path']),job); valid_out=~(truth|invisible|native)
        for version,cache in job['versions'].items():
            verify(cache['path'],cache['sha256'])
            with np.load(cache['path'],allow_pickle=False) as z:
                assert np.array_equal(z['truth'],truth) and np.array_equal(z['ignore'],invisible | (native & ~truth))
                if version=='r0': assert np.array_equal(z['image'],image)
                assert np.array_equal(z['image'][valid_out],clean[valid_out])
        audit.append({'key':job['key'],'group':job['group'],'alternate':job['r1'],'control':job['control'],
                      'outside_pixels_already_valid_negative':int(valid_out.sum()),'ignored_pixels':int((invisible|(native&~truth)).sum())})
    write('records.json',records); write('training_label_audit.json',{'sample_rule':'first job per(group, alternate, native-ignore-present), in frozen manifest order','jobs':audit,'scope':'bounded label audit; no model/teacher scores on training jobs'})
    damaged=[r for r in records if not r['control']]; controls=[r for r in records if r['control']]
    summary={'damaged':aggregate(damaged),'controls':aggregate(controls),'groups':{g:aggregate([r for r in damaged if r['group']==g]) for g in sorted({r['group'] for r in damaged})},
        'source_rows':[{'source_id':sid,'damaged':aggregate([r for r in damaged if r['source_id']==sid]),'control':aggregate([r for r in controls if r['source_id']==sid])} for sid in sorted(ids)]}
    for arm in ('swap_teacher_outside','remove_extra_outside'):
        summary[arm]={k:float(np.mean([r[arm]['repair'][k] for r in damaged if r[arm]['repair'][k] is not None])) if any(r[arm]['repair'][k] is not None for r in damaged) else None for k in damaged[0][arm]['repair']}
    for ref in ('frozen','control'):
        values=[r['comparisons'][ref] for r in damaged]
        summary['compared_to_'+ref]={k:{region:sum(v[k][region] for v in values) for region in values[0][k]} for k in ('new_by_region','lost_by_region')}
        summary['compared_to_'+ref].update({k:sum(v[k] for v in values) for k in ('outside_extra_already_selected_on_base','outside_extra_only_on_injected','teacher_rejected_matched_true_positive','teacher_lower_on_matched_true_positive')})
        summary['compared_to_'+ref]['outside_error_difference_contributions']={k:float(np.mean([v['outside_error_difference_contributions'][k] for v in values])) for k in values[0]['outside_error_difference_contributions']}
    gradient=[r['output_gradient_diagnostic'] for r in damaged]
    summary['gradient']={k:sum(v[k] for v in gradient) if k.endswith('pixels') else float(np.mean([v[k] for v in gradient])) for k in gradient[0]}
    summary['source_direction_counts']={ref:{'matched_whole_mse_worse':sum(s['damaged']['matched']['repair']['whole_mse']>s['damaged'][ref]['repair']['whole_mse'] for s in summary['source_rows']),
        'matched_outside_mse_worse':sum(s['damaged']['matched']['repair']['outside_mse']>s['damaged'][ref]['repair']['outside_mse'] for s in summary['source_rows'])} for ref in ('frozen','control')}
    write('analysis.json',summary); write('examples.json',examples); write('read_file_manifest.json',files)
    size=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()); assert size<plan['resources']['max_new_bytes']
    write('verification.json',{'status':'passed','development_cases':156,'development_sources':12,'score_hashes':len(verified_scores),'generator_replays':156,'exact_source_crops':12,
        'disjoint_exhaustive_region_checks':156,'selected_and_fixed_threshold_replays':468,'training_label_sample_jobs':len(audit),
        'telea_case_calls':repair_calls,'detector_inference_calls':0,'training_updates':0,'new_real_annotations':0,'historical54_scored':False,
        'true_positive_counts_unchanged_by_oracle_gated_interventions':True,'new_bytes_before_verification':size,'seconds':time.perf_counter()-start,'protocol_sha256':sha(OUT/'protocol.json')})
    print(json.dumps({'status':'passed','cases':156,'seconds':round(time.perf_counter()-start,2),'bytes':size,'training':0,'inference':0},ensure_ascii=False),flush=True)


if __name__=='__main__':
    run()
