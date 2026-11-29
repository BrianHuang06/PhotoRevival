"""Verify actual updates, paired execution and delivered evaluation assets."""
from pathlib import Path
import json
import math
from collections import defaultdict
import numpy as np
from PIL import Image
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_supervision_recipe_20261111'


def rgb(path):
    with Image.open(path) as im:return np.array(im.convert('RGB'))


def mask(path):
    with Image.open(path) as im:return np.array(im.convert('L'))>0


def main():
    p=verify_protocol(OUT/'protocol.json');schedule=read(p['schedule']);result=read(OUT/'metrics_summary.json')
    amendment=read(OUT/'evaluation_amendment.json')
    assert sha(amendment['corrected_evaluator'])==amendment['corrected_evaluator_sha256']
    assert amendment['protocol_sha256']==sha(OUT/'protocol.json')
    initialization=[];steps={};checkpoints={}
    for arm in p['arms']:
        dest=Path(read(p['configs'][arm])['output_dir']);summary=read(dest/'training_summary.json')
        assert summary['samples']==568 and summary['sources']==568 and summary['optimizer_steps']==142
        assert summary['precision']=='bf16' and summary['master_parameters']==summary['optimizer_states']=='float32'
        assert summary['initial_parameters_sha256']!=summary['final_parameters_sha256']
        assert sha(dest/'final/adapter_model.safetensors')==summary['adapter_sha256']
        initialization.append(summary['initial_parameters_sha256']);checkpoints[arm]=summary['adapter_sha256']
        records=[json.loads(line) for line in (dest/'steps.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(records)==len(schedule)==568
        for i,(r,s) in enumerate(zip(records,schedule)):
            assert r['id']==s[arm] and r['source']==s['source']
            assert r['sample']==i+1 and r['updates']==(i+1)//4
            assert math.isfinite(r['loss']) and r['repair_area']+r['protect_area']>0
            assert r['gradient_norm'] is None or math.isfinite(r['gradient_norm'])
        assert len({r['source'] for r in records})==568
        steps[arm]=records
    assert initialization[0]==initialization[1]
    assert all(a['timestep']==b['timestep'] for a,b in zip(steps['automatic'],steps['mixed']))
    rows=read(Path(p['release'])/'validation.json');real=read(OUT/'real_cases.json');outputs=0
    sources={r['source'] for r in schedule}
    assert sources.isdisjoint({r['source'] for r in rows}) and sources.isdisjoint({r['source_id'] for r in real})
    source_values=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows:
        inp=rgb(r['input']);target=rgb(r['target']);a=mask(r['automatic']);trust=mask(r['trusted_reference']);alpha=mask(r['alpha_support'])
        regions={'normal_mae':mask(r['protect']),'damage_mse':mask(r['repair']),
                 'all_damage_mse':mask(r['effective_damage']),'all_normal_mae':~alpha&trust}
        for arm in ('input','base','automatic','mixed'):
            if arm=='input':out=inp;record=None
            else:
                record=read(OUT/'validation'/r['id']/(arm+'.json'));out=rgb(record['output'])
                assert sha(record['output'])==record['output_sha256'] and record['protocol_sha256']==sha(OUT/'protocol.json')
                assert record['actual_steps']==12 and record['input_sha256']==sha(r['input']) and record['mask_sha256']==sha(r['automatic'])
                assert np.array_equal(out[~a],inp[~a]);outputs+=1
            error=np.abs(out.astype(np.float64)-target.astype(np.float64))
            for k,region in regions.items():
                expected=float((error[region]**(2 if 'mse' in k else 1)).mean()) if region.any() else None
                if record:
                    actual=record['metrics'][k]
                    assert (expected is None and actual is None) or (expected is not None and actual is not None and abs(expected-actual)<1e-10)
                if expected is not None:source_values[arm][r['source']][k].append(expected)
    for arm,by_source in source_values.items():
        for k in ('normal_mae','damage_mse','all_damage_mse','all_normal_mae'):
            values=[np.mean(fields[k]) for fields in by_source.values() if k in fields]
            assert abs(float(np.mean(values))-result['means'][arm][k])<1e-9
    for r in real:
        inp=rgb(OUT/'real_inputs'/r['id']/'input.png');a=mask(OUT/'real_inputs'/r['id']/'mask.png')
        for arm in ('base','automatic','mixed'):
            record=read(OUT/'real'/r['id']/(arm+'.json'));out=rgb(record['output'])
            assert sha(record['output'])==record['output_sha256'] and record['actual_steps']==12
            assert np.array_equal(out[~a],inp[~a]);outputs+=1
    assert outputs==372
    report=dict(status='passed',training_updates_per_arm=142,training_sources_per_arm=568,
        identical_initialization=True,identical_timestep_sequence=True,schedule_verified_per_sample=True,
        training_validation_source_conflicts=0,training_real_regression_source_conflicts=0,
        delivered_outputs=outputs,validation_outputs=348,real_crop_outputs=24,
        outside_mask_pixels_unchanged=True,independent_metric_recomputation=True,
        equal_source_aggregation_verified=True,checkpoints=checkpoints,
        frozen_protocol_sha256=sha(OUT/'protocol.json'),evaluation_amendment_sha256=sha(OUT/'evaluation_amendment.json'),
        verifier_sha256=sha(__file__),production_changed=False)
    write(OUT/'delivery_verification.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
