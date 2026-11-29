"""Permute only material slots; preserve every sample and all other training settings."""
from pathlib import Path
from collections import Counter
import json, ast
from photo_revival.training.supervision_lora_trainer import read,write,sha
ROOT=Path(__file__).resolve().parents[2]
PRIOR=ROOT/'artifacts/evaluations/detector_hard_mining_20261113'
def canonical(x): return json.dumps(x,sort_keys=True,ensure_ascii=False)
def prepare(out,weights,runner):
    assert not (out/'protocol.json').exists()
    out.mkdir(parents=True,exist_ok=True);weights.mkdir(parents=True,exist_ok=True)
    p=read(PRIOR/'protocol.json');old=read(PRIOR/'schedule.json')
    assert sha(PRIOR/'schedule.json')==p['schedule_sha256']
    categories=[(False,'light'),(False,'dark'),(True,'light'),(True,'dark')]
    pools={k:[x for x in old if x['kind']=='material' and (x['row']['id'].startswith('detail_'),x['row']['tone'])==k] for k in categories}
    assert all(len(v)==250 for v in pools.values())
    # Rotate category position across successive quartets, preserving each pool's order.
    material=[pools[categories[(j+i)%4]][i] for i in range(250) for j in range(4)]
    seq=iter(material);new=[next(seq) if x['kind']=='material' else x for x in old]
    assert Counter(map(canonical,new))==Counter(map(canonical,old))
    assert all(canonical(a)==canonical(b) for a,b in zip(old,new) if a['kind']!='material')
    for i in range(0,1000,4): assert Counter((x['row']['id'].startswith('detail_'),x['row']['tone']) for x in material[i:i+4])==Counter(categories)
    # Verify actual frozen input assets, including replay caches, before training.
    verified=set()
    for item in new:
        if item['kind']=='replay': assets=[(item['cache'],item['cache_sha256'])]
        else:
            r=item['row'];keys=['target','trusted_reference']+(['input','alpha_support','full_coverage_condition'] if item['kind']=='material' else [])
            assets=[(r[k],r['hashes'][k]) for k in keys]
        for path,h in assets:
            if path not in verified: assert sha(path)==h,path;verified.add(path)
    def fn(path,name):
        source=Path(path).read_text(encoding='utf-8');tree=ast.parse(source)
        return ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name))
    oldrunner=ROOT/'scripts/training/train_detector_hard_mining_20261113.py'
    assert fn(runner,'train')==fn(oldrunner,'train')
    assert fn(runner,'evaluate')==fn(oldrunner,'evaluate')
    write(out/'schedule.json',new)
    protocol={**p,'script_sha256':sha(runner),'schedule_sha256':sha(out/'schedule.json'),'preparation_script_sha256':sha(__file__),'prior_candidate_config':str(PRIOR/'detector.json'),'prior_candidate_config_sha256':sha(PRIOR/'detector.json'),'prior_candidate_report':'docs/detector_hard_mining_20261113.md','authorization':'2026-11-14 user requests only sample interleaving change, fixed all other conditions, retrain and compare previous run.','sampling_change':'Only permute material jobs in original material slots. Every four material jobs contain full-light/full-dark/detail-light/detail-dark; rotate category position per quartet. Within-category relative order retained. Replay/clean jobs remain at exact original positions. Original epoch metadata retained for donor-coverage accounting, not schedule phases.','acceptance':'Same calibration on10 sources; assess19 separately. Bright and dark recall each >= previous calibrated endpoint, six-line recall >= original minus2pp, normal FPR <= original*1.10. Final endpoint only; no promotion or extension.'}
    write(out/'protocol.json',protocol)
    write(out/'order_verification.json',dict(passed=True,sample_multiset_exact=True,nonmaterial_slots_exact=True,training_function_exact=True,evaluation_function_exact=True,assets_verified=len(verified),material_jobs=1000,updates=2500,prior_schedule_sha256=sha(PRIOR/'schedule.json'),new_schedule_sha256=sha(out/'schedule.json')))
    print('Schedule and assets verified; only material order changed.',flush=True)
