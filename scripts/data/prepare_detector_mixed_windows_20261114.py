"""Train-only ordinary/hard window mixture on the identical interleaved rows."""
from pathlib import Path
from collections import Counter
import ast,copy,hashlib
import numpy as np
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha
ROOT=Path(__file__).resolve().parents[2]
PRIOR=ROOT/'artifacts/evaluations/detector_interleave_20261114'
MINING=ROOT/'artifacts/evaluations/detector_hard_mining_20261113'
def stable(s):return hashlib.sha256(s.encode()).hexdigest()
def prepare(out,weights,runner):
    assert not (out/'protocol.json').exists()
    out.mkdir(parents=True,exist_ok=True);weights.mkdir(parents=True,exist_ok=True)
    p=read(PRIOR/'protocol.json');old=read(PRIOR/'schedule.json');assert sha(PRIOR/'schedule.json')==p['schedule_sha256']
    donors=sorted({x['row']['texture'] for x in old if x['kind']=='material'})
    mat={x['id']:x for x in read(MINING/'material_mining.json')};neg={x['source']:x for x in read(MINING/'negative_mining.json')}
    ordinary_clean=set(sorted(neg,key=stable)[:250]);new=[];audit=[];verified=set();sources=set()
    for i,item in enumerate(old):
        job=copy.deepcopy(item);r=job['row'];kind=job['kind'];ordinary=False
        if kind=='material':ordinary=(donors.index(r['texture'])+int(r['id'].startswith('detail_'))+int(r['tone']=='dark'))%2==0
        elif kind=='clean':ordinary=r['source'] in ordinary_clean
        if ordinary:
            candidates=(mat[r['id']]['candidates'] if kind=='material' else neg[r['source']]['candidates'])
            if kind=='material':
                minimum=max(8,int(np.ceil(.02*max(c['positive'] for c in candidates))))
                candidates=[c for c in candidates if c['positive']>=minimum]
            candidates=[c for c in candidates if (c['x'],c['y'])!=(job['x'],job['y'])]
            assert candidates,r['id']
            c=min(candidates,key=lambda c:stable(f"ordinary|{kind}|{r['id']}|{c['x']}|{c['y']}"))
            job['x']=c['x'];job['y']=c['y']
        if kind!='replay':
            sources.add(r['source']);audit.append(dict(step=i+1,kind=kind,id=r['id'],tone=r.get('tone'),ordinary=ordinary,old_xy=[item['x'],item['y']],new_xy=[job['x'],job['y']]))
            keys=['target','trusted_reference']+(['input','alpha_support','full_coverage_condition'] if kind=='material' else [])
            assets=[(r[k],r['hashes'][k]) for k in keys]
            trust=np.asarray(Image.open(r['trusted_reference']).convert('L'))[job['y']:job['y']+512,job['x']:job['x']+512]>0
            assert trust.sum()>=1024
            if kind=='material':assert (np.asarray(Image.open(r['full_coverage_condition']).convert('L'))[job['y']:job['y']+512,job['x']:job['x']+512]>0).any()
        else:assets=[(job['cache'],job['cache_sha256'])];assert job==item
        for path,h in assets:
            if path not in verified:assert sha(path)==h,path;verified.add(path)
        assert {k:v for k,v in job.items() if k not in ['x','y']}=={k:v for k,v in item.items() if k not in ['x','y']}
        new.append(job)
    assert not sources.intersection(p['calibration_sources']+p['assessment_sources'])
    assert sum(a['ordinary'] for a in audit if a['kind']=='material')==500
    assert sum(a['ordinary'] for a in audit if a['kind']=='clean')==250
    for tone in ['light','dark']:assert sum(a['ordinary'] for a in audit if a['kind']=='material' and a['tone']==tone)==250
    def fn(path,name):
        source=Path(path).read_text(encoding='utf-8');tree=ast.parse(source)
        return ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name))
    for name in ['train','evaluate']:assert fn(runner,name)==fn(ROOT/'scripts/training/train_detector_interleave_20261114.py',name)
    write(out/'schedule.json',new);write(out/'window_changes.json',audit)
    plan=dict(scope='Same rows and interleaved order; only ordinary/hard window mixture. 500 material ordinary+500 original hard,250 clean ordinary+250 original hard;1000 exact replay. No score-based ranking for ordinary windows.',material_assignment='Parity of donor index + detail flag + dark flag; each donor two ordinary and two hard, each tone/view125 ordinary125 hard.',ordinary_selection='Stable hash among valid9-grid windows excluding original hard crop; materialpositive>=max(8,ceil(.02*maxpositive)), clean trusted>=1024. No evaluation selection.',inherited_mining_sha256=sha(MINING/'mining_plan.json'),repair_acceptance='Fixed6 material+8 real comparisons vs interleave with same latest SDXL LoRA/CFG1/1024. Report tone means and individual regressions. Bright mean visibleMSE lower, dark mean no worse, six-case normalMAE no worse; visual acceptance required. Known subset not blind generalization.',no_extension=True)
    write(out/'mining_plan.json',plan)
    protocol={**p,'script_sha256':sha(runner),'schedule_sha256':sha(out/'schedule.json'),'preparation_script_sha256':sha(__file__),'mining_plan_sha256':sha(out/'mining_plan.json'),'prior_candidate_config':str(PRIOR/'detector.json'),'prior_candidate_config_sha256':sha(PRIOR/'detector.json'),'prior_candidate_report':'docs/detector_interleave_20261114.md','authorization':'2026-11-14 user says proceed to preserve dark capability, strengthen bright repair, constrain normal false edits; bounded mixed-window candidate and matched final repair comparison.','sampling_change':plan,'acceptance':'Same detector group gates as prior; final matched repair subset improvement and normal protection plus visual review decide. No promotion/extension.'}
    write(out/'protocol.json',protocol)
    write(out/'order_verification.json',dict(passed=True,row_order_exact=True,replay_exact=True,only_crop_coordinates_changed=True,changed_material_crops=500,changed_clean_crops=250,training_function_exact=True,evaluation_function_exact=True,assets_verified=len(verified),source_disjoint=True))
    clean=[x for x,a in zip(new,old) if x['kind']=='clean' and (x['x'],x['y'])!=(a['x'],a['y'])][:12]
    board=Image.new('RGB',(1024,846),'white');draw=ImageDraw.Draw(board)
    for j,x in enumerate(clean):
        im=Image.open(x['row']['target']).convert('RGB').crop((x['x'],x['y'],x['x']+512,x['y']+512)).resize((256,256));xx=j%4*256;yy=j//4*282;board.paste(im,(xx,yy));draw.text((xx+3,yy+260),x['row']['source'],fill='black')
    board.save(out/'ordinary_clean_review.jpg',quality=95);write(out/'ordinary_clean_review_ids.json',[x['row']['source'] for x in clean])
    print('Prepared mixed windows, exact rows/order/replay/recipe verified.',flush=True)
