"""Cross detector choice with frozen repair components on paired development inputs."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from integrated_repair_20261118 import BASE, OUT as PRIOR, Selector, inventory, transitions, blend
from integrated_repair_20261118 import im, sha, read, write, np, torch, cv2
from analyze_selector_location_20261121 import paired

OUT = BASE/'system_ablation_20261124'
DATA = ['material_fusion', 'thin_fusion']
DETECTORS = ['current','eomt','fusion']
ARMS = ['SDXL','Inverse','Equal','Hard','Smooth']


def evaluate(task):
    group, detector = task
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    archive = {r['id']:r for r in read(PRIOR/(group+'.json'))}
    equal = {r['id']:r for r in read(BASE/'selector_location_20261121'/(group+'.json'))}
    selector = Selector()
    rows = []
    for c in inventory(group):
        old = archive[c['id']]
        root = c['base'].parent
        mask_path, rgb_path = root/(detector+'_mask.png'), root/(detector+'.png')
        record = read(root/(detector+'.json'))
        assert sha(c['input']) == old['input_sha256'] == record['input_sha256']
        assert sha(mask_path)==record['mask_sha256'] and sha(rgb_path)==record['output_sha256']
        if detector=='fusion':
            assert old['mask_sha256']==record['mask_sha256'] and old['base_sha256']==record['output_sha256']
            scores = {a:old['metrics'][a] for a in ARMS if a!='Equal'}
            scores['Equal']=equal[c['id']]['metrics']['raw_equal']
            for a in ['Observation','Combined','CombinedContour']:
                scores[a]=old['metrics'][a]
        else:
            y, base, m = im(c['input']), im(rgb_path), im(mask_path,'L')>0
            hard, route, inverse, _, _ = selector.apply(y,m,base)
            smooth = blend(inverse,base,m,transitions(m,route,base)[0])
            avg = y.copy()
            avg[m]=((inverse[m].astype('uint16')+base[m]+1)//2).astype('uint8')
            target = im(c['target'])
            visible, normal = im(c['visible'],'L')>0, im(c['alpha'],'L')==0
            if 'trusted_reference' in c:
                normal &= im(c['trusted_reference'],'L')>0
            scores={}
            for a,rgb in zip(ARMS,[base,inverse,avg,hard,smooth]):
                assert np.array_equal(rgb[~m],y[~m])
                d=rgb.astype('int16')-target
                scores[a]={'visible':float(np.square(d[visible].astype(float)).mean()) if visible.any() else None,
                           'normal':float(np.abs(d[normal]).mean())}
            if group=='material_fusion':
                assert np.isclose(scores['SDXL']['visible'],record['metrics']['visible_damage_mse'])
        rows.append(dict(id=c['id'],source=c['source'],tone=c['tone'],metrics=scores))
    assert len(rows)==(250 if group=='material_fusion' else 120)
    write(OUT/(group+'_'+detector+'.json'),rows)


def summarize():
    assessment=read(BASE/'real_red_fusion_20261118/protocol_v2.json')['assessment_sources']
    summary={}
    for group in DATA:
        rows={k:read(OUT/(group+'_'+k+'.json')) for k in DETECTORS}
        ref=rows['fusion']
        assert all([(r['id'],r['source']) for r in part]==[(r['id'],r['source']) for r in ref] for part in rows.values())
        subsets={'all':[i for i,r in enumerate(ref) if r['metrics']['SDXL']['visible'] is not None]}
        for tone in ('light','dark'):
            subsets[tone]=[i for i in subsets['all'] if ref[i]['tone']==tone]
        if group=='material_fusion':
            subsets['assessment']=[i for i in subsets['all'] if ref[i]['source'] in assessment]
        else:
            subsets['identity']=[i for i,r in enumerate(ref) if r['metrics']['SDXL']['visible'] is None]
        for subset,ix in subsets.items():
            arms={f'{k}/{a}':[part[i]['metrics'][a] for i in ix] for k,part in rows.items() for a in part[0]['metrics']}
            result=dict(n=len(ix),sources=len({ref[i]['source'] for i in ix}),means={},contrasts={})
            comparisons=[('fusion/Smooth',k+'/'+a) for k,a in product(DETECTORS,ARMS) if (k,a)!=('fusion','Smooth')]
            comparisons += [('fusion/SDXL','current/SDXL'),('fusion/SDXL','eomt/SDXL'),('fusion/Hard','fusion/Equal'),
                            ('fusion/Combined','fusion/Smooth'),('fusion/CombinedContour','fusion/Combined')]
            for f in ['visible','normal']:
                if arms['fusion/Smooth'][0][f] is None: continue
                values={k:np.array([r[f] for r in arm]) for k,arm in arms.items()}
                result['means'][f]={k:float(v.mean()) for k,v in values.items()}
                result['contrasts'][f]={x+' minus '+y:paired([ref[i] for i in ix],values[x]-values[y],np.ones(len(ix))) for x,y in comparisons}
            summary[group+'/'+subset]=result
    write(OUT/'summary.json',summary)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(evaluate,product(DATA,DETECTORS)))
    summarize()
