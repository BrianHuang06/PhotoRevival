"""Paired, source-clustered summary and navigable crop gallery."""
import html
from functools import lru_cache
from ablate_selector_location_20261121 import GROUPS, OUT, PRIOR, BASE, ARMS, read, write, np


@lru_cache(None)
def draws(n):
    return np.random.default_rng(20261121).multinomial(n, np.full(n, 1/n), size=10000)


def paired(rows, values, counts):
    sources, index = np.unique([r['source'] for r in rows], return_inverse=True)
    numerator = np.bincount(index, weights=values)
    denominator = np.bincount(index, weights=counts)
    if not denominator.sum():
        return None
    replicas = draws(len(sources))
    den = replicas @ denominator
    sampled = ((replicas @ numerator)[den > 0] / den[den > 0])
    return dict(delta=float(numerator.sum()/denominator.sum()),
                ci=np.quantile(sampled, [.025,.975]).tolist())


def summarize(rows):
    result = dict(cases=len(rows), sources=len({r['source'] for r in rows}),
                  varying=sum(r['varying'] for r in rows), means={}, contrasts={})
    for metric in ['visible','normal','seam_sum']:
        valid = [r for r in rows if r['metrics']['raw_local'][metric] is not None]
        if not valid:
            continue
        denom = np.array([r['edges'] if metric == 'seam_sum' else 1 for r in valid])
        if denom.sum() == 0:
            continue
        arms = {key:np.array([r['metrics'][key][metric] for r in valid])
                for key in valid[0]['metrics']}
        result['means'][metric] = {key:float(val.sum()/denom.sum()) for key,val in arms.items()}
        comparisons = {}
        for branch in ['raw_', 'corrected_']:
            for x,y in [('local','image'),('local','component'),('local','block'),
                        ('component','image'),('block','image'),('image','equal'),('local','equal')]:
                delta = arms[branch+x]-arms[branch+y]
                info = paired(valid,delta,denom)
                if metric != 'seam_sum':
                    info['wins_ties_losses'] = [int(np.sum(delta < -1e-9)),
                                                int(np.sum(np.abs(delta) <= 1e-9)),
                                                int(np.sum(delta > 1e-9))]
                comparisons[branch+x+'-'+y] = info
        result['contrasts'][metric] = comparisons
    return result


def calibrated_controls():
    protocol = read(BASE/'real_red_fusion_20261118/protocol_v2.json')
    material = read(OUT/'permutation_material_fusion.json')
    thin = read(OUT/'permutation_thin_fusion.json')
    train = [r for r in material if r['source'] in protocol['calibration_sources']]
    assessment = [r for r in material if r['source'] in protocol['assessment_sources']]
    assert len(train)==83 and len(assessment)==167
    train_sources = {r['source'] for r in train}
    assert len(train_sources)==10 and not train_sources.intersection(r['source'] for r in assessment+thin)
    result = {}
    for branch in ['raw','corrected']:
        a,b = [sum(r['metrics'][branch][key] for r in train) for key in ['a','b']]
        weight = float(np.clip(-b/(2*a),0,1))
        result[branch] = dict(weight=weight)
        for name,rows in [('assessment',assessment),('expanded',thin)]:
            m = [r['metrics'][branch] for r in rows]
            fixed = np.array([r['a']*weight**2+r['b']*weight+r['c'] for r in m])
            result[branch][name] = dict(fixed=float(fixed.mean()), local=float(np.mean([r['local'] for r in m])),
                local_minus_fixed=paired(rows,[r['local']-f for r,f in zip(m,fixed)],np.ones(len(m))))
    return result


def main():
    assessment = set(read(BASE/'real_red_fusion_20261118/protocol_v2.json')['assessment_sources'])
    groups = {}
    perm = {}
    links = []
    distinct = set()
    for name, expected in GROUPS.items():
        rows = read(OUT/(name+'.json'))
        previous = {r['id']:r for r in read(PRIOR/(name+'.json'))}
        assert len(rows) == len(previous) == expected == len({r['id'] for r in rows})
        distinct.update(previous[r['id']]['input_sha256'] for r in rows)
        parts = []
        for r in rows:
            jpg = name+'/'+r['id']+'.jpg'
            assert (OUT/jpg).is_file()
            parts.append('<a href="'+html.escape(jpg,quote=True)+'">'+html.escape(r['id'])+'</a>')
        links.append('<details><summary>'+name+' ('+str(len(rows))+')</summary><p><a href="'+name+'.json">逐例记录</a></p><p>'+' · '.join(parts)+'</p></details>')
        if name.startswith('real'):
            groups[name]=dict(cases=len(rows), varying=sum(r['varying'] for r in rows),
                              empty=sum(r['n']==0 for r in rows))
            continue
        active = [r for r in rows if r['metrics']['raw_local']['visible'] is not None]
        subsets = {'all':active,'varying':[r for r in active if r['varying']]}
        if name.startswith(('material','thin')):
            subsets.update({tone:[r for r in active if r['tone']==tone] for tone in ['light','dark']})
        if name.startswith('material'):
            subsets['assessment']=[r for r in active if r['source'] in assessment]
            assert len(subsets['assessment'])==167
        if name.startswith('thin'):
            subsets['identity']=[r for r in rows if r not in active]
            assert len(active)==96 and len(subsets['identity'])==24
        groups[name] = {k:summarize(v) for k,v in subsets.items() if v}
        for branch in ['raw','corrected']:
            if name not in ['material_fusion','thin_fusion']:
                continue
            shuffled=read(OUT/('permutation_'+name+'.json'))
            assert [r['id'] for r in shuffled]==[r['id'] for r in active]
            delta=[r['metrics'][branch]['local']-r['metrics'][branch]['permuted'] for r in shuffled]
            perm[name+'_'+branch] = dict(means={k:float(np.mean([r['metrics'][branch][k] for r in shuffled]))
                                               for k in ['local','image','permuted']},
                                        contrast=paired(shuffled,delta,np.ones(len(delta))))
    result = dict(groups=groups,permutation=perm,calibrated_constant=calibrated_controls(),
                  configurations=sum(GROUPS.values()),distinct_inputs=len(distinct))
    write(OUT/'summary.json',result)
    contents = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>修复选择器消融对照</title>
    <style>body{max-width:920px;margin:3em auto;padding:0 1em;font:17px/1.7 system-ui}details{margin:.7em 0}a{color:#145a83}img{max-width:100%}</style>
    <h1>修复选择器消融对照</h1><p>每张局部图从左到右依次为破损输入、整图选区均值、连通区域均值、原局部权重、干净参考。真实照片只有前四列。展示原始 SDXL 分支。裁剪中心按局部权重与整图均值输出的分歧选取。</p>
    <p><a href="../../../docs/selector_location_ablation_20261121.md">实验报告</a> · <a href="summary.json">全分层数值及区间</a> · <a href="protocol.json">实验配置</a></p>"""
    for name in ['material_fusion','thin_fusion']:
        records=read(OUT/(name+'.json'))
        ordered=sorted((r for r in records if r['metrics']['raw_local']['visible'] is not None),
                       key=lambda r:r['metrics']['raw_local']['visible']-r['metrics']['raw_image']['visible'])
        for label,r in [('收益最大',ordered[0]),('退步最大',ordered[-1])]:
            contents+=f"<p>{name} · {label} · {r['id']}<br><img src='{name}/{r['id']}.jpg'></p>"
    (OUT/'index.html').write_text(contents+'<h2>全部局部图</h2>'+''.join(links)+'</html>',encoding='utf8')


if __name__=='__main__':
    main()
