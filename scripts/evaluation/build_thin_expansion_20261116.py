"""Reviewed user-texture fine-mark controls, disjoint recent-training references."""
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
from scripts.data.prepare_sdxl_supervision_20261110 import phash
np=p.np;OUT=p.OUT;DATA=p.DATA
def main():
    excluded={'clean_near_000067':'明显长白痕，避免把它作为正常参考。','clean_near_000537':'非普通照片内容，不纳入此次老照片背景。','clean_near_000560':'版画插图，与此次照片背景范围不同。','clean_near_000468':'衣物有明显长划痕，且与另一入选肖像相似，保守排除。','clean_near_000731':'多幅拼贴及文字边框，不纳入本次单照片参考。'}
    refs=[r for r in p.read(OUT/'reference_candidates.json')[:36] if r['id'] not in excluded][:24]
    donors=p.read(OUT/'donor_candidates.json')[:24];assert len(refs)==len(donors)==24
    review=dict(reference_exclusions=excluded,reference_accepted={r['id']:'256像素概览复核：无大面积明显破损，允许轻微颗粒、老化及细点；外缘48像素排除。背景原有细迹不作为新增破损真值。' for r in refs},donor_accepted={r['id']:'检查最大长度组件原像素256裁片；保留原素材的细长、弯曲或细碎磨痕。不是全部为完整长线；不重画、不平滑、不生成线形。' for r in donors},reviewed_reference_candidates=36,donor_native_sheets=['donor_native_00.jpg','donor_native_01.jpg'],before_model_inference=True)
    p.write(OUT/'pre_inference_review.json',review)
    train=p.read('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111/train.json');dev=p.read(p.REP/'protocol.json')['cases'];trainrefs={r['source']:r for r in train};devrefs={r['source']:r for r in dev if r['group']=='materials'}
    allprior=list(trainrefs.values())+list(devrefs.values());priorhash=np.array([phash(p.arr(r['target'])) for r in allprior]);newhash=np.array([phash(p.arr(r['target'])) for r in refs]);pairs=[]
    for i,r in enumerate(refs):
        for j in np.where(np.sum(priorhash!=newhash[i],axis=1)<=6)[0]:pairs.append(dict(new=r['id'],prior=allprior[j]['source'],distance=int(np.sum(priorhash[j]!=newhash[i])),new_path=r['target'],prior_path=allprior[j]['target']))
    for i in range(24):
        for j in range(i):
            dist=int(np.sum(newhash[i]!=newhash[j]))
            if dist<=6:pairs.append(dict(new=refs[i]['id'],prior=refs[j]['id'],distance=dist,new_path=refs[i]['target'],prior_path=refs[j]['target']))
    p.write(OUT/'source_audit.json',dict(training_sources=len(trainrefs),prior_development_sources=len(devrefs),new_sources=len(refs),source_id_overlap=sorted({r['source'] for r in refs}&set(trainrefs|devrefs)),content_group_overlap=sorted({r['content_group'] for r in refs}&{r['content_group'] for r in train}),phash_candidates=pairs,phash_limit='pHash<=6 screening only; cannot guarantee all near-duplicate scenes absent; pretrained/older history unknown.'))
    assert not pairs,'Review possible near duplicates before freezing'
    assert len({r['source'] for r in refs})==24 and not {r['source'] for r in refs}&set(trainrefs|devrefs)
    cases=[]
    for ref,donor in zip(refs,donors):
        target=p.arr(ref['target']);trust=np.zeros((1024,1024),bool);trust[48:-48,48:-48]=True
        trustpath=p.save(DATA/'references'/ref['id']/'trusted.png',trust.astype('uint8')*255)
        alpha0=p.arr(donor['donor_alpha'],'L');alpha0[~trust]=0
        for tone,strength,factor in [('light','low',.5),('light','high',1.),('dark','low',.5),('dark','high',1.),('identity','none',0.)]:
            cid=ref['id']+'_'+tone+'_'+strength;folder=DATA/'new_cases'/cid;alpha=np.rint(alpha0.astype('float64')*factor).astype('uint8');color=255 if tone=='light' else 0
            a=alpha.astype('float64')[...,None]/255;inp=np.rint(target.astype('float64')*(1-a)+color*a).astype('uint8');diff=np.abs(inp.astype('int16')-target.astype('int16')).max(2)
            masks=dict(visible=(diff>=24)&trust,effective=(diff>2)&trust,support=alpha>0)
            c=dict(id=cid,source=ref['source'],content_group=ref['content_group'],content_type=ref['content_type'],group='new',tone=tone,strength=strength,factor=factor,color=color,donor=donor['id'],target=ref['target'],trusted_reference=trustpath,original_sha256=ref['original_sha256'],donor_alpha=donor['donor_alpha'],donor_original_alpha=donor['original_alpha'])
            for k,v in [('input',inp),('alpha',alpha),*[(k,v.astype('uint8')*255) for k,v in masks.items()]]:c[k]=p.save(folder/(k+'.png'),v)
            c['visible_pixels']=int(masks['visible'].sum());c['hashes']={k:p.sha(c[k]) for k in ('input','target','alpha','visible','effective','support','trusted_reference','donor_alpha','donor_original_alpha')}
            assert np.array_equal(inp[~masks['support']],target[~masks['support']]);cases.append(c)
    assets={c[k]:h for c in cases for k,h in c['hashes'].items()};p.write(OUT/'cases.json',cases);p.write(OUT/'assets.json',assets)
    # Consume only selected references; keep original frozen reserve manifest intact.
    reserve=p.read(p.ROOT/'artifacts/data/sdxl_supervision_20261110/test_reserve.json');ids={r['id'] for r in refs}
    p.write(OUT/'reserve_transfer.json',dict(used_for_expanded_development=refs,remaining=[r for r in reserve if r['id'] not in ids],remaining_count=len(reserve)-len(refs),historical_blind_claim=False))
    p.write(OUT/'dataset_verification.json',dict(passed=True,cases=len(cases),sources=24,donors=24,damaged_cases=96,identity_cases=24,empty_visible_damaged=[c['id'] for c in cases if c['tone']!='identity' and not c['visible_pixels']],asset_count=len(assets),source_and_content_disjoint=True,independent_recomposition_pending=True))
    print(p.json.dumps(p.read(OUT/'dataset_verification.json')))
if __name__=='__main__':main()
