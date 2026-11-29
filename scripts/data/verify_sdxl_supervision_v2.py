"""Independent exhaustive release check; no model initialization or training."""
from collections import Counter, defaultdict
import hashlib
import json
import numpy as np
import cv2
from scripts.data.prepare_sdxl_supervision_20261110 import ROOT, read, write, sha, image, binary
from scripts.data.finalize_sdxl_supervision_v2 import OUT, OLD, DEST, V1


def main():
    protocol=read(DEST/'protocol.json')
    assert sha(DEST/'manifest.json') == protocol['manifest_sha256']
    assert sha(DEST/'review_decisions.json') == protocol['review_sha256']
    assert sha(DEST/'training_conditions.json') == protocol['conditions_sha256']
    assert sha(ROOT/'configs/research_method_lock.json') == protocol['method_lock_sha256']
    train, val = read(DEST/'train.json'), read(DEST/'validation.json')
    assert read(DEST/'manifest.json') == train+val
    reviews=read(DEST/'review_decisions.json'); sources=read(DEST/'sources.json')
    original_sources=read(OLD/'training_sources.json')
    assert len(reviews)==len({r['id'] for r in reviews})==571
    assert {r['id'] for r in reviews}=={r['id'] for r in original_sources}
    accepted={r['id'] for r in reviews if r['status']=='accepted'}
    assert {r['dataset_id'] for r in train}==accepted
    assert all(n==4 for n in Counter(r['dataset_id'] for r in train).values())
    old_cases={r['id']:r for r in read(OLD/'supervision_inventory.json')}
    seen={}; content={}; pixels={}; checked={}
    for i,r in enumerate(train+val):
        for field,expected in r['hashes'].items():
            if r[field] not in checked:
                checked[r[field]]=sha(r[field])
            assert checked[r[field]]==expected,(r['id'],field)
        assert seen.setdefault(r['source'],r['split'])==r['split']
        assert content.setdefault(r['content_group'],r['split'])==r['split']
        clean,inp=image(r['target']),image(r['input'])
        assert clean.shape==inp.shape==(512,512,3)
        pixelsha=hashlib.sha256(clean.tobytes()).hexdigest()
        assert pixels.setdefault(pixelsha,r['split'])==r['split']
        delta=np.abs(clean.astype(np.int16)-inp.astype(np.int16)).max(axis=2)
        auto,alpha,trust,unknown,e,repair,protect,full=[binary(r[k]) for k in
            ('automatic','alpha_support','trusted_reference','uncertain','effective_damage','repair','protect','full_coverage_condition')]
        assert all(a.shape==(512,512) for a in (auto,alpha,trust,unknown,e,repair,protect,full))
        assert np.array_equal(unknown,~trust)
        assert np.array_equal(e,(delta>2)&alpha&trust)
        assert np.array_equal(repair,auto&e)
        assert np.array_equal(protect,auto&~alpha&trust)
        assert np.array_equal(full,(cv2.dilate(alpha.astype(np.uint8),np.ones((5,5),np.uint8))>0)&trust)
        assert not np.any((repair|protect)&unknown) and not np.any(repair&protect)
        assert not np.any((delta>0)&~alpha)
        assert r['repair_pixels']==int(repair.sum()) and r['protect_pixels']==int(protect.sum())
        if r['kind']=='identity':
            assert np.array_equal(clean,inp) and not alpha.any()
        if r['split']=='train':
            for name,expected in [('full_coverage_repair',full&e),('full_coverage_protect',full&~alpha&trust)]:
                actual=binary(r[name]);assert np.array_equal(actual,expected)
                assert r[name+'_pixels']==int(actual.sum())
            old=old_cases[r['id']]
            for name,legacy in [('input','input'),('target','target'),('automatic','automatic'),('alpha_support','damage')]:
                assert sha(old[legacy])==r['hashes'][name],(r['id'],name,'historical bytes changed')
        if (i+1)%400==0:
            print('Verified',i+1,'rows',flush=True)
    # Compare all non-path fields AND every byte hash, not merely validation IDs.
    old_val=read(V1/'validation.json')
    assert sha(V1/'validation.json')==protocol['validation_v1_manifest_sha256']
    assert len(val)==len(old_val)==116
    for new,old in zip(val,old_val):
        assert new.keys()==old.keys()
        for key,value in old.items():
            if key not in old['hashes']:
                assert new[key]==value,(old['id'],key)
            else:
                assert sha(old[key])==sha(new[key])==old['hashes'][key]
    for name in ('validation_reservation.json','test_reserve.json','overlap_audit.json'):
        assert sha(DEST/name)==sha(OLD/name)
    conditions=read(DEST/'training_conditions.json'); by_id={r['id']:r for r in train}
    assert len(conditions)==len({e['id'] for e in conditions})
    group_weights=defaultdict(float)
    actual_entries=set()
    for e in conditions:
        r=by_id[e['row_id']]; full=e['condition']=='full_coverage'
        assert e['source']==r['source'] and e['sampling_group']==r['sampling_group']
        assert e['condition'] in ('automatic','full_coverage')
        fields=('full_coverage_condition','full_coverage_repair','full_coverage_protect') if full else ('automatic','repair','protect')
        assert all(e[k]==r[f] for k,f in zip(('condition_mask','repair_mask','protect_mask'),fields))
        assert r[fields[1]+'_pixels']+r[fields[2]+'_pixels']>0
        assert not (full and r['kind']=='identity')
        expected_role='normal_only' if r['kind']=='identity' else 'repair' if r[fields[1]+'_pixels'] else 'protect_only'
        assert e['role']==expected_role
        group_weights[e['condition'],e['role'],e['sampling_group']]+=e['within_pool_group_weight']
        actual_entries.add((r['id'],e['condition']))
    expected_entries={(r['id'],c) for r in train for c in ('automatic','full_coverage')
        if (c=='automatic' and r['repair_pixels']+r['protect_pixels']>0) or
           (c=='full_coverage' and r['kind']!='identity' and r['full_coverage_repair_pixels']+r['full_coverage_protect_pixels']>0)}
    assert actual_entries==expected_entries
    assert all(abs(x-1)<1e-9 for x in group_weights.values())
    assert not read(DEST/'grouping_audit.json')['cross_split_candidates']
    from photo_revival.training.supervision_dataset import SupervisionDataset
    ds=SupervisionDataset(DEST,verify_hashes=True)
    exercised=[]
    for pool,groups in ds.pools.items():
        index=next(iter(next(iter(groups.values())).values()))[0]
        sample=ds[index]; flipped=ds.load(index,flip=True)
        for key in ('input','target','condition_mask','repair_mask','protect_mask','trusted_reference','uncertain','effective_damage'):
            assert sample[key].dtype==np.float32
            assert np.array_equal(flipped[key],sample[key][:,:,::-1])
        exercised.append(pool)
    # Previously frozen source row list remains untouched.
    assert sha(ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110/train_rows.json')==read(OLD/'audit.json')['historical_rows_sha256']
    report=dict(status='passed',rows_verified=len(train)+len(val),unique_assets_verified=len(checked),
        reviewed_training_sources=571,accepted_training_sources=len(accepted),train_rows=len(train),
        validation_rows_unchanged=len(val),source_split_conflicts=0,content_group_split_conflicts=0,
        decoded_target_split_conflicts=0,unknown_pixels_used_as_supervision=0,condition_entries_verified=len(conditions),
        loader_pools_exercised=exercised,joint_horizontal_flip_verified=True,
        all_train_inputs_targets_detector_masks_match_original=True,
        no_unreviewed_training_sources=True,training_started=False,
        manifest_sha256=sha(DEST/'manifest.json'),verifier_sha256=sha(__file__),
        loader_sha256=sha(ROOT/'src/photo_revival/training/supervision_dataset.py'))
    write(DEST/'verification.json',report);write(OUT/'verification.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
