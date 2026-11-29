"""Independent renderer and pixel/repair replay for the R2 geometry diagnosis."""
from __future__ import annotations
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scripts.diagnostics import diagnose_r2_miss_geometry as d


def main():
    cv2.setNumThreads(1); p=d.frozen(); rows=d.read(d.OUT/'records.json'); tracks=d.read(d.OUT/'instances.json')
    by_key={mode:{(r['id'],r['instance']):r for r in values} for mode,values in tracks.items()}
    ref=d.read(d.PARENT/'records.json'); ref={r['case']['id']:r for r in ref}
    track_checks=repair_checks=0
    for i,r in enumerate(rows,1):
        c=r['case']; clean=d.previous.base.image(p['sources'][c['source_id']]['clean_path'])
        x,y,inv,owners=d.previous.base.render.withheld_r2(clean,c['source_id'],c['width'],c['delta'],c['polarity'])
        assert (d.digest(x),d.digest(y),d.digest(inv),d.digest(owners))==(c['image_digest'],c['truth_digest'],c['invisible_digest'],c['instance_digest'])
        traced=d.load_inputs(c,p); assert all(np.array_equal(a,b) for a,b in zip((x,clean,y,inv),traced[:4]))
        g=traced[-1]; parts=traced[-2]
        assert np.array_equal(g['axis'],(g['distance']==0)&(owners>0))
        file=d.PARENT/'masks'/(c['id']+'.npz'); assert d.sha(file)==ref[c['id']]['mask_file_sha256']
        with np.load(file) as z: masks={k:z[k] for k in z.files}
        a,b=masks['control_selected'],masks['paired_selected']
        for mode in d.previous.MODES:
            for ident in range(1,5):
                item=by_key[mode][(c['id'],ident)]
                local=y & (owners==ident); axis=local & g['axis']
                assert item['truth_pixels']==int(local.sum()) and item['axis_pixels']==int(axis.sum())
                for arm in d.ARMS:
                    tp=masks[arm+'_'+mode] & local
                    distance=distance_transform_edt(~tp) if tp.any() else np.full(tp.shape,np.inf)
                    hit=int((axis & (distance<=1)).sum())
                    assert hit==item['arms'][arm]['axis_radius1_hits']
                    assert int(tp.sum())==item['arms'][arm]['tp']
                track_checks+=1
        restored=b | (a & y)
        assert int((restored & y).sum())==int((a & b & y).sum())+int((a & ~b & y).sum())+int((~a & b & y).sum())
        assert np.array_equal(restored[~y],b[~y])
        for name,mask in [('restore_lost_visible',restored),('oracle_visible',y)]:
            repaired=cv2.inpaint(x,mask.astype(np.uint8)*255,3,cv2.INPAINT_TELEA) if mask.any() else x.copy()
            repaired[~mask]=x[~mask]
            assert d.digest(mask)==r['repair'][name]['mask_digest'] and d.digest(repaired)==r['repair'][name]['repair_digest']
            squared=(repaired.astype(np.float64)-clean.astype(np.float64))**2
            assert abs(float(squared.mean())-r['repair'][name]['errors']['whole_mse'])<1e-12
            error=squared.mean(2)
            for part,region in parts.items():
                assert abs(float(error[region].sum()/error.size)-r['repair'][name]['errors'][part+'_contribution'])<1e-12
            repair_checks+=1
        assert sum(r['events'].values())==r['truth_pixels']
        assert sum(r['part_pixels'].values())==r['truth_pixels']
        if i%36==0: print('VERIFIED',i,'/144',flush=True)
    summary=d.read(d.OUT/'analysis.json'); previous=d.read(d.PARENT/'analysis.json')['r2_withheld']
    for mode in d.previous.MODES:
        for arm in d.ARMS:
            assert abs(summary['overall'][mode]['arms'][arm]['pixel_recall_source_macro']-previous[mode][arm]['source_macro_recall'])<1e-12
    for path,h in d.read(d.OUT/'reference_manifest.json').items(): assert d.sha(path)==h,path
    d.write('verification.json',dict(status='passed',frozen_generator_independent_replays=len(rows),
        instance_mode_checks=track_checks,axis_radius1_verified_via_independent_edt=True,diagnostic_repair_replays=repair_checks,
        source_macro_matches_previous_modes=True,historical_inputs_unchanged=True,original_repair_replays=d.read(d.OUT/'execution_verification.json')['original_repair_replays'],
        training_updates=0,model_forward_calls=0,script_sha256=d.sha(__file__),completed_utc=d.previous.base.now()))


if __name__=='__main__': main()
