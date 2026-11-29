"""Replay metadata geometry, independently composite RGB and derive every label."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.data import build_mixed_damage_diagnostic as data
OUT=data.OUT
read,write,sha,image,digest=data.read,data.write,data.sha,data.image,data.digest


def blend(base,alpha,color):
    import numpy as np
    # Independent floating implementation of the frozen integer compositing rule.
    opacity=alpha.astype(np.float64)[...,None]/255.
    return np.rint(base.astype(np.float64)*(1-opacity)+color.astype(np.float64)[...,None]*opacity).clip(0,255).astype(np.uint8)


def label_expected(clean,native,alpha_l,alpha_s,outputs,kind):
    import numpy as np
    has_l=kind in ('line_only','line_then_spot','spot_then_line')
    has_s=kind in ('spot_only','line_then_spot','spot_then_line')
    ls=(alpha_l!=0)&has_l;ss=(alpha_s!=0)&has_s;support=ls|ss;final=outputs[kind]
    def visible(a,b):return np.any(np.abs(a.astype(np.int32)-b.astype(np.int32))>=3,axis=-1)
    total=visible(final,clean)&support
    lp=total&ls&visible(final,outputs['spot_only'] if has_s else clean)
    sp=total&ss&visible(final,outputs['line_only'] if has_l else clean)
    return {'line_support':ls,'spot_support':ss,'any_visible':total,'line_visible':lp,'spot_visible':sp,
        'support_overlap':ls&ss,'visible_overlap':lp&sp,'ignore_any':(support&~total)|(native&~total),
        'ignore_line':(ls&~lp)|(native&~lp),'ignore_spot':(ss&~sp)|(native&~sp),
        'normal_proxy':~(support|native),'ambiguous_visible':total&~(lp|sp),'line_hidden':ls&~lp,
        'spot_hidden':ss&~sp,'native_uncertainty':native,
        'order_sensitive':np.any(outputs['line_then_spot']!=outputs['spot_then_line'],axis=-1)&has_l&has_s}


def edge_cases():
    import numpy as np
    results=[]
    # These exercise hidden damage, exact cancellation, and threshold reinforcement.
    cases=[('opaque_top',100,255,200,255,30),('cancellation',128,255,160,255,128),
           ('subthreshold_reinforcement',100,128,104,128,104),('redundant_same_color',100,255,200,255,200)]
    for name,base,la,lc,sa,sc in cases:
        clean=np.full((1,1,3),base,np.uint8);native=np.zeros((1,1),bool)
        al,cl,ap,cp=[np.full((1,1),v,np.uint8) for v in (la,lc,sa,sc)]
        outputs={'control':clean,'line_only':blend(clean,al,cl),'spot_only':blend(clean,ap,cp)}
        outputs['line_then_spot']=blend(outputs['line_only'],ap,cp);outputs['spot_then_line']=blend(outputs['spot_only'],al,cl)
        expected=label_expected(clean,native,al,ap,outputs,'line_then_spot')
        packed,_=data.label_all(clean,native,al,ap,outputs)
        for key,bit in data.BITS.items():assert np.array_equal((packed['line_then_spot']&(1<<bit))!=0,expected[key])
        if name=='opaque_top':assert not expected['line_visible'].any() and expected['spot_visible'].all()
        elif name=='cancellation':assert not expected['any_visible'].any() and expected['ignore_any'].all()
        else:assert expected['ambiguous_visible'].all() and expected['ignore_line'].all() and expected['ignore_spot'].all()
        results.append({'case':name,'passed':True})
    return results


def verify():
    import cv2
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_dilation
    p=data.frozen();groups=read(OUT/'groups.json');records=read(OUT/'manifest.json');summary=read(OUT/'summary.json')
    assert len(groups)==80 and len(records)==400 and len({r['id'] for r in records})==400
    sources={r['source_id']:r for r in p['sources']}
    tr={r['source_id'] for r in records if r['role']=='train'};dev={r['source_id'] for r in records if r['role']=='development'}
    assert len(tr)==8 and len(dev)==12 and not tr&dev
    for key in ('content_group','clean_sha256','input_pixel_sha256'):
        assert not {r[key] for r in records if r['role']=='train'}&{r[key] for r in records if r['role']=='development'},key
    for source in sources.values():
        clean=image(source['clean_path'])
        with Image.open(source['original_path']) as original:crop=np.asarray(original.convert('RGB').crop(source['native_crop_box']))
        assert np.array_equal(clean,crop) and digest(clean)==source['pixel_sha256']
    labels_checked=0;geometry_checked=0;loaded=0;per_source_lines={};point_shapes={}
    totals={kind:{key:0 for key in data.BITS} for kind in data.KINDS}
    for g in groups:
        assert sha(ROOT/g['metadata'])==g['metadata_sha256'] and sha(ROOT/g['pack'])==g['pack_sha256']
        metadata=read(ROOT/g['metadata']);source=sources[g['source_id']]
        clean=image(source['clean_path']);native=image(source['ignore_path'],True)>0
        with np.load(ROOT/g['pack'],allow_pickle=False) as pack:arrays={k:pack[k] for k in pack.files}
        assert len(arrays)==9
        for key in ('line_alpha','line_paint','spot_alpha','spot_paint'):assert arrays[key].shape==(512,512) and arrays[key].dtype==np.uint8
        la,lc,sa,sc=[arrays[k] for k in ('line_alpha','line_paint','spot_alpha','spot_paint')]
        # Reconstruct the stored primitive records, not the seeded generation function.
        ra=np.zeros((512,512),np.uint8);rc=ra.copy()
        for line in metadata['line_primitives']:
            canvas=np.zeros_like(ra);cv2.polylines(canvas,[np.array(line['points'],np.int32)],False,255,line['width'],lineType=cv2.LINE_8)
            ra[canvas>0]=line['alpha'];rc[canvas>0]=line['paint']
        assert np.array_equal(ra,la) and np.array_equal(rc,lc)
        old=per_source_lines.setdefault(g['source_id'],(digest(la),digest(lc)))
        assert old==(digest(la),digest(lc))
        ra.fill(0);rc.fill(0)
        shape_sequence=[]
        for spot in metadata['spot_primitives']:
            rx,ry=spot['radius'];size=2*max(rx,ry)+5;mid=size//2
            patch=np.zeros((size,size),np.uint8);cv2.ellipse(patch,(mid,mid),(rx,ry),spot['angle'],0,360,spot['alpha'],-1,lineType=cv2.LINE_8)
            if spot['soft_edge']:patch=cv2.GaussianBlur(patch,(3,3),.5)
            x,y=spot['center'];box=(slice(y-mid,y+mid+1),slice(x-mid,x+mid+1));hit=patch!=0
            ra[box][hit]=patch[hit];rc[box][hit]=spot['paint']
            if spot['forced_line_center']:assert la[y,x]>0
            shape_sequence.append({key:spot[key] for key in ('radius','angle','alpha','paint','bright','soft_edge')})
        assert np.array_equal(ra,sa) and np.array_equal(rc,sc)
        assert len(shape_sequence)==(32 if g['density']=='sparse' else 160)
        assert point_shapes.setdefault((g['source_id'],g['density']),shape_sequence)==shape_sequence
        geometry_checked+=1
        outputs={'control':clean,'line_only':blend(clean,la,lc),'spot_only':blend(clean,sa,sc)}
        outputs['line_then_spot']=blend(outputs['line_only'],sa,sc);outputs['spot_then_line']=blend(outputs['spot_only'],la,lc)
        if g['layout']=='separated':
            margin=binary_dilation(la>0,structure=np.ones((3,3),bool),iterations=3)
            assert not np.any(margin&(sa>0));assert np.array_equal(outputs['line_then_spot'],outputs['spot_then_line'])
        else:assert np.any((la>0)&(sa>0)) and not np.array_equal(outputs['line_then_spot'],outputs['spot_then_line'])
        rr=[r for r in records if r['group_id']==g['id']]
        assert [r['condition'] for r in rr]==list(data.KINDS)
        for r in rr:
            kind=r['condition'];expected=label_expected(clean,native,la,sa,outputs,kind);code=arrays[r['label_key']]
            assert code.dtype==np.uint16 and code.shape==(512,512)
            assert digest(code)==r['label_pixel_sha256'] and digest(outputs[kind])==r['input_pixel_sha256']
            for key,bit in data.BITS.items():
                actual=((code>>bit)&1).astype(bool)
                assert np.array_equal(actual,expected[key]),(r['id'],key)
                count=int(actual.sum());assert count==r['counts'][key]==metadata['counts'][kind][key]
                totals[kind][key]+=count;labels_checked+=1
            assert np.array_equal(outputs[kind][expected['normal_proxy']],clean[expected['normal_proxy']])
            assert np.array_equal(outputs[kind][~(expected['line_support']|expected['spot_support'])],clean[~(expected['line_support']|expected['spot_support'])])
            for target,ignore in [('any_visible','ignore_any'),('line_visible','ignore_line'),('spot_visible','ignore_spot')]:
                assert not np.any(expected[target]&expected[ignore])
        # Exercise reference training loader on every condition of one source in each role.
        if g['source_id'] in (p['sources'][0]['source_id'],next(s['source_id'] for s in p['sources'] if s['role']=='development')):
            for r in rr:
                loaded_image,loaded_clean,loaded_labels=data.load_case(r)
                assert np.array_equal(loaded_image,outputs[r['condition']]) and np.array_equal(loaded_clean,clean)
                assert set(loaded_labels)==set(data.BITS);loaded+=1
    for kind in data.KINDS:
        assert summary['by_condition'][kind]['rows']==80
        for key,value in totals[kind].items():assert summary['by_condition'][kind][key]==value
    assert summary['unique_rgb_inputs']==len({r['input_pixel_sha256'] for r in records})==240
    for role in ('train','development'):
        assert read(OUT/(role+'_manifest.json'))==[r for r in records if r['role']==role]
    result={'status':'passed','source_content_pixel_role_isolation':True,'native_crops_replayed':20,
        'layer_geometry_replayed_from_metadata':geometry_checked,'rgb_conditions_replayed_float64_vs_uint32':400,
        'label_bit_planes_independently_verified':labels_checked,'reference_loader_conditions_checked':loaded,
        'separated_margin_and_order_invariance':True,'crossing_overlap_and_order_effects':True,
        'hidden_cancellation_redundancy_checks':edge_cases(),'all_summaries_verified':True,
        'model_inference_calls':0,'training_updates':0,
        'hashes':{name:sha(OUT/name) for name in ('protocol.json','groups.json','manifest.json','train_manifest.json','development_manifest.json','summary.json')},
        'verification_code_sha256':sha(Path(__file__))}
    data.frozen();write(OUT/'verification.json',result)
    print(json.dumps({k:result[k] for k in ('status','rgb_conditions_replayed_float64_vs_uint32','label_bit_planes_independently_verified','reference_loader_conditions_checked')},ensure_ascii=False),flush=True)


if __name__=='__main__':verify()
