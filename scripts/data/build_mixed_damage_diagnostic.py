"""Native512 paired mixed-damage diagnostic, with independently traceable layers.

No detector/repair inference. Store integer alpha/paint layers and packed labels;
reconstruct RGB inputs on demand instead of duplicating hundreds of photographs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.diagnostics.prepare_spot_detection_smallfit import read,write,sha,rel,digest,image

OUT=ROOT/'artifacts/datasets/mixed_damage_diagnostic_20261027'
NATIVE=ROOT/'artifacts/evaluations/segformer_original_pixel_crops_20261024'
ROLES=ROOT/'artifacts/evaluations/segformer_geometry_matched_rendering_20261025/protocol.json'
KINDS=('control','line_only','spot_only','line_then_spot','spot_then_line')
BITS={'line_support':0,'spot_support':1,'any_visible':2,'line_visible':3,'spot_visible':4,
      'support_overlap':5,'visible_overlap':6,'ignore_any':7,'ignore_line':8,'ignore_spot':9,
      'normal_proxy':10,'ambiguous_visible':11,'line_hidden':12,'spot_hidden':13,
      'native_uncertainty':14,'order_sensitive':15}


def seed(key):
    return int.from_bytes(hashlib.sha256(('mixed-damage-diagnostic-v1:'+key).encode()).digest()[:8],'little')


def freeze():
    import numpy as np
    from PIL import Image
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists()
    roles=read(ROLES);native=read(NATIVE/'sources.json')['rows']
    train_pool=sorted({r['source_id'] for r in roles['train']})
    train=sorted(train_pool,key=lambda sid:hashlib.sha256(('mixed-damage-diagnostic-v1:'+sid).encode()).hexdigest())[:8]
    dev=sorted({r['source_id'] for r in roles['evaluation']['development']})
    regression=sorted({r['source_id'] for r in roles['evaluation']['confirmation']})
    assert len(dev)==12 and not set(train)&set(dev)
    source_map={r['source_id']:r for r in native};sources=[]
    refs={rel(ROLES):sha(ROLES),rel(NATIVE/'sources.json'):sha(NATIVE/'sources.json'),rel(Path(__file__)):sha(Path(__file__)),
          rel(ROOT/'scripts/diagnostics/prepare_spot_detection_smallfit.py'):sha(ROOT/'scripts/diagnostics/prepare_spot_detection_smallfit.py')}
    for role,ids in [('train',train),('development',dev)]:
        for sid in ids:
            r=dict(source_map[sid]);r['role']=role;r['key']=hashlib.sha256(sid.encode()).hexdigest()[:12]
            for key in ('clean','original','ignore'):
                assert sha(r[key+'_path'])==r[key+'_sha256'];refs[rel(r[key+'_path'])]=r[key+'_sha256']
            clean=image(r['clean_path']);native_ignore=image(r['ignore_path'],True)
            assert clean.shape==(512,512,3) and native_ignore.shape==(512,512)
            with Image.open(r['original_path']) as original:
                direct=np.asarray(original.convert('RGB').crop(tuple(r['native_crop_box'])))
            assert np.array_equal(clean,direct) and r['resize'] is False
            sources.append(r)
    assert len({r['clean_sha256'] for r in sources})==20
    assert len({r['content_group'] for r in sources})==20
    groups=[{'id':r['key']+'_'+density+'_'+layout,'source_id':r['source_id'],'source_key':r['key'],'role':r['role'],
             'density':density,'layout':layout,'line_seed':seed(r['source_id']+':line'),
             'spot_seed':seed(r['source_id']+':spot:'+density),'placement_seed':seed(r['source_id']+':place:'+density+':'+layout)}
            for r in sources for density in ('sparse','dense') for layout in ('separated','crossing')]
    resources={'estimated_new_bytes':22000000,'max_new_bytes':40000000,'minimum_free_bytes':5000000000,
        'cache_retention':'Reference20existing native crops;80compressed uint8 layer/uint16 label packs, scalar manifests,8previews; reconstruct all400RGB conditions on demand. No checkpoints, probability caches or downloads.'}
    plan={'schema':'scratch-experiment-plan-v1','stage':'diagnostic',
        'question':'Can existing photographs support a reproducible mixed line/spot diagnostic with independently traceable class labels and overlap handling?',
        'decision_if_supported':'Retain a small verified on-demand dataset for a later independently planned mixed-damage evaluation; no automatic training.',
        'decision_if_rejected':'Stop dataset preparation on lineage, class-label, visibility or composition failures; never claim model improvement.',
        'hypothesis_evidence':['artifacts/evaluations/damage_type_routing_20261027/interpretation.json',
            'data/work/combined_damage_v1/audit.json'],
        'necessity':'Prior line and geometric-point evaluations cannot establish simultaneous multi-class performance. Current texture masks lack semantic per-class provenance; controlled layers isolate coexistence and ordering without new real annotations.',
        'pipeline':'detect_then_repair','new_real_annotations':False,'historical54_role':'regression_only',
        'teacher_is_ground_truth':False,'source_lineage_check':'Exact512pixel original-image crops replayed before freezing; source/content/hash-disjoint8train versus12historical-development sources.',
        'label_semantics':'Visible synthetic damage only; two class channels may overlap. Full-image visibility and class counterfactual visibility distinguished; hidden/cancelled/subthreshold injection ignored. Original clean-near photos are not human-certified damage-free.',
        'sources':{'train':train,'selection':dev,'regression':regression},'sources_verified_against_manifest':True,
        'resources':resources,'overwrite_historical_outputs':False,'runs':[],'run_count':0,'total_updates':0,
        'cache_inputs':[rel(NATIVE/'sources.json'),rel(ROLES)],
        'stop_conditions':['Exactly20sources,80groups and400logical conditions; no model training/inference or additional real annotation.',
            'Stop if original crop replay fails, source/content/hash roles overlap, labels contradict pixels or visibility, or spatial design fails.',
            'Separated groups must have zero support overlap and exact order invariance; crossing groups must have overlap and some order-sensitive pixels.',
            'Stop at40MBoutput or5GBminimum free; do not save a full RGB image cache.'],
        'output_directory':rel(OUT)}
    errors=check(plan);assert not errors,errors
    protocol={'schema':'mixed-damage-diagnostic-v1','sources':sources,'groups':groups,'conditions':list(KINDS),
        'source_selection':'First8frozen training sources by sha256(mixed-damage-diagnostic-v1:+source_id); all12existing development sources. No prediction-based filtering.',
        'generation':{'canvas':[512,512],'resize':False,'line_count':6,'line_widths':[1,2,3,1,2,3],
            'line_alpha_values':[96,160,224,96,160,224],'spot_counts':{'sparse':32,'dense':160},
            'spot_radius_range':[1,4],'spot_alpha_values':[64,128,224,255],
            'spot_polarity':'alternating bright/dark, known grayscale paint; occasional finite soft edge',
            'spatial_design':'same line layer across4groups/source; same point shapes/strengths within density. Separated placement excludes line support+3pixel margin. Crossing forces first quarter of point centers onto line support; remaining positions random/clustered.',
            'renderer':'integer alpha compositing: floor(((255-alpha)*under+alpha*paint+127)/255) independently perRGBchannel',
            'within_class_overlap':'latest primitive sets that class alpha/paint pixels; class-layer identity retained. Cross-class composition order explicitly recorded.'},
        'labels':{'visibility_threshold':3,'difference':'maximum absolute RGBdifference',
            'any_visible':'difference(final,background)>=3 within active support',
            'line_visible':'any_visible AND difference(final,spot-only-counterfactual)>=3 AND active_line_support',
            'spot_visible':'any_visible AND difference(final,line-only-counterfactual)>=3 AND active_spot_support',
            'ambiguous_visible':'any_visible AND neither class meets the3unit counterfactual contribution threshold; valid binary-damage positive but not assigned class positive',
            'ignore_any':'active_support AND NOT any_visible, OR native_uncertainty AND NOT any_visible',
            'ignore_line':'active_line_support AND NOT line_visible, OR native_uncertainty AND NOT line_visible',
            'ignore_spot':'active_spot_support AND NOT spot_visible, OR native_uncertainty AND NOT spot_visible',
            'normal_proxy':'outside all active synthetic support and existing native uncertainty; not certified real normal truth',
            'visible_overlap':'line_visible AND spot_visible; two classes nonexclusive',
            'packed_uint16_bits':BITS},
        'decision_scope':'Dataset correctness only; no detector or repair performance claimed.',
        'resources':resources,'references':refs,
        'limitations':['Procedural line/point layers define synthetic categories; texture-domain and real-damage transfer remain untested.',
            'Native512crops preserve pixels but are not whole-photo generalization.',
            'All12development sources were repeatedly used historically; no new blind-test claim.',
            'Counterfactual visibility is a reproducible attribution convention, not human semantics; overlapping effects can reinforce or cancel.',
            'Multiple variants, control repetitions and two equivalent nonoverlap orders are correlated, not independent photographs.',
            'Existing native-uncertainty masks are sparse and incomplete; backgrounds may contain old damage.',
            'Single generator family; no stain, tear, broad loss or global color/noise damage labels.']}
    write(OUT/'plan.json',plan);write(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n')
    write(OUT/'preflight.json',{'status':'passed','errors':errors,'native_crops_replayed':20,'training_sources':8,'development_sources':12,'groups':80,'conditions':400})
    write(OUT/'iteration_before.json',read(ROOT/'docs/scratch_detector_iteration.json'))
    write(OUT/'policy_before.json',read(ROOT/'docs/experiment_retrospective_20261025.json'))
    print('Frozen20sources,80groups,400logical conditions; no full RGB cache.',flush=True)


def frozen():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for path,h in p['references'].items():assert sha(ROOT/path)==h,path
    assert shutil.disk_usage(ROOT).free>p['resources']['minimum_free_bytes']
    assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<p['resources']['max_new_bytes']
    return p


def line_layer(group):
    import cv2
    import numpy as np
    rng=np.random.default_rng(group['line_seed']);alpha=np.zeros((512,512),np.uint8);paint=alpha.copy();primitives=[]
    for i,(width,strength) in enumerate(zip((1,2,3,1,2,3),(96,160,224,96,160,224))):
        center=rng.uniform(90,422,2);angle=rng.uniform(0,np.pi);length=rng.uniform(100,280)
        direction=np.array([np.cos(angle),np.sin(angle)]);cross=np.array([-direction[1],direction[0]])
        t=np.linspace(-.5,.5,41);bend=rng.uniform(-18,18)
        pts=np.rint(center+t[:,None]*length*direction+np.sin((t+.5)*np.pi)[:,None]*bend*cross).astype(np.int32)
        pts=np.clip(pts,10,501);canvas=np.zeros_like(alpha);cv2.polylines(canvas,[pts],False,255,width,lineType=cv2.LINE_8)
        support=canvas>0;color=int(rng.integers(220,251) if i%2==0 else rng.integers(5,36))
        alpha[support]=strength;paint[support]=color
        primitives.append({'points':pts.tolist(),'width':width,'alpha':strength,'paint':color,'bright':i%2==0})
    return alpha,paint,primitives


def spot_layers(group,line_alpha):
    import cv2
    import numpy as np
    shape_rng=np.random.default_rng(group['spot_seed']);rng=np.random.default_rng(group['placement_seed'])
    count=32 if group['density']=='sparse' else 160
    alpha=np.zeros((512,512),np.uint8);paint=alpha.copy();primitives=[]
    forbidden=cv2.dilate((line_alpha>0).astype(np.uint8),np.ones((7,7),np.uint8))>0
    anchors=np.argwhere(line_alpha>0);clusters=rng.uniform(32,480,(8,2))
    for i in range(count):
        rx,ry=map(int,shape_rng.integers(1,5,2));strength=(64,128,224,255)[i%4]
        color=int(shape_rng.integers(220,251) if i%2==0 else shape_rng.integers(5,36))
        size=2*max(rx,ry)+5;center=size//2;patch=np.zeros((size,size),np.uint8)
        angle=int(shape_rng.integers(0,180))
        cv2.ellipse(patch,(center,center),(rx,ry),float(angle),0,360,strength,-1,lineType=cv2.LINE_8)
        soft=i%3==0
        if soft:patch=cv2.GaussianBlur(patch,(3,3),.5)
        half=size//2;forced=group['layout']=='crossing' and i<count//4
        attempts=0
        while True:
            attempts+=1;assert attempts<=2000,'Unable to place point within frozen geometry constraints'
            if forced:
                y,x=map(int,anchors[int(rng.integers(len(anchors)))])
            elif group['density']=='dense':
                x,y=np.rint(clusters[i%8]+rng.normal(0,12,2)).astype(int).tolist()
            else:x,y=map(int,rng.integers(12,500,2))
            x=int(np.clip(x,half,511-half));y=int(np.clip(y,half,511-half))
            yy=slice(y-half,y+half+1);xx=slice(x-half,x+half+1)
            if group['layout']=='separated' and np.any(forbidden[yy,xx]&(patch>0)):continue
            break
        selected=patch>0;alpha_view=alpha[yy,xx];paint_view=paint[yy,xx]
        alpha_view[selected]=patch[selected];paint_view[selected]=color
        primitives.append({'center':[x,y],'radius':[rx,ry],'angle':angle,'alpha':strength,'paint':color,'bright':i%2==0,
            'soft_edge':soft,'forced_line_center':forced,'placement_attempts':attempts})
    return alpha,paint,primitives


def apply_layer(under,alpha,paint):
    import numpy as np
    a=alpha.astype(np.uint32)[...,None]
    return (((255-a)*under.astype(np.uint32)+a*paint.astype(np.uint32)[...,None]+127)//255).astype(np.uint8)


def render_all(clean,la,lc,sa,sc):
    line=apply_layer(clean,la,lc);spot=apply_layer(clean,sa,sc)
    return {'control':clean,'line_only':line,'spot_only':spot,
            'line_then_spot':apply_layer(line,sa,sc),'spot_then_line':apply_layer(spot,la,lc)}


def label_all(clean,native,la,sa,rendered):
    import numpy as np
    packed={};counts={}
    def different(a,b):return np.max(np.abs(a.astype(np.int16)-b.astype(np.int16)),axis=2)>=3
    for kind in KINDS:
        l=(la>0) if kind in ('line_only','line_then_spot','spot_then_line') else np.zeros(la.shape,bool)
        s=(sa>0) if kind in ('spot_only','line_then_spot','spot_then_line') else np.zeros(sa.shape,bool)
        value=rendered[kind];any_visible=different(value,clean)&(l|s)
        no_line=rendered['spot_only'] if s.any() else clean
        no_spot=rendered['line_only'] if l.any() else clean
        lp=any_visible&l&different(value,no_line);sp=any_visible&s&different(value,no_spot)
        code={'line_support':l,'spot_support':s,'any_visible':any_visible,'line_visible':lp,'spot_visible':sp,
            'support_overlap':l&s,'visible_overlap':lp&sp,'ignore_any':((l|s)&~any_visible)|(native&~any_visible),
            'ignore_line':(l&~lp)|(native&~lp),'ignore_spot':(s&~sp)|(native&~sp),
            'normal_proxy':~(l|s|native),'ambiguous_visible':any_visible&~(lp|sp),
            'line_hidden':l&~lp,'spot_hidden':s&~sp,'native_uncertainty':native,
            'order_sensitive':np.any(rendered['line_then_spot']!=rendered['spot_then_line'],axis=2) if l.any() and s.any() else np.zeros(l.shape,bool)}
        value=np.zeros(l.shape,np.uint16)
        for name,bit in BITS.items():value|=code[name].astype(np.uint16)<<bit
        packed[kind]=value;counts[kind]={name:int(mask.sum()) for name,mask in code.items()}
    return packed,counts


def unpack(code):
    return {name:(code&(1<<bit))>0 for name,bit in BITS.items()}


def build():
    import numpy as np
    p=frozen();assert not (OUT/'generation_started.json').exists()
    write(OUT/'generation_started.json',{'protocol_sha256':sha(OUT/'protocol.json'),'training':False,'inference':False})
    sources={r['source_id']:r for r in p['sources']};records=[];group_records=[]
    for i,group in enumerate(p['groups'],1):
        row=sources[group['source_id']];clean=image(row['clean_path']);native=image(row['ignore_path'],True)>0
        la,lc,lines=line_layer(group);sa,sc,spots=spot_layers(group,la)
        rendered=render_all(clean,la,lc,sa,sc);packed,counts=label_all(clean,native,la,sa,rendered)
        overlap=int(((la>0)&(sa>0)).sum())
        if group['layout']=='separated':assert overlap==0 and np.array_equal(rendered['line_then_spot'],rendered['spot_then_line'])
        else:assert overlap>0 and np.any(rendered['line_then_spot']!=rendered['spot_then_line'])
        assert counts['line_only']['line_visible']>0 and counts['spot_only']['spot_visible']>0
        pack_path=OUT/'packs'/(group['id']+'.npz');pack_path.parent.mkdir(exist_ok=True);assert not pack_path.exists()
        np.savez_compressed(pack_path,line_alpha=la,line_paint=lc,spot_alpha=sa,spot_paint=sc,
                            **{kind+'_labels':packed[kind] for kind in KINDS})
        metadata=OUT/'metadata'/(group['id']+'.json')
        write(metadata,dict(group,line_primitives=lines,spot_primitives=spots,overlap_support_pixels=overlap,
            source_ref=row['key'],pack=rel(pack_path),pack_sha256=sha(pack_path),counts=counts))
        group_records.append(dict(group,pack=rel(pack_path),pack_sha256=sha(pack_path),metadata=rel(metadata),metadata_sha256=sha(metadata)))
        for kind in KINDS:
            masks=unpack(packed[kind]);support=masks['line_support']|masks['spot_support']
            assert np.array_equal(rendered[kind][~support],clean[~support])
            assert not np.any(masks['any_visible']&masks['ignore_any'])
            assert not np.any(masks['line_visible']&masks['ignore_line'])
            assert not np.any(masks['spot_visible']&masks['ignore_spot'])
            records.append({'id':group['id']+'__'+kind,'group_id':group['id'],'source_id':row['source_id'],'content_group':row['content_group'],
                'role':row['role'],'density':group['density'],'layout':group['layout'],'condition':kind,
                'clean_path':rel(row['clean_path']),'clean_sha256':row['clean_sha256'],'native_ignore_path':rel(row['ignore_path']),
                'native_ignore_sha256':row['ignore_sha256'],'pack':rel(pack_path),'pack_sha256':sha(pack_path),
                'label_key':kind+'_labels','input_pixel_sha256':digest(rendered[kind]),'label_pixel_sha256':digest(packed[kind]),
                'counts':counts[kind],'input_size':[512,512],'resize':False,'rgb_materialized':False})
        if i%20==0:print('Generated',i,'/80groups',flush=True)
    write(OUT/'groups.json',group_records);write(OUT/'manifest.json',records)
    for role in ('train','development'):write(OUT/(role+'_manifest.json'),[r for r in records if r['role']==role])
    summary={'status':'generated_pending_independent_verification','sources':20,'training_sources':8,'development_sources':12,
        'groups':len(group_records),'logical_conditions':len(records),'train_conditions':sum(r['role']=='train' for r in records),
        'development_conditions':sum(r['role']=='development' for r in records),
        'unique_rgb_inputs':len({r['input_pixel_sha256'] for r in records}),
        'by_condition':{kind:{'rows':sum(r['condition']==kind for r in records),
            **{key:sum(r['counts'][key] for r in records if r['condition']==kind) for key in BITS}} for kind in KINDS},
        'training_updates':0,'model_inference_calls':0,'downloads':0,'default_changed':False,
        'new_bytes':sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())}
    write(OUT/'summary.json',summary);frozen()
    print(json.dumps({k:summary[k] for k in ('sources','groups','logical_conditions','unique_rgb_inputs','new_bytes')}),flush=True)


def load_case(record,with_labels=True):
    """Reference loader for later experiments; clean image is for rendering, never detector input."""
    import numpy as np
    assert sha(ROOT/record['clean_path'])==record['clean_sha256']
    assert sha(ROOT/record['pack'])==record['pack_sha256']
    clean=image(ROOT/record['clean_path'])
    with np.load(ROOT/record['pack'],allow_pickle=False) as data:
        arrays=render_all(clean,data['line_alpha'],data['line_paint'],data['spot_alpha'],data['spot_paint'])
        x=arrays[record['condition']]
        assert digest(x)==record['input_pixel_sha256']
        if not with_labels:return x
        labels=data[record['label_key']].copy();assert digest(labels)==record['label_pixel_sha256']
    return x,clean,unpack(labels)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['freeze','build'])
    {'freeze':freeze,'build':build}[parser.parse_args().stage]()
