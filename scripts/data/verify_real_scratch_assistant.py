"""Independent file/pixel/partition checks, not a claim of semantic human review."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"data/work/real_scratch_assistant_v1_20261022"
REPORT=ROOT/"artifacts/dataset_audits/real_scratch_assistant_v1_20261022"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def require(value,message):
    if not value:raise AssertionError(message)


def arr(path,mode=None):
    with Image.open(path) as im:
        if mode:im=im.convert(mode)
        return np.asarray(im).copy()


def write(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def verify(release=False):
    dataset=read(OUT/'dataset.json');annotations=read(OUT/'annotations.json')
    ann={a['sample_id']:a for a in annotations['items']}
    selection={r['sample_id']:r for r in read(OUT/'selection.json')['items']}
    review=read(OUT/'visual_review.json')
    rows=dataset['items'];ids={r['sample_id'] for r in rows}
    require(len(rows)==30 and len(ids)==30,'Expected 30 distinct sample IDs')
    require(ids==set(ann)==set(selection)==set(review['reviewed_sample_ids']),'Sample list mismatch')
    require(len({r['source_id'] for r in rows})==30,'Source duplicate')
    require(len({r['content_group'] for r in rows})==30,'Content group duplicate')
    require(len({r['export_sha256'] for r in rows})==30,'File duplicate')
    require(dataset['annotations_sha256']==sha(OUT/'annotations.json'),'Annotation hash drift')
    require(dataset['selection_sha256']==sha(OUT/'selection.json'),'Selection hash drift')
    require(dataset['builder_sha256']==sha(ROOT/'scripts/data/prepare_real_scratch_assistant.py'),'Builder hash drift')
    index_path=ROOT/'MarkedImages/indexes/dataset_index.csv'
    require(sha(index_path)==dataset['source_index_sha256'],'Catalog hash drift')
    with index_path.open(encoding='utf-8-sig',newline='') as stream:
        index={r['source_id']:r for r in csv.DictReader(stream)}
    expected_splits=read(OUT/'partitions.json')
    require({p:len(v) for p,v in expected_splits.items()}=={'train':18,'calibration':6,'heldout_current_round':6},'Partition count mismatch')
    require(len(set().union(*[set(v) for v in expected_splits.values()]))==30,'Missing partitions')
    require(sum(len(v) for v in expected_splits.values())==30,'Overlapping partitions')
    totals={'positive_pixels':0,'normal_pixels':0,'ignore_pixels':0,'total_crop_pixels':0}
    hash_checks=0;png_checks=0;source_checks=0;crop_checks=0;per_source=[]
    for r in rows:
        sid=r['sample_id'];src=index[r['source_id']]
        require(src['split']!='test' and r['split']!='test',f'{sid}: original test used')
        require(src['export_sha256']==r['export_sha256']==sha(ROOT/r['image_path']),f'{sid}: original source changed')
        source_checks+=1
        require(r['partition'] in expected_splits and sid in expected_splits[r['partition']],f'{sid}: partition mismatch')
        require(r['roi']==selection[sid]['roi'],f'{sid}: ROI mismatch')
        require(r['review_status']=='assistant_native_input_and_overlay_reviewed',f'{sid}: missing assistant overlay review')
        for key,digest in r['hashes'].items():
            require(sha(ROOT/r[key])==digest,f'{sid}: {key} hash mismatch');hash_checks+=1
        with Image.open(ROOT/r['image_path']) as im:
            source=np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
        x,y,w,h=r['roi']
        crop=arr(ROOT/r['crop_image_path'],'RGB')
        require(np.array_equal(source[y:y+h,x:x+w],crop),f'{sid}: crop rescaled or changed');crop_checks+=1
        require(source.shape[:2]==(r['native_height'],r['native_width']),f'{sid}: source shape')
        labels=arr(ROOT/r['labels_path'])
        require(labels.dtype==np.uint8 and labels.shape==(h,w),f'{sid}: invalid labels')
        require(set(np.unique(labels))<={0,1,255},f'{sid}: invalid class values')
        require(np.count_nonzero(labels!=255)>0,f'{sid}: no supervision')
        expected={'scratch':labels==1,'normal':labels==0,'valid':labels!=255,'ignore':labels==255}
        for name,mask in expected.items():
            binary=arr(ROOT/r[name+'_path'])
            require(binary.dtype==np.uint8 and np.array_equal(binary,mask.astype(np.uint8)*255),f'{sid}: {name} disagrees with labels');png_checks+=1
        require(not np.any(expected['scratch'] & expected['normal']),f'{sid}: conflicting labels')
        full=arr(ROOT/r['full_resolution_labels_path'])
        expected_full=np.full(source.shape[:2],255,np.uint8);expected_full[y:y+h,x:x+w]=labels
        require(np.array_equal(full,expected_full),f'{sid}: full mapping or ignored exterior wrong');png_checks+=1
        for name,mask in [('scratch',full==1),('normal',full==0),('valid',full!=255),('ignore',full==255)]:
            actual=arr(ROOT/r['full_'+name+'_path'])
            require(np.array_equal(actual,mask.astype(np.uint8)*255),f'{sid}: full {name} mismatch');png_checks+=1
        # Independently rasterize only the manual geometry, not the snapping algorithm.
        corridor=Image.new('L',(w,h),0);draw=ImageDraw.Draw(corridor)
        for stroke in ann[sid]['positive_strokes']:
            require(len(stroke['points'])>=2,f'{sid}: empty stroke')
            draw.line([tuple(p) for p in stroke['points']],fill=255,width=stroke['corridor_width'],joint='curve')
        require(not np.any((labels==1)&(np.asarray(corridor)==0)),f'{sid}: positive escaped manual corridor')
        normal=Image.new('L',(w,h),0);draw=ImageDraw.Draw(normal)
        for shape in ann[sid]['negative_regions']:
            points=[tuple(p) for p in shape['points']]
            if shape['type']=='rectangle':draw.rectangle((points[0],points[1]),fill=255)
            elif shape['type']=='polygon':draw.polygon(points,fill=255)
            else:raise ValueError(shape)
        require(not np.any((labels==0)&(np.asarray(normal)==0)),f'{sid}: normal escaped manual region')
        actual_counts={'positive_pixels':int((labels==1).sum()),'normal_pixels':int((labels==0).sum()),
                       'ignore_pixels':int((labels==255).sum()),'total_crop_pixels':int(labels.size)}
        for name,value in actual_counts.items():
            require(value==r[name],f'{sid}: {name} count mismatch');totals[name]+=value
        for image_name in ('all','scratch','classes','review'):
            path=REPORT/'overlays'/f'{sid}_{image_name}.png'
            require(path.is_file(),f'{sid}: missing overlay')
            with Image.open(path) as view:view.verify()
        require((REPORT/'inspection'/f'{sid}_context.jpg').is_file(),f'{sid}: missing context')
        per_source.append({'sample_id':sid,'passed':True,'source_sha256':r['export_sha256'],
                           'label_sha256':sha(ROOT/r['labels_path']),
                           'review_panel_sha256':sha(REPORT/'overlays'/f'{sid}_review.png'),**actual_counts})
    require(totals==dataset['counts'],'Dataset total mismatch')
    require(sum(r['positive_pixels']>0 for r in rows)==16,'Positive source count mismatch')
    require(sum('uncertain_damage_control' in r['tags'] for r in rows)==1,'Uncertain source count mismatch')
    audit=read(OUT/'source_audit.json')
    require(not audit['near_duplicate_flags'],'Near-duplicate flag unresolved')
    require(not any(s['paired_train_source_membership'] for s in audit['sources']),'Existing paired train overlap')
    source_audit={s['sample_id']:s for s in audit['sources']}
    require(not any(source_audit[r['sample_id']]['historical_document_mentions'] for r in rows if r['partition']=='heldout_current_round'),'Known historical mention in current heldout')
    page=(REPORT/'index.html').read_text(encoding='utf-8')
    scripts=re.findall(r'<script>(.*?)</script>',page,re.S)
    require(len(scripts)==1,'Unexpected script count')
    embedded=re.search(r'const DATA=(.*?);\nconst byId',scripts[0],re.S)
    require(embedded is not None,'No inline report data')
    shown=json.loads(embedded.group(1))
    require([r['sample_id'] for r in shown]==[r['sample_id'] for r in rows],'Report order mismatch')
    link_checks=0
    for r in shown:
        for url in [r['original'],r['context'],*r['views'].values(),*r['links'].values()]:
            require((REPORT/url).resolve().is_file(),f'Missing report asset {url}');link_checks+=1
    for url in re.findall(r'href="([^"]+)"',page):
        if not url.startswith(('http:','https:','#')):
            require((REPORT/url).resolve().is_file(),f'Missing HTML link {url}');link_checks+=1
    qa=REPORT/'qa';qa.mkdir(exist_ok=True)
    js=qa/'report_script.js';js.write_text(scripts[0],encoding='utf-8')
    proc=subprocess.run(['node','--check',str(js)],capture_output=True,text=True)
    require(proc.returncode==0,'Report JS parse error: '+proc.stderr)
    report={'passed':True,'source_images_hash_checked':source_checks,'native_crops_exact':crop_checks,
            'exported_file_hash_checks':hash_checks,'binary_mask_and_full_mapping_checks':png_checks,
            'source_count':30,'positive_sources':16,'counts':totals,'partition_counts':dataset['partition_counts'],
            'manual_geometry_containment_checked':True,'report_assets_and_links_checked':link_checks,
            'report_javascript_syntax':'passed','browser_rendering_and_interaction':'not tested; browser local-file access was previously blocked; no workaround used',
            'semantic_verification':'Assistant native-pixel and overlay inspection only; not independent human ground truth',
            'annotation_sha256':sha(OUT/'annotations.json'),'items':per_source}
    write(OUT/'verification.json',report)
    if release:
        require(not (OUT/'release.json').exists(),'Already released; do not silently replace')
        dataset['status']='complete_assistant_reviewed_integrity_verified'
        write(OUT/'dataset.json',dataset)
        tools=[ROOT/'scripts/data'/name for name in ('prepare_real_scratch_assistant.py','report_real_scratch_assistant.py','verify_real_scratch_assistant.py')]
        assets=[OUT/name for name in ('annotations.json','selection.json','dataset.json','partitions.json','source_audit.json','README.md','visual_review.json','verification.json')]
        assets += [REPORT/'index.html',REPORT/'overview.png',REPORT/'summary.json']
        snapshot={p.relative_to(ROOT).as_posix():sha(p) for p in assets+tools}
        write(OUT/'release.json',{'version':'real_scratch_assistant_v1_20261022','status':'complete','date':'2026-10-22',
             'annotation_origin':'assistant_visual_not_human_ground_truth','partial_core_supervision_only':True,
             'training_started':False,'source_images_unchanged':True,'file_hashes':snapshot})
    print(json.dumps({k:v for k,v in report.items() if k!='items'},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--release',action='store_true')
    verify(parser.parse_args().release)
