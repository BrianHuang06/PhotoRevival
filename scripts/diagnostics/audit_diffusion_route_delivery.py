"""Independently finish the report audit without changing frozen inference code.

The frozen report checked its own output_audit.json link before creating it.
All generations and metrics had completed. This CPU-only repair audits existing
artifacts, writes the missing audit, then marks delivery ready. Never generates.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from datetime import datetime
from html.parser import HTMLParser
import importlib.util
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/evaluation'),str(ROOT/'src')]
import compare_diffusion_routes as experiment
OUT=experiment.OUT
read=experiment.read;write=experiment.write;sha=experiment.sha;old=experiment.old

def stamp():return datetime.now().astimezone().isoformat(timespec='seconds')

def main():
    p=experiment.verify(full=True)
    assert sha(OUT/'protocol.json')=='bf35f014545f0fec8829dd13a1dcc97a33ee2e60548143fb71b590dc675eedd2'
    records=read(OUT/'records.json');summary=read(OUT/'summary.json')
    rows={r['record_id']:r for r in p['validation']}
    assert len(records)==1782 and len(rows)==198
    expected={(rid,a,s) for rid in rows for a in experiment.LABELS for s in
        ((None,) if a in ('input','telea','telea_resize') else experiment.SEEDS)}
    keys=[(r['record_id'],r['arm'],r['seed']) for r in records]
    assert len(keys)==len(set(keys)) and set(keys)==expected
    cache={}
    for rid,row in rows.items():
        d,c,m=old.pair(row);box=row['crop_box']
        whole=np.zeros((512,512),bool);whole[box[1]:box[3],box[0]:box[2]]=np.asarray(m.crop(box))>0
        cache[rid]=(np.asarray(d),np.asarray(c.crop(box),dtype=np.int64),whole,np.asarray(m.crop(box))>0)
    generated=0;hashes=0;baseline_hashes=0;recomposed=0
    group=defaultdict(list);losses=[]
    for index,r in enumerate(records):
        rid=r['record_id'];row=rows[rid];d,gt,whole,support=cache[rid]
        final=old.image(ROOT/r['image_path']);values=np.asarray(final)
        assert np.array_equal(values[~whole],d[~whole]),keys[index]
        crop=np.asarray(final.crop(row['crop_box']),dtype=np.int64)
        mse=float(np.sum((crop[support]-gt[support])**2,dtype=np.int64)/(3*support.sum()))
        mae=float(np.mean(np.abs(crop[support]-gt[support])))
        assert math.isclose(mse,r['scores']['masked_mse'],abs_tol=1e-9)
        assert math.isclose(mae,r['scores']['masked_mae'],abs_tol=1e-9)
        if r['arm'] in experiment.ARMS:
            stored=read(OUT/'predictions'/r['arm']/rid/f'{r["seed"]}.json')
            assert stored==r and stored['protocol_sha256']==sha(OUT/'protocol.json')
            for path,digest in r['output_hashes'].items():assert sha(ROOT/path)==digest;hashes+=1
            raw=old.image(ROOT/r['outputs']['raw'])
            reconstructed=experiment.native_compose(row,raw) if r['arm']=='diffpir' else old.compose(row,raw)
            assert np.array_equal(np.asarray(reconstructed),values)
            assert np.array_equal(np.asarray(old.image(ROOT/r['outputs']['roi'])),crop.astype(np.uint8))
            recomposed+=1;generated+=1
        else:
            assert sha(ROOT/r['image_path'])==r['image_sha256'];baseline_hashes+=1
            if r['arm']=='telea_resize':
                assert np.array_equal(np.asarray(old.compose(row,experiment.telea_work(row))),values)
                recomposed+=1
        group[r['source_id'],r['arm']].append(r['scores'])
        if (index+1)%198==0:print(f'Independent pixel/hash audit: {index+1}/1782',flush=True)
    assert generated==792 and hashes==2376 and baseline_hashes==990 and recomposed==990
    for arm in experiment.LABELS:
        for metric in experiment.METRICS:
            mean=float(np.mean([np.mean([x[metric] for x in group[s,arm]]) for s in summary['sources']]))
            assert math.isclose(mean,summary['means'][arm][metric],abs_tol=1e-9)
    class Links(HTMLParser):
        def __init__(self,allow_self=False):super().__init__();self.images=0;self.links=0;self.allow_self=allow_self
        def handle_starttag(self,tag,attrs):
            self.images+=tag=='img'
            for key,value in attrs:
                if key in ('src','href') and not value.startswith('#'):
                    target=(OUT/value).resolve()
                    assert target.is_relative_to(ROOT/'artifacts/evaluations')
                    if not (self.allow_self and target==OUT/'output_audit.json'):assert target.is_file(),value
                    self.links+=1
    parser=Links(allow_self=True);parser.feed((OUT/'index.html').read_text(encoding='utf-8'))
    assert parser.images==2190 and parser.links==4384
    audit=dict(passed=True,at=stamp(),new_generations=generated,metric_records=len(records),
        new_raw_final_roi_hashes_checked=hashes,reference_and_cpu_hashes_checked=baseline_hashes,
        independent_integer_mse_and_mae_checks=1782,independent_source_aggregation_checks=True,
        original_report_all_metric_fields_recomputed_before_link_order_error=True,
        independently_recomposed_outputs=990,original_support_outside_pixels_unchanged=True,
        gallery_image_links=parser.images,gallery_links_checked=parser.links,
        experiment_bytes=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()),
        frozen_protocol_sha256=sha(OUT/'protocol.json'),summary_sha256=sha(OUT/'summary.json'),
        finalizer_sha256=sha(Path(__file__)),
        report_order_recovery='Frozen report linked output_audit before writing it. Independently audited here; frozen code, params and predictions unchanged; zero new inference.')
    write(OUT/'output_audit.json',audit)
    final=Links();final.feed((OUT/'index.html').read_text(encoding='utf-8'))
    assert final.images==2190 and final.links==4384
    write(OUT/'report_recovery.json',dict(resolved=True,at=stamp(),original_error=read(OUT/'error.json'),
        finalizer=experiment.relative(Path(__file__)),frozen_files_unchanged=True,inference_reruns=0))
    write(OUT/'status.json',dict(status='complete',at=stamp(),new_generations=792,metrics=1782,
        report_recovery='report_recovery.json',audit='output_audit.json'))
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
