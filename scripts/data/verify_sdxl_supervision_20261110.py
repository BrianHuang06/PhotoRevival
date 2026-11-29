"""Independently verify delivered role masks, source isolation and immutable inputs."""
import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scripts.data.prepare_sdxl_supervision_20261110 import ROOT,OUT,read,write,sha,image,binary,csvwrite
from scripts.data.finalize_sdxl_supervision_20261110 import DEST


def main():
    rows=read(DEST/'manifest.json'); seen={}; groups={}; pixels={}; verified={};checks=0
    for row in rows:
        for field,expected in row['hashes'].items():
            path=row[field]
            if path not in verified:verified[path]=sha(path)
            assert verified[path]==expected,(row['id'],field)
        for registry,key in ((seen,row['source']),(groups,row['content_group'])):
            assert registry.setdefault(key,row['split'])==row['split']
        a,d,t,r,p,e=[binary(row[k]) for k in ('automatic','alpha_support','trusted_reference','repair','protect','effective_damage')]
        u=binary(row['uncertain']);full=binary(row['full_coverage_condition'])
        clean,inp=image(row['target']),image(row['input'])
        delta=np.max(np.abs(clean.astype(np.int16)-inp.astype(np.int16)),axis=2)
        assert np.array_equal(u,~t)
        assert np.array_equal(e,(delta>2)&d&t)
        assert np.array_equal(r,a&e)
        assert np.array_equal(p,a&~d&t)
        assert not np.any(r&p) and not np.any((r|p)&u)
        assert not np.any((delta>0)&~d)
        assert not np.any(full&~t)
        assert not np.any((d&t)&~full)
        assert row['repair_pixels']==int(r.sum()) and row['protect_pixels']==int(p.sum())
        pixelsha=hashlib.sha256(clean.tobytes()).hexdigest()
        assert pixels.setdefault(pixelsha,row['split'])==row['split'],'decoded target overlap'
        if row['split']=='validation' and row['kind']!='identity':assert e.any()
        if row['kind']=='identity': assert not d.any() and np.array_equal(inp,clean)
        checks+=1
    sources=read(DEST/'sources.json'); rejected={s['id'] for s in sources if s['status']=='quarantine'}
    assert not any(any(r['id'].startswith(id_+'_') for id_ in rejected) for r in rows)
    # Reconcile every historical row with the new confidence tier, not just the accepted subset.
    historical=read(OUT/'supervision_inventory.json');source_status={s['id']:s for s in sources if s['split']=='train'}
    lookup={r['id']:r for r in rows if r['split']=='train'}
    organized=[]
    for row in historical:
        s=source_status.get(row['dataset_id']);accepted=lookup.get(row['id'])
        tier='reviewed_regions' if accepted else ('quarantined_after_visual_review' if s else 'weak_reference_unreviewed')
        organized.append(dict(id=row['id'],source=row['source'],kind=row['kind'],tier=tier,
            effective_repair_candidate_pixels=row['selected_effective_pixels'],
            trusted_repair_pixels=accepted['repair_pixels'] if accepted else 0,
            trusted_normal_pixels=accepted['protect_pixels'] if accepted else 0,
            role=accepted['automatic_role'] if accepted else row['role'],
            strict_manifest_entry=accepted['id'] if accepted else '',
            uncertainty_policy='use explicit trusted mask' if accepted else 'not admitted to strict supervision; reference-delta labels remain weak research data'))
    write(OUT/'organized_training_inventory.json',organized);csvwrite(OUT/'organized_training_inventory.csv',organized)
    # Full-size previews of the actual generated validation cases.
    sample_ids=['clean_near_000091_bright_thin','clean_near_000564_dark_thin','clean_near_000185_white_loss','clean_near_000022_identity']
    canvas=Image.new('RGB',(2048,4*548),'white');draw=ImageDraw.Draw(canvas)
    for y,id_ in enumerate(sample_ids):
        row=next(r for r in rows if r['id']==id_)
        for x,k in enumerate(('target','input','automatic','trusted_reference')):
            with Image.open(row[k]) as im:canvas.paste(im.convert('RGB'),(x*512,y*548))
            draw.text((x*512+5,y*548+515),id_+' '+k,fill='black')
    canvas.save(OUT/'delivery_contact_sheet.jpg',quality=95)
    report=dict(status='passed',rows_verified=checks,unique_files_verified=len(verified),
        training_tiers=dict(Counter(r['tier'] for r in organized)),source_split_conflicts=0,content_group_split_conflicts=0,
        decoded_target_split_conflicts=0,unknown_pixels_used_as_strict_supervision=0,
        source_review_quarantine_excluded=True,manifest_sha256=sha(DEST/'manifest.json'),
        frozen_source_rows_unchanged=sha(ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110/train_rows.json')==read(OUT/'audit.json')['historical_rows_sha256'],
        implementation_sha256=sha(Path(__file__)),training_started=False)
    assert report['frozen_source_rows_unchanged']
    write(OUT/'verification.json',report);write(DEST/'verification.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
