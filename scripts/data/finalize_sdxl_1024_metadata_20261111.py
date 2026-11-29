"""Reconcile regenerated metadata before freezing the1024 training protocol."""
from pathlib import Path
from photo_revival.training.supervision_lora_trainer import read,write,sha
DEST=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111')

def main():
    if (DEST/'metadata_amendment.json').exists():return
    assert read(DEST/'verification.json')['passed']
    changed=[];before={};after={}
    for split in ('train','validation'):
        path=DEST/(split+'.json');before[str(path)]=sha(path);rows=read(path)
        for r in rows:
            role='repair_and_protect' if r['repair_pixels'] else 'protect_only' if r['protect_pixels'] else 'no_supervision'
            style=r['degradation'].get('operation',{}).get('kind',r['damage_type'])
            delta={k:dict(old=r.get(k),new=v) for k,v in [('automatic_role',role),('damage_type',style)] if r.get(k)!=v}
            if delta:
                changed.append(dict(id=r['id'],changes=delta))
                r.update(automatic_role=role,damage_type=style)
                record=Path(r['input']).parent/'record.json';write(record,r)
        write(path,rows);after[str(path)]=sha(path)
    amendment=dict(reason='1024 regeneration can change detector roles and selected texture color; replace inherited512 descriptive labels with actual1024 metadata before training freeze',
        changes=changed,before=before,after=after,image_or_mask_pixels_changed=False,implementation_sha256=sha(__file__))
    write(DEST/'metadata_amendment.json',amendment)
    v=read(DEST/'verification.json')
    v['manifest_hashes'].update({split:sha(DEST/(split+'.json')) for split in ('train','validation')})
    v['metadata_amendment_sha256']=sha(DEST/'metadata_amendment.json');write(DEST/'verification.json',v)
    print('Reconciled descriptive metadata before freeze:',len(changed),'rows',flush=True)

if __name__=='__main__':main()
