"""Lock the benchmark, source roles and reference-only native review windows before scoring."""
from paired_lines_data import ROOT,OUT,DATA,sha,read,write,np,cv2,Image,ImageDraw
from pathlib import Path

BASE=OUT.parent
RED=BASE/'real_red_fusion_20261118'
INTEGRATED=BASE/'integrated_repair_20261118'
ARMS=('fusion','control','candidate')


def main():
    rows=[c for c in read(BASE/'hard22_fusion_20261119/cases.json') if c['group']!='artefact']
    fresh=read(OUT/'fresh_pool.json')
    assert len(fresh)==39 and len(rows)==414
    # Search five fixed, original-only positions and a narrow-ridge proposal within the photograph.
    for c in fresh:
        a=np.asarray(Image.open(c['input']).convert('L'))
        h,w=a.shape;k=160
        edge=cv2.morphologyEx(a,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
        field=cv2.boxFilter(np.minimum(edge,36).astype('float32'),-1,(k,k))
        field[:int(h*.2)]=0;field[int(h*.80):]=0
        field[:,:int(w*.22)]=0;field[:,int(w*.78):]=0
        y,x=np.unravel_index(field.argmax(),a.shape)
        centers=[(.32,.34),(.68,.34),(.32,.66),(.68,.66),(x/w,y/h)]
        c['windows']=[[int(np.clip(round(u*w)-k//2,0,w-k)),int(np.clip(round(v*h)-k//2,0,h-k)),k] for u,v in centers]
    rows+=fresh
    prior=read(BASE/'artefact_real_training_20261103/protocol.json')
    used={c['source_id'] for c in read(BASE/'hard22_fusion_20261119/heldout_review/validation.json')}
    eligible=[r for r in prior['validation'] if r['id'] not in used and min(r['width'],r['height'])>=1024 and r['counts'].get('4',0)>=200]
    for r in sorted(eligible,key=lambda r:r['image_sha256'])[:10]:
        # Supplemental native windows using the historical class-4 reference, never a detector score.
        d=OUT/'artefact_inputs'/r['review_id'];d.mkdir(parents=True,exist_ok=True)
        assert sha(ROOT/r['image'])==r['image_sha256'] and sha(ROOT/r['annotation'])==r['annotation_sha256']
        lab=np.asarray(Image.open(ROOT/r['annotation']))
        best=(-1,0,0)
        for y in range(0,r['height']-1023,256):
            for x in range(0,r['width']-1023,256):
                q=lab[y:y+1024,x:x+1024]
                if (q==0).mean()>.6:best=max(best,((q==4).sum(),x,y))
        n,x,y=best
        if n<50:continue
        Image.open(ROOT/r['image']).convert('RGB').crop((x,y,x+1024,y+1024)).save(d/'input.png')
        Image.fromarray(lab[y:y+1024,x:x+1024].astype('uint8')).save(d/'labels.png')
        rows.append(dict(id=r['review_id'],source=r['id'],group='artefact_scratch',input=str(d/'input.png'),label=str(d/'labels.png'),origin=[x,y],sha256=sha(d/'input.png'),label_sha256=sha(d/'labels.png')))
    for c in rows:
        h=sha(c['input'])
        assert 'sha256' not in c or h==c['sha256']
        c['sha256']=h
    assert len({c['id'] for c in rows})==len(rows)
    pp=read(RED/'protocol_v2.json');training={r['source'] for r in read(DATA/'annotations.json')}
    assert not training & {r['source'] for r in rows if r['group']!='real'}
    protocol=dict(cases=rows,arms=list(ARMS),training=sha(OUT/'training_protocol.json'),fresh_pool=sha(OUT/'fresh_pool.json'),calibration=pp['calibration_sources'],assessment=pp['assessment_sources'],repair='Frozen original native512 detection, ten-source matched FPR; same smooth selector + frozen SDXL LoRA CFG1/1024/0.95/28steps/seed42. Masks auto-only, write back exclusively within mask.',endpoints='original fusion, matched continuation without partial labels, continuation with same-window positive and normal labels',metrics='Paired visible MSE, missed visible, selected residual maxRGB>=24, trusted normal MAE/harm>=24, thin recall/MSE, source-paired intervals, per-photo joint movement. Fresh: original-first locked crops, anonymized adjudication of damage reduction and new changes to normal content.')
    write(OUT/'eval_protocol.json',protocol)
    (OUT/'eval_protocol.sha256').write_text(sha(OUT/'eval_protocol.json'))
    for k in range(0,len(fresh),6):
        b=Image.new('RGB',(800,180*min(6,len(fresh)-k)),'white');pen=ImageDraw.Draw(b)
        for j,c in enumerate(fresh[k:k+6]):
            src=Image.open(c['input']).convert('RGB')
            for ix,(x,y,s) in enumerate(c['windows']):
                b.paste(src.crop((x,y,x+s,y+s)),(ix*160,j*180+20))
                pen.text((ix*160,j*180+1),f"{k+j+1} {c['source']} / {ix+1}",fill='black')
        b.save(OUT/f'fresh_windows_{k}.jpg',quality=94)


if __name__=='__main__':main()
