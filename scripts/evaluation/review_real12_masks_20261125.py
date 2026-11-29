"""Generate aligned original/write-back comparisons and a reference-free local contrast check."""
import json
from audit_real12_masks_20261125 import OUT, OLD, BLIND, TRACES, inventory, raster, im, read, write, sha, np, Image, ImageDraw


def check(rows):
    metrics={};tiles=[]
    for r,c in inventory():
        i=r['i'];o=OUT/str(i)
        if not (o/'execution.json').exists():continue
        info=read(o/'execution.json')
        assert info['mask']==sha(o/'test_mask.png')==rows[i]['test_mask_sha256']
        x,y,w,h=r['box'];s=np.s_[y:y+h,x:x+w]
        orig=im(c['input'])[s];old=im(OLD/'outputs'/r['id']/'red_only_mask.png','L')[s]>0
        mask=im(o/'test_mask.png','L')[s]>0
        images={k:im(o/(k+'.png')) for k in ('old_inverse','old_sdxl','new_inverse','new_sdxl')}
        for k,a in images.items():
            used=old if k.startswith('old') else mask
            assert np.array_equal(orig[~used],a[~used])
        ref=read(BLIND/'key.json')[str(i)]
        j=list(TRACES).index(i)
        oldsheet=im(BLIND/f'blind_{1+j//5}.png')
        for k,arm in [('inverse','old_inverse'),('sdxl','old_sdxl')]:
            xx=144*(1+ref.index(k));yy=(j%5)*162+18
            assert np.array_equal(oldsheet[yy:yy+144,xx:xx+144],images[arm])
        tight=OUT/'tight'/str(i)
        if (tight/'execution.json').exists():
            tm=im(tight/'test_mask.png','L')[s]>0
            for arm in ['inverse','sdxl']:
                arr=im(tight/('new_'+arm+'.png'))
                assert np.array_equal(arr[~tm],orig[~tm])
                images['tight_'+arm]=arr
        probes={}
        for path in TRACES[i]:
            center,_=raster(orig,[path]);points=np.argwhere(center)[:,::-1]
            for p in points:
                # Local tangent from neighboring traced pixels.
                neighborhood=points[np.linalg.norm(points-p,axis=1)<=5]
                if len(neighborhood)<4:continue
                _,vec=np.linalg.eigh(np.cov(neighborhood.T));normal=vec[:,0]
                for offset in (8,10,12):
                    q,t=np.rint([p+normal*offset,p-normal*offset]).astype(int)
                    if np.any(np.r_[q,t]<0) or np.any(np.r_[q,t]>=144):continue
                    q=tuple(q[::-1]);t=tuple(t[::-1]);pt=tuple(p[::-1])
                    if mask[q] or mask[t]:continue
                    u,v=orig[q].astype(float),orig[t].astype(float)
                    if np.max(np.abs(u-v))>24:continue
                    background=(u+v)/2
                    if np.max(np.abs(orig[pt]-background))<12:continue
                    probes[pt]=[float(np.max(np.abs(img[pt]-background))) for img in [orig,*images.values()]]
                    break
        metrics[i]={}
        for part,vals in [('all',list(probes.values())),('old_inside',[v for p,v in probes.items() if old[p]]),
                          ('old_outside',[v for p,v in probes.items() if not old[p]])]:
            metrics[i][part]=dict(n=len(vals),median=dict(zip(['input',*images],np.median(vals,axis=0))) if vals else {})
        comp=im(o/'comparison.png');panels=[comp[:,144*k:144*(k+1)] for k in [0,2,3,4,5,6]]
        tiles.append((i,np.hstack(panels)))
    for start in range(0,len(tiles),4):
        board=Image.new('RGB',(864,162*len(tiles[start:start+4])),'white');pen=ImageDraw.Draw(board)
        for j,(i,panel) in enumerate(tiles[start:start+4]):
            for k,name in enumerate(['Original','Red old / Cyan added','Old inverse','Old SDXL','Test inverse','Test SDXL']):
                pen.text((k*144+1,j*162),f'{i} {name}',fill='black')
            board.paste(Image.fromarray(panel),(0,j*162+18))
        board.save(OUT/f'review_{start//4+1}.png')
    write(OUT/'contrast.json',metrics)


if __name__=='__main__':
    check({r['i']:r for r in read(OUT/'audit.json')})
