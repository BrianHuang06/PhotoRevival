"""Replay only accepted native-profile ribbons on previous frozen estimators."""
from contour_pair_trial_20261118 import OUT, cases, im, read, u8, write
from observation_trial_20261118 import OUT as PRIOR
import numpy as np


def render(image, mask, pairs, outputs):
    occupied = np.zeros(mask.shape, bool)
    weight = (.65 * np.exp(-.5 * (np.arange(-3, 4) / 1.8)**2))[None, :, None]
    for x, y, xx, yy in pairs:
        p = np.array([x, y])
        q = np.array([xx, yy])
        distance = np.linalg.norm(q-p)
        direction = (q-p)/distance
        offsets = np.arange(-3, 4)[:, None]*np.array([-direction[1], direction[0]])
        t = np.linspace(0, 1, int(np.ceil(distance))+1)[:, None, None]
        left, right = np.rint(p+offsets).astype(int), np.rint(q+offsets).astype(int)
        profile = (1-t)*image[left[:,1],left[:,0]] + t*image[right[:,1],right[:,0]]
        ribbon = np.rint(p+t*(q-p)+offsets).astype(int)
        cx, cy = ribbon[:,:,0], ribbon[:,:,1]
        valid = mask[cy,cx] & ~occupied[cy,cx]
        for base, result in outputs:
            result[cy[valid],cx[valid]] = u8((base[cy,cx]*(1-weight)+profile*weight)[valid])
        occupied[cy[valid],cx[valid]] = True


def run():
    for group in ('original','expanded','stress','real'):
        rows = read(OUT/(group+'.json'))
        checked = []
        for row, c in zip(rows,cases(group),strict=True):
            assert row['id']==c['id']
            base = im(c['base'])
            mask = im(c['mask'],'L')>0
            with np.load(OUT/group/(c['id']+'.npz')) as patch:
                idx, rgb = patch['idx'], patch['rgb']
            saved = base.copy()
            saved.reshape(-1,3)[idx] = rgb
            assert mask.ravel()[idx].all() and len(idx)==row['changed']
            if group=='real':
                assert np.array_equal(saved,im(OUT/group/(c['id']+'.png')))
                continue
            image = im(c['input'])
            target = im(c['target'])
            visible = im(c['visible'],'L')>0
            with np.load(PRIOR/group/(c['id']+'.npz')) as prior:
                assert np.array_equal(prior['index'],np.flatnonzero(mask))
                variants = {'base':base}
                for key in ('inverse','corrected'):
                    before = base.copy()
                    before[mask] = prior[key]
                    variants[key] = before
            rendered = {key:before.copy() for key,before in variants.items()}
            render(image,mask,row['pairs'],[(before,rendered[key]) for key,before in variants.items()])
            assert np.array_equal(saved,rendered['base'])
            if not visible.any():
                continue
            def error(a):
                return float(np.mean((a[visible].astype(float)-target[visible])**2))
            res = {key:[error(before),error(rendered[key])] for key,before in variants.items()}
            assert abs(res['base'][1]-row['metrics']['guided']['visible'])<1e-8
            checked.append(dict(id=c['id'],source=c['source'],tone=c['tone'],metrics=res))
        write(OUT/(group+'_replay.json'),checked)
        print(group,len(rows),flush=True)


if __name__=='__main__':
    run()
