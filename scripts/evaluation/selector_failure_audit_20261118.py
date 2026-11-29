"""Visible-pixel residual accounting for each expert, independently of learned decisions."""
from collections import Counter
import numpy as np
from observation_trial_20261118 import cases,im,read,write,BASE,OUT as OLD
from build_selector_pairs_20261118 import OUT


def main():
    results={}
    for group in ('original','expanded','stress'):
        acc=Counter()
        for c in cases(group):
            m=im(c['mask'],'L')>0
            visible=im(c['visible'],'L')>0
            hit=m&visible
            gt=im(c['target'])[hit].astype('int16')
            gen=im(c['base'])[hit]
            with np.load(OLD/group/(c['id']+'.npz')) as saved:
                assert np.array_equal(saved['index'],np.flatnonzero(m))
                inv=saved['inverse'][visible[m]]
            i=np.max(np.abs(inv-gt),axis=1)>=24
            s=np.max(np.abs(gen-gt),axis=1)>=24
            acc.update(dict(visible=int(visible.sum()),missed=int((visible&~m).sum()),both_residual=int((i&s).sum()),
                            inverse_only_residual=int((i&~s).sum()),sdxl_only_residual=int((s&~i).sum()),
                            both_below_threshold=int((~s&~i).sum())))
        assert acc['visible']==sum(v for k,v in acc.items() if k!='visible')
        results[group]=dict(acc)
    write(OUT/'expert_residuals.json',results)


if __name__=='__main__':
    main()
