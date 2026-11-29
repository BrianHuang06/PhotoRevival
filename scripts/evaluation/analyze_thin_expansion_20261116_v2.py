"""Separate >6px estimates caused by very short threshold-fragmented visible blobs."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import analyze_thin_expansion_20261116 as a
original=a.compute
def compute(c,outputs,masks,thin,normal,visible,support):
    row=original(c,outputs,masks,thin,normal,visible,support);width=a.width_map(thin);inp=a.p.arr(c['input']);target=a.p.arr(c['target']);signed=(inp.astype('float64')-target)@a.np.array([.2126,.7152,.0722])
    regs=dict(thin_width_3to6=thin&(width>3)&(width<=6),thin_width_gt6_fragment=thin&(width>6))
    for tone in ('light','dark'):regs['thin_'+tone+'_width_3to6']=regs['thin_width_3to6']&(signed>0 if tone=='light' else signed<0)
    for key,region in regs.items():
        value=a.region_counts(region,inp,target,outputs,masks)
        if value is None:row['regions'].pop(key,None)
        else:row['regions'][key]=value
    return row
a.compute=compute
if __name__=='__main__':
    amendment=a.p.read(a.OUT/'analysis_amendment_v2.json');assert a.p.sha(__file__)==amendment['script_sha256'];assert a.p.sha(Path(a.__file__))==amendment['parent_script_sha256'];a.new()
    path=a.OUT/'independent_verification.json';v=a.p.read(path);v['empty_mask_passthroughs']=v.pop('identity_passthroughs');v['passthrough_definition']='Empty automatic masks in either damaged or identity inputs, not all identity cases.';a.p.write(path,v)
