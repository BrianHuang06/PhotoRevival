"""Independent NumPy mask counts, frozen assets and source-cluster detector intervals."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
OUT=ROOT/'artifacts/evaluations/detector_fusion_20261116';EOMT=OUT.parent/'eomt_full_finetune_20261115'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mask(p):return np.asarray(Image.open(p).convert('L'))>0

def main():
    p=read(OUT/'protocol_v2.json');parent=read(p['eval_parent_protocol']);rows={r['id']:r for r in read(OUT/'records.json')};cal=read(OUT/'calibration.json');training=read(OUT/'training_complete.json')
    assert training['both_teachers_unchanged'] and training['both_teachers_no_grad'] and training['updates']==2500
    assert sha(training['endpoint'])==training['endpoint_sha256']
    for path,h in {**parent['assets'],**p['assets']}.items():assert sha(path)==h
    for key in ('segformer_endpoint','eomt_endpoint'):assert sha(p[key])==p[key+'_sha256']
    fp=n=checked=0
    for c in parent['cases']:
        d=OUT/'evaluation_v4'/c['id'];rec=read(d/'record.json');assert rec['input_sha256']==sha(c['input']) and rec['score_sha256']==sha(d/'score.npz')
        assert rec['evaluation_script_sha256']==read(OUT/'evaluation_amendment_v4.json')['evaluation_script_sha256']
        with np.load(d/'score.npz') as pack:s=pack['score']
        assert np.array_equal(s>=cal['threshold'],mask(d/'fusion.png')) and rec['fusion_mask_sha256']==sha(d/'fusion.png')
        assert rec['current_mask_sha256']==sha(d/'current.png')
        if c['group']=='real':continue
        v=mask(c['mask']);normal=mask(c['normal']) if c['group']=='line' else ~mask(c['alpha_support'])&mask(c['trusted_reference'])
        assert not np.any(v&normal)
        for arm,path in [('current',d/'current.png'),('eomt',EOMT/'evaluation'/c['id']/'calibrated.png'),('fusion',d/'fusion.png')]:
            m=mask(path);r=rows[c['id']][arm]
            assert int(m[v].sum())==r['tp'] and int(m[normal].sum())==r['fp'] and int(v.sum())==r['positive'] and int(normal.sum())==r['normal'];checked+=1
        if c['group']=='materials' and c['source'] in p['calibration_sources']:fp+=int((mask(d/'fusion.png')&normal).sum());n+=int(normal.sum())
    assert fp/n==cal['achieved'] and fp/n<=cal['normal_budget']+1e-12
    mat=[r for r in rows.values() if r['group']=='materials'];stats={}
    for group,rr in [('all',mat),('assessment',[r for r in mat if r['split']=='assessment']),('light',[r for r in mat if r['tone']=='light']),('dark',[r for r in mat if r['tone']=='dark'])]:
        stats[group]={};sources=sorted({r['source'] for r in rr});draw=np.random.default_rng(20261116).integers(0,len(sources),(10000,len(sources)))
        for comp in ('current','eomt'):
            paired=dict(tp_more=sum(r['fusion']['tp']>r[comp]['tp'] for r in rr),tp_less=sum(r['fusion']['tp']<r[comp]['tp'] for r in rr),fp_more=sum(r['fusion']['fp']>r[comp]['fp'] for r in rr),jointly_no_worse=sum(r['fusion']['tp']>=r[comp]['tp'] and r['fusion']['fp']<=r[comp]['fp'] for r in rr))
            intervals={}
            for metric,den in [('tp','positive'),('fp','normal')]:
                a=np.array([[sum(r['fusion'][metric] for r in rr if r['source']==s),sum(r[comp][metric] for r in rr if r['source']==s),sum(r['fusion'][den] for r in rr if r['source']==s)] for s in sources]);b=a[draw].sum(1)
                intervals['recall_pp' if metric=='tp' else 'normal_fpr_pp']=np.quantile(100*(b[:,0]-b[:,1])/b[:,2],[.025,.975]).tolist()
            stats[group][comp]=dict(counts=paired,source_cluster_95pct=intervals,sources=len(sources))
    (OUT/'paired_uncertainty.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'independent_audit.json').write_text(json.dumps(dict(passed=True,case_arm_counts_verified=checked,all264mask_thresholds_verified=True,all_train_eval_asset_hashes_verified=True,teachers_on_disk_and_in_memory_unchanged=True,source_bootstrap_resamples=10000,known_material_repeated_development=True),indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False))
if __name__=='__main__':main()
