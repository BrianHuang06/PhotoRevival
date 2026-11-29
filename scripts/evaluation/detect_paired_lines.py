"""Three matched fusion endpoints. Only ten original calibration sources set the new cutoff."""
import sys
from paired_lines_protocol import ROOT,OUT,BASE,RED,ARMS,read,write,sha,np,Image
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import evaluate_real_red_fusion_20261118 as det
from scripts.evaluation.evaluate_hard22_detector import load_model


def main():
    p=read(RED/'protocol_v2.json');ep=read(OUT/'trained.json')
    protocol=read(OUT/'eval_protocol.json')
    assert sha(OUT/'eval_protocol.json')==(OUT/'eval_protocol.sha256').read_text()
    t=det.t;t.old.base.setup();seg,e=t.old.load_teachers(p)
    from transformers import AutoImageProcessor
    proc=AutoImageProcessor.from_pretrained(p['source']['path'],local_files_only=True)
    ctl=read(OUT/'training_protocol.json')['control']
    models=dict(fusion=load_model(p['initialization'],p['initialization_sha256']),control=load_model(ctl['path'],ctl['sha256']),candidate=load_model(ep['endpoint'],ep['sha256']))
    cal=read(RED/'calibration.json');thresholds=cal['thresholds']
    rows=protocol['cases']
    calibration=[r for r in rows if r['group']=='materials' and r['source'] in protocol['calibration']]
    def directory(c):
        d=OUT/'masks'/c['id'];d.mkdir(parents=True,exist_ok=True);return d
    def forward(c):
        assert sha(c['input'])==c['sha256']
        sc=det.scores(t.arr(c['input']),seg,e,models,proc)
        assert all(np.isfinite(sc[k]).all() for k in ARMS)
        d=directory(c)
        for arm in ('fusion','control'):
            m=sc[arm]>=thresholds[arm]
            old=RED/'detection'/c['id']
            if (old/'record.json').exists():
                rec=read(old/'record.json');mp=old/(arm+'_mask.png')
                assert rec['input_sha256']==c['sha256'] and rec[arm+'_mask_sha256']==sha(mp) and np.array_equal(m,det.mask(mp)),c['id']
            Image.fromarray(m.astype('uint8')*255).save(d/(arm+'.png'))
        return sc['candidate']
    normals=[]
    for c in calibration:
        s=forward(c);d=directory(c)
        np.save(d/'cal.npy',s)
        normals.append(s[(~det.mask(c['alpha_support']))&det.mask(c['trusted_reference'])])
    vals=np.concatenate(normals);budget=cal['normal_budget']
    cutoff=float(np.quantile(vals,1-budget,method='higher'))
    if (vals>=cutoff).mean()>budget:cutoff=float(np.nextafter(np.float32(cutoff),np.float32(np.inf)))
    assert (vals>=cutoff).mean()<=budget
    write(OUT/'cutoffs.json',dict(fusion=thresholds['fusion'],control=thresholds['control'],candidate=cutoff,budget=budget,achieved=float((vals>=cutoff).mean())))
    del normals,vals
    calids={c['id'] for c in calibration}
    for i,c in enumerate(rows,1):
        d=directory(c);s=np.load(d/'cal.npy') if c['id'] in calids else forward(c)
        for arm,v in [('candidate',cutoff),('candidate_fixed',thresholds['fusion'])]:
            Image.fromarray((s>=v).astype('uint8')*255).save(d/(arm+'.png'))
        write(d/'record.json',dict(input=c['sha256'],endpoint=ep['sha256'],hashes={k:sha(d/(k+'.png')) for k in (*ARMS,'candidate_fixed')}))
        if i%10==0:write(OUT/'detect_progress.json',dict(cases=i,total=len(rows)))
    write(OUT/'detection_done.json',dict(cases=len(rows),cutoffs=sha(OUT/'cutoffs.json'),protocol=sha(OUT/'eval_protocol.json')))


if __name__=='__main__':main()
