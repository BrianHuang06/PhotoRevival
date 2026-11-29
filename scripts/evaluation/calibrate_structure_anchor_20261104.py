"""Post-hoc threshold diagnostic; compare identical recall targets fairly.

The threshold grid is declared before running. This does not overwrite the
pre-registered fixed-threshold results or qualify as a fresh confirmation test.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np, torch, cv2
from PIL import Image
from scripts.evaluation import evaluate_structure_preserve_20261104 as e
from scripts.training.train_structure_anchor_20261104 import OUT
from photo_revival.current_restoration import CONFIG
from photo_revival.native_zoo_detection import NativeZooScratchDetector

GRID=[.01,.02,.03,.04,.05,.06,.075,.1,.125,.15,.2,.3,.4]
DEST=OUT/'calibration'

def counts(score,labels,classes):
    result={}
    for k in classes:
        values=score[labels==k]
        h=np.histogram(values,bins=np.array([-np.inf]+GRID+[np.inf]))[0]
        result[str(k)]=dict(total=int(len(values)),selected=np.cumsum(h[::-1])[::-1][1:].tolist())
    return result

def main():
    DEST.mkdir(exist_ok=True)
    p=e.read(OUT/'protocol.json')
    e.write(DEST/'protocol.json',dict(grid=GRID,checkpoint='step0400',
        reason='Fixed-threshold training reduced real recall. Check whether it is merely a score shift.',
        rule='Same previous gates; choose lowest normal false-positive rate among eligible thresholds; compare baseline threshold frontier too.',
        limitations='Adaptive development diagnostic, not a new independent test.',runner_sha256=e.sha(__file__)))
    results={}
    for name,config in [('baseline',CONFIG),('step0400',OUT/'step0400/detector.json')]:
        det=NativeZooScratchDetector(config,'cuda'); real=[];patch=[]
        for row in p['selection_photos']:
            path=DEST/name/(row['review_id']+'.json');path.parent.mkdir(exist_ok=True)
            if path.exists():d=e.read(path)
            else:
                score=det.detect_with_details(e.rgb(ROOT/row['image'])).score
                labels=np.array(Image.open(ROOT/row['annotation']))
                d=counts(score,labels,[0,8,11]+e.TARGET);e.write(path,d)
            real.append(d);print('CALIBRATE',name,row['review_id'],flush=True)
        for row in e.read(OUT/'data_manifest.json')['samples']:
            if row['split']!='selection':continue
            path=DEST/name/(row['id']+'.json')
            if path.exists():d=e.read(path)
            else:
                with np.load(row['path']) as z:a=z['image'];labels=z['label']
                score=det.detect_with_details(a).score
                d=dict(counts=counts(score,labels,[0,1]),polarity=row.get('polarity'));e.write(path,d)
            patch.append(d)
        rows=[]
        for i,t in enumerate(GRID):
            def sums(records,ks):
                return sum(r[str(k)]['selected'][i] for r in records for k in ks),sum(r[str(k)]['total'] for r in records for k in ks)
            def ratio(records,ks):return e.rate(*sums(records,ks))
            rows.append(dict(threshold=t,real=dict(linear_recall=ratio(real,[4,5,7,9]),recall=ratio(real,e.TARGET),fpr=ratio(real,[0]),text_fpr=ratio(real,[8,11]),classes={str(k):dict(tp=sums(real,[k])[0],positive=sums(real,[k])[1]) for k in e.TARGET}),
                patch=dict(normal_fpr=ratio([r['counts'] for r in patch],[0]),bright_recall=ratio([r['counts'] for r in patch if r['polarity']=='bright'],[1]),dark_recall=ratio([r['counts'] for r in patch if r['polarity']=='dark'],[1]))))
        results[name]=rows
    b=next(r for r in results['baseline'] if r['threshold']==.1)
    for name,rows in results.items():
        for r in rows:
            r['gates']=dict(real_linear_recall=r['real']['linear_recall']>=.95*b['real']['linear_recall'],
                each_linear_class=all(r['real']['classes'][str(k)]['tp']>=.9*b['real']['classes'][str(k)]['tp'] for k in [4,5,7,9]),
                all_recall=r['real']['recall']>=.95*b['real']['recall'],
                bright_recall=r['patch']['bright_recall']>=.95*b['patch']['bright_recall'],dark_recall=r['patch']['dark_recall']>=.95*b['patch']['dark_recall'],
                real_fpr=r['real']['fpr']<=b['real']['fpr'],normal_fpr=r['patch']['normal_fpr']<=.8*b['patch']['normal_fpr'])
    eligible=[r for r in results['step0400'] if all(r['gates'].values())]
    e.write(DEST/'results.json',dict(results=results,eligible_thresholds=[r['threshold'] for r in eligible],default_changed=False))
    print('CALIBRATION_DONE',[(r['threshold'],r['real']['linear_recall'],r['real']['fpr'],r['patch']['normal_fpr']) for r in results['step0400']],flush=True)

if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    main()
