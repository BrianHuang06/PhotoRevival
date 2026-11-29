"""Review preselected source representatives while the fixed batch continues."""
import sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.preview_thin_expansion_20261116 import p,OUT,board,sheets
def main():
    cases=p.read(OUT/'cases.json');known=p.read(OUT/'early_visual_notes.json') if (OUT/'early_visual_notes.json').exists() else dict(notes={},hashes={})
    selected=[]
    for s in sorted({c['source'] for c in cases}):
        selected.append(min([c for c in cases if c['source']==s and c['tone']!='identity'],key=lambda c:hashlib.sha256(c['id'].encode()).hexdigest()))
        selected.append(next(c for c in cases if c['source']==s and c['tone']=='identity'))
    rows=[]
    for c in selected:
        if c['id'] in known['notes']:continue
        d=OUT/'new'/c['id']
        if not all((d/(a+'.json')).exists() for a in p.ARMS):continue
        path=board(c,d,p.mask(c['visible']));same=[a for a in p.ARMS if p.np.array_equal(p.arr(d/(a+'.png')),p.arr(c['input']))]
        rows.append(dict(id=c['id'],path=path,sha256=p.sha(path),exact_identity_arms=same))
    sheets(rows,'ready_review');p.write(OUT/'ready_selection.json',rows);print(p.json.dumps(rows,ensure_ascii=False))
if __name__=='__main__':main()
