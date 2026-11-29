"""Review predeclared original-cohort worst changes before expanded batch ends."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import preview_context_fusion_20261116 as v
p=v.p;OUT=v.OUT
def main():
    data=p.read(OUT/'original_cohort_snapshot.json');pr=p.read(OUT/'repair_protocol.json');byid={c['id']:c for c in pr['cases']}
    def dm(r):z=r['regions']['visible'];return (z['candidate']['sse']-z['fusion']['sse'])/(3*z['pixels'])
    def nm(r):return (r['normal']['candidate']['absolute_error_sum']-r['normal']['fusion']['absolute_error_sum'])/(3*r['normal_pixels'])
    damage=[r['id'] for r in sorted(data['cases'],key=dm,reverse=True)[:3]];normal=[r['id'] for r in sorted(data['cases'],key=nm,reverse=True)[:3]]
    records=[v.board(byid[cid],pr) for cid in dict.fromkeys(damage+normal)]+[v.board(byid[cid],pr,normal=True) for cid in normal]
    notes=p.read(OUT/'visual_notes_in_progress.json')['notes'];pending=[r for r in records if r['id'] not in notes]
    for start in range(0,len(pending),3):
        rr=pending[start:start+3];can=p.Image.new('RGB',(1536,len(rr)*305),'white');draw=p.ImageDraw.Draw(can)
        for j,r in enumerate(rr):draw.text((3,j*305+3),r['id'],fill='black');can.paste(p.Image.open(r['path']),(0,j*305+25))
        can.save(OUT/f'original_regression_review_{start//3:02}.jpg',quality=97)
    p.write(OUT/'original_regression_selection.json',dict(damage=damage,normal=normal,records=records))
    print('PENDING',len(pending),[r['id'] for r in pending],flush=True)
if __name__=='__main__':main()
