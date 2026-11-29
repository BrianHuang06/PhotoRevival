"""Identical frozen EoMT evaluation core, add partial/full paired comparison."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import finetune_eomt_full_20261115 as training
from scripts.evaluation import evaluate_eomt_finetune_20261115 as core
OUT=training.OUT;PARTIAL=training.base.OUT
original_finish=core.finish
def finish(p,parent):
    original_finish(p,parent)
    read,write,sha=core.read,core.write,core.sha
    assert sha(PARTIAL/'records.json')==p['partial_records_sha256'] and sha(PARTIAL/'completion.json')==p['partial_completion_sha256']
    partial={r['id']:r for r in read(PARTIAL/'records.json')};rows=read(OUT/'records.json')
    for row in rows:
        old=partial[row['id']]
        assert row['source']==old['source'] and row['group']==old['group']
        if row['group']!='real':
            for arm in ('argmax','fixed05','calibrated'):row['partial_'+arm]=old[arm]
        else:row['partial_selected_fractions']=old['selected_fractions']
    write(OUT/'records.json',rows);groups=read(OUT/'summary.json');oldsummary=read(PARTIAL/'summary.json')
    for group,value in groups.items():
        for arm in ('argmax','fixed05','calibrated'):value['partial_'+arm]=oldsummary[group][arm]
    write(OUT/'summary.json',groups)
    selected=[c['id'] for c in parent['cases'] if c['group'] in ('real','line')]+core.IDS
    for tone in ('light','dark'):
        rr=[r for r in rows if r.get('tone')==tone]
        for comparator in ('current','partial_calibrated'):
            for metric in ('tp','fp'):selected.append(max(rr,key=lambda r:r['calibrated'][metric]-r[comparator][metric])['id'])
    write(OUT/'visual_selection.json',list(dict.fromkeys(selected)))
    cards=[];lineage={}
    for c in parent['cases']:
        d=OUT/'evaluation'/c['id'];a=core.arr(c['input'])
        current=core.CURRENT/c['id']/'new_mask.png' if c['group']=='materials' else core.PRIOR/c['id']/'new_calibrated.png' if c['group']=='real' else None
        paths=[('Current SegFormer',current),('Partial argmax',PARTIAL/'evaluation'/c['id']/'argmax.png'),('Full argmax',d/'argmax.png'),('Partial calibrated',PARTIAL/'evaluation'/c['id']/'calibrated.png'),('Full calibrated',d/'calibrated.png')]
        panels=[('Input',a)];lineage[c['id']]={}
        for label,path in paths:
            if path is None:continue
            m=core.mask(path);assert m.shape==a.shape[:2]
            lineage[c['id']][label]=dict(path=str(path),sha256=sha(path))
            ov=a.copy();ov[m]=core.np.rint(a[m]*.4+core.np.array([255,35,35])*.6).astype('uint8');panels.append((label,ov))
        board=core.Image.new('RGB',(320*len(panels),365),'white');draw=core.ImageDraw.Draw(board)
        for j,(label,b) in enumerate(panels):
            im=core.ImageOps.contain(core.Image.fromarray(b),(320,320));board.paste(im,(320*j+(320-im.width)//2,35));draw.text((320*j+3,8),label,fill='black')
        board.save(d/'comparison.jpg',quality=95)
        cards.append(f'<h2>{c["id"]}</h2><img loading="lazy" style="max-width:100%" src="evaluation/{c["id"]}/comparison.jpg">')
    write(OUT/'comparison_lineage.json',lineage)
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>EoMT全量/最后4层/当前检测器对照</h1><p>各2500步。红色为检测选区，未运行修复。两版校准各自仅用同10来源和相同正常误选预算。细线当前检测器见报告数值，未缓存对应掩膜，不展示其覆盖。</p>'+''.join(cards),encoding='utf-8')
    write(OUT/'evaluation_progress.json',dict(completed=264,total=264,status='completed'))
    print('COMPARISON_COMPLETE',flush=True)
def main():
    p=core.read(OUT/'protocol.json');assert core.sha(__file__)==p['evaluation_entry_sha256']
    core.OUT=OUT;core.trainable=training.trainable;core.finish=finish
    core.main()
if __name__=='__main__':main()
