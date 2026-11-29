"""Trace every new fine-mark alpha back to original user texture pixels."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p,thin_regions
from scripts.data.prepare_all_textures_20261112_v2 import normalized_donor,view_alpha
def main():
    originals={r['id']:r for r in p.read(p.REP/'protocol.json')['cases']};plans={r['texture']:r for r in p.read(ROOT/'artifacts/data/texture_learning_20261112/coverage_plan.json')['materials']}
    selected=sorted({c['donor'] for c in p.read(p.OUT/'cases.json')});inventory={r['id']:r for r in p.read(p.OUT/'morphology_inventory.json')};records=[]
    for cid in selected:
        c=originals[cid];d=plans[c['texture']];assert p.sha(c['alpha'])==c['hashes']['alpha'];assert p.sha(d['original_path'])==d['texture_sha256']
        image,meta=normalized_donor(d);a=view_alpha(image,d['views'][0],meta['original_size']);a[~p.mask(c['trusted_reference'])]=0
        assert p.np.array_equal(a,p.arr(c['alpha'],'L')),cid
        m,_=thin_regions(a>=32);expected=p.np.where(m,a,0).astype('uint8');assert p.np.array_equal(expected,p.arr(inventory[cid]['donor_alpha'],'L')),cid
        records.append(dict(id=cid,texture=d['original_path'],texture_sha256=d['texture_sha256'],original_alpha_sha256=p.sha(c['alpha']),extracted_alpha_sha256=p.sha(inventory[cid]['donor_alpha']),raw_texture_to_full_alpha_exact=True,full_alpha_to_selected_components_exact=True))
        print('Verified donor',len(records),'/24',cid,flush=True)
    p.write(p.OUT/'donor_lineage_audit.json',dict(passed=True,donors=len(records),drawn_lines=False,records=records,implementation_sha256=p.sha(__file__)))
if __name__=='__main__':main()
