"""Verify complete delivery, then update research status without production changes."""
import sys,re,html
from pathlib import Path
from urllib.parse import urlsplit,unquote
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
OUT=ROOT/'artifacts/evaluations/context_fusion_20261116'
def main():
    comp=p.read(OUT/'completion.json');ver=p.read(OUT/'independent_verification.json');data=p.read(OUT/'repair_analysis.json');sel=p.read(OUT/'visual_selection.json');review=p.read(OUT/'visual_review.json');notes=p.read(OUT/'visual_notes_in_progress.json')
    assert comp['passed'] and ver['passed'] and comp['detections']==384 and comp['repairs']==378 and comp['baselines']==1134
    assert p.sha(comp['report'])==comp['report_sha256'] and p.sha(OUT/'comparison.html')==comp['gallery_sha256']
    for r in sel['records']:assert p.sha(r['path'])==r['sha256']==notes['hashes'][r['path']]
    assert set(review['notes'])=={r['id'] for r in sel['records']}
    page=(OUT/'comparison.html').read_text(encoding='utf-8');assert page.count('<section>')==378
    refs=set(html.unescape(x) for x in re.findall(r'(?:href|src)="([^"]+)"',page))
    for link in refs:
        path=Path(unquote(urlsplit(link).path).lstrip('/')) if link.startswith('file:') else OUT/unquote(link)
        assert path.is_file(),str(path)
    snapshot=p.read(OUT/'original_cohort_snapshot.json')['groups']
    for key,g in snapshot.items():
        assert data['groups'][key]['regions']['visible']==g['regions']['visible']
        assert data['groups'][key]['normal']==g['normal']
    assert p.read(OUT/'learned_context_verification.json')['passed'] and p.read(OUT/'frozen_inference_verification.json')['passed'] and p.read(OUT/'repair_reproduction.json')['exact']
    rec=p.read(OUT/'repair_complete.json');rec['analysis_pending']=False;rec['verified_complete']=True;p.write(OUT/'repair_complete.json',rec)
    p.write(OUT/'delivery_verification.json',dict(passed=True,cards=378,local_references_verified=len(refs),visual_panels_verified=len(sel['records']),original_snapshot_reproduced=True,candidate_outputs=378,baseline_outputs=1134,production_changed=False))
    mainline=ROOT/'docs/research_mainline.json';m=p.read(mainline);entry=m['local_background_context_20261116'];entry.update(status='complete_not_promoted',completion=str(OUT/'completion.json'),verification=str(OUT/'delivery_verification.json'),conclusion=review['conclusion'],numeric_gates=p.read(OUT/'acceptance.json'),summary={k:dict(visible_mse_change_pct=data['groups'][k]['regions']['visible']['comparisons']['fusion']['change_pct'],normal_mae_change_pct=data['groups'][k]['normal_comparisons']['fusion']['change_pct']) for k in ('original250','assessment','expanded96')});p.write(mainline,m)
    ag=ROOT/'AGENTS.md';content=ag.read_text(encoding='utf-8');marker='- Local-background context experiment complete (2026-11-16):'
    if marker not in content:
        original=data['groups']['original250']['regions']['visible']['comparisons']['fusion']['change_pct'];expanded=data['groups']['expanded96']['regions']['visible']['comparisons']['fusion']['change_pct']
        item=f"{marker} `docs/context_fusion_20261116.md`;38626-parameter fusion adds9 local luminance statistics/144 zero-initialized weights,2500 matched BF16 updates, frozen SegFormer/full EoMT verified.384 detections reproduce all3 baseline masks;378 candidate SDXL CFG1/1024 outputs+1134 verified baselines,2 exact probes. VisibleMSE vs priorfusion original250 {original:+.3f}%,expanded96 {expanded:+.3f}%; source intervals/bright-dark/thin/normal/residual/visual decision in report. Known-material repeated development; no promotion or automatic extension.\n\n"
        content=content.replace('# Project training conventions\n\n','# Project training conventions\n\n'+item,1);ag.write_text(content,encoding='utf-8')
    print('DELIVERY_VERIFIED',flush=True)
if __name__=='__main__':main()
