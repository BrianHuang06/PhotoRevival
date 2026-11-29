"""Merge completed human-readable visual notes with exact reviewed image hashes."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p

def main():
    out=p.OUT
    early=p.read(out/'early_visual_notes.json')
    extra=p.read(out/'final_extra_visual_notes.json')
    old=p.read(out/'existing_visual_notes.json')
    selection=p.read(out/'new_visual_selection.json')
    old_selection=p.read(out/'existing_visual_selection.json')
    rows=old_selection+selection['damage']+selection['identity']+selection['supplementary_normal']
    assert not (set(early['notes'])&set(extra))
    notes={**old,**early['notes'],**extra}
    assert set(notes)=={r['id'] for r in rows}
    old_hashes=p.read(out/'existing_visual_verification.json')['hashes']
    for r in rows:
        if r['id'] in early['hashes']:
            assert p.sha(r['path'])==early['hashes'][r['id']]
        if r['path'] in old_hashes:
            assert p.sha(r['path'])==old_hashes[r['path']]
    conclusion=(
        '扩展评测完成，融合不是全面最优。原250例中的123例规则细痕上，融合修复MSE较当前下降31.62%、较EoMT下降23.05%。'
        '新增24来源的96例稀疏素材细痕中，融合较当前修复MSE高0.91%（来源聚类95%区间−6.45%至+8.69%，无明确优势），'
        '逐图平均召回由65.21%降至61.38%，该差值区间未跨零；正常MAE由0.007800降至0.001579（0–255尺度，下降79.76%）。'
        '融合较EoMT修复MSE下降38.98%，但原样控制的正常改动仍比EoMT多。'
        '融合减少误改的同时仍有细痕遗漏与局部修复退步，保留为研究候选，不认定质量通过，不更换生产模型。'
        '这些是已知素材、重复开发及历史来源的受控评测，不是实拍盲测准确率，旧6组的97.05%不能继续概括总体细划痕能力。'
    )
    visual_summary=(
        '原250细痕代表中，融合能消除更多部分亮暗细痕，但仍有残点、灰痕和结构变化；218衣物重画、185曲线区域灰色伪影等失败记录保留。'
        '新集000090亮/暗高强度石台短痕是明确的融合回归，当前清除较多；000163暗痕的EoMT结果更干净。'
        '000431亮线、000860暗斜痕及000057暗线则显示当前或融合有较好去损，但仍有细点或淡线残留。'
        '000666弱暗痕的EoMT与融合整图未改，属于漏修，不能以外观变化小算成功。'
        '000640原样输入中当前和EoMT未改而融合改动少量像素；000163原样输入的既有淡线被当前/融合减弱，应按内容保护变化记录。'
        '正常重点裁片的主体轮廓多数仍保留，局部纹理、明暗和边线仍有变化，不能把平均正常误差小等同零误修。'
        '000728及000764部分痕迹/误改位于装裱边缘，单列说明其场景限制。'
        '这些检查覆盖预定代表和数值回归案例，但不是对370例逐像素人工标注或主观盲评。'
    )
    result=dict(quality_accepted=False,conclusion=conclusion,visual_summary=visual_summary,
                notes=notes,hashes={r['id']:p.sha(r['path']) for r in rows},
                reviewed_crops=len(rows),existing_representatives=len(old_selection),
                new_damage_crops=len(selection['damage']),new_identity_crops=len(selection['identity']),
                additional_normal_crops=len(selection['supplementary_normal']),
                blind=False,training=False,production_changed=False)
    p.write(out/'visual_review.json',result)
    print('Recorded visual review:',len(rows))

if __name__=='__main__':
    main()
