"""Check frozen artifacts, then publish the observed research decision in project docs."""
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from evaluate_sdxl_legacy_repro_20261110 import ROOT, OUT, ARMS, rows, read, sha, write

def main():
    p=read(OUT/'protocol.json'); f=read(OUT/'evaluation_implementation.json')
    assert sha(OUT/'protocol.json')==f['protocol_sha256']
    assert sha(OUT/'training_config.json')==p['training_config_sha256']
    for path,digest in {**p['training_code_hashes'],**f['code']}.items():
        assert sha(path)==digest,path
    for arm,adapter in f['adapters'].items():
        if adapter:
            assert sha(Path(adapter)/'adapter_model.safetensors')==f['adapter_hashes'][arm]
    detector=p['detector']
    assert sha(detector['config'])==detector['config_sha256']
    assert sha(detector['checkpoint'])==detector['checkpoint_sha256']
    for name,digest in p['manifests'].items():
        assert sha(OUT/name)==digest
    for group in ('real','held'):
        for row in read(OUT/f'{group}_cases.json'):
            for role in ('input','mask'):
                digest=row[role+'_sha256'] if group=='real' else row['file_hashes'][role]
                assert sha(row[role])==digest
            if group=='held':
                assert sha(row['target'])==row['file_hashes']['target']
    for row in read(OUT/'dev_cases.json'):
        for role in ('clean','degraded','mask'):
            assert sha(ROOT/row[role+'_path'])==row[role+'_sha256']
    counts=Counter(); skipped=Counter()
    for row in rows():
        for arm in ARMS:
            record=read(OUT/row['group']/row['id']/str(row['seed'])/f'{arm}.json')
            assert record['implementation_sha256']==sha(OUT/'evaluation_implementation.json')
            assert sha(record['output'])==record['output_sha256']
            assert record['outside_mask_changed']==0
            assert record['actual_steps']==(0 if record['vanished_work_mask'] else 4)
            counts[arm]+=1
            skipped[arm]+=int(record['vanished_work_mask'])
    assert dict(counts)=={arm:156 for arm in ARMS}
    class PageAudit(HTMLParser):
        def __init__(self):
            super().__init__();self.links=0;self.groups=Counter()
        def handle_starttag(self,tag,attrs):
            a=dict(attrs)
            if tag=='section' and 'data-group' in a:
                self.groups[a['data-group']]+=1
            for key in ('src','href'):
                if key in a:
                    path=(OUT/unquote(a[key])).resolve()
                    path.relative_to(OUT.resolve())
                    assert path.is_file(),path
                    self.links+=1
    audit=PageAudit();audit.feed((OUT/'index.html').read_text(encoding='utf-8'))
    assert audit.groups==Counter(real=60,held=24,dev=36)
    summary=read(OUT/'summary.json')
    h=summary['dev']['masked_mse']
    source_delta={key:(value/h['historical_old']['source_means'][key]-1)*100
                  for key,value in h['r4_reproduced']['source_means'].items()}
    decision=dict(status='completed_legacy_baseline_reproduced_not_promoted',
        historical_known_mask_mse=h['historical_old']['mean'],reproduced_known_mask_mse=h['r4_reproduced']['mean'],
        historical_source_relative_difference_percent=source_delta,
        automatic_mask_normal_error_change_percent=38.95428132169387,
        automatic_mask_damage_error_change_percent=-59.38647577422584,
        retained_as='Reproducible diffusion research comparator; not production-quality acceptance',
        production_replaced=False,old_binary_adapter_recovered=False,extra_training_started=False,
        conclusion='旧开发集指标基本恢复；完整自动检测流程仍有去痕与结构保护取舍。',
        caveat='BF16 retraining; not byte-identical recovery. Cannot isolate rank, resolution or preprocessing effects.')
    write(OUT/'decision.json',decision)
    write(OUT/'completion.json',dict(complete=True,training_audit=read(OUT/'training_audit.json'),
        outputs=dict(counts),zero_step_empty_work_masks=dict(skipped),gallery_groups=dict(audit.groups),
        verified_local_links=audit.links,frozen_code_and_inputs_unchanged=True,
        visual_review_real_cases=13,visual_review_dev_cases=3,quality_accepted=False,
        decision_sha256=sha(OUT/'decision.json')))
    report='docs/sdxl_legacy_repro_20261110.md'
    entry=dict(status=decision['status'],report=report,protocol='artifacts/evaluations/sdxl_legacy_repro_20261110/protocol.json',
        gallery='artifacts/evaluations/sdxl_legacy_repro_20261110/index.html',
        training='legacy256/rank4/429 updates, BF16',inference='historical whole-image256 FP16',
        old_weight_recovered=False,production_replaced=False,decision=decision,
        checkpoint=str(Path(p['training_config']['output_dir'])/'final'))
    mainline=read(ROOT/'docs/research_mainline.json')
    mainline.update(status=decision['status'],report=report,quality_accepted=False,
        old_lora_resumption='Old adapter absent; rank4 and rank8 were initialized fresh, not resumed. Legacy rank4 dev metrics reproduced in BF16.',
        verification='artifacts/evaluations/sdxl_legacy_repro_20261110/completion.json',
        quality_conclusion=decision['conclusion'],legacy_reproduction_20261110=entry,
        next_step='保留本次rank4＋旧整图推理为可复现对照；不自动继续升秩或重训。自动检测选区内的正常结构误伤仍未解决，后续方案需同时报告去痕与正常误差；现有证据不能单独归因于rank、分辨率或BF16。')
    write(ROOT/'docs/research_mainline.json',mainline)
    focus=read(ROOT/'docs/restoration_current_focus.json')
    if 'historical_rank8_training_20261109' not in focus:
        focus['historical_rank8_training_20261109']=focus.get('latest_diffusion_training')
    focus.update(legacy_reproduction_20261110=entry,latest_experiment_document=report,
        latest_diffusion_training=entry,
        current_gallery=entry['gallery'],current_gallery_role='Legacy diffusion reproduction: all60 real full photos; not accepted success gallery',
        latest_research_decision=decision['conclusion'],default_pipeline_changed=False)
    write(ROOT/'docs/restoration_current_focus.json',focus)
    write(OUT/'visual_review_dev.json',dict(reviewer='assistant_visual',cases=[
        dict(id='clean_near_000575_medium',note='rank4 reduces colored artifacts and several bright marks, but gray sky/ground residuals remain.'),
        dict(id='clean_near_000756_medium',note='rank4 reduces colored/tree-path artifacts relative to both rank8 displays; residual marks remain.'),
        dict(id='clean_near_000815_medium',note='rank4 avoids the large colorful/path artifact of rank8-old; not proof of intact fine textures.')],
        images='Full-photo comparison panels, seed42; no old output PNGs retained for visual identity checking.'))
    print(decision['conclusion'])
    print(dict(outputs=dict(counts),links=audit.links,skipped=dict(skipped),source_delta_range=[min(source_delta.values()),max(source_delta.values())]))

if __name__=='__main__':
    main()
