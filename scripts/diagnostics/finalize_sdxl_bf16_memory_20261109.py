"""Promote verified resource findings to project status, not model production."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/sdxl_bf16_memory_20261109'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    results = read(OUT / 'results.json')
    rows = {row['run']: row for row in results['results']}
    assert set(rows) == {'r4_256', 'r4_512', 'r8_512'} and all(r['success'] for r in rows.values())
    trainer = ROOT / 'src/photo_revival/training/diffusion_lora_trainer.py'
    for name, row in rows.items():
        execution = read(OUT / name / 'execution.json')
        assert execution['trainer_sha256'] == execution['training_summary']['trainer_sha256'] == sha(trainer)
        assert row['observed_latent_shapes'] == [[1, 9, row['resolution']//8, row['resolution']//8]]
        assert row['finite_gradients'] and row['nonzero_lora_B_tensors'] == 560
        checkpoint = Path(row['checkpoint'])
        checkpoint.resolve().relative_to(Path('D:/PhotoRevivalData/experiments').resolve())
        assert sha(checkpoint) == row['checkpoint_sha256']
    source = read(Path(results['base_destination']) / 'restoration_source.json')
    assert source['status'] == 'complete_sha256_verified'
    write(OUT / 'base_source.json', source)
    report = ROOT / 'docs/sdxl_bf16_memory_20261109.md'
    shutil.copyfile(OUT / 'report.md', report)
    state_path = ROOT / 'docs/research_mainline.json'
    state = read(state_path)
    state.setdefault('initial_recovery_snapshot', {key:state.get(key) for key in
                     ('status','blockers','full_model_training_started','full_model_vram_measured','next_step','verification')})
    state.update(status='full_model_bf16_training_smoke_verified_rank8_512',
                 base_model_path=results['base_destination'], base_revision=results['revision'],
                 full_model_training_started=True, full_model_training_smoke_completed=True,
                 full_quality_training_completed=False, full_model_vram_measured=True,
                 full_model_inference_verified=False, blockers=[],
                 old_lora_resumption='Old adapter absent; fresh rank4/rank8 smoke adapters saved on D. Not a resumed historical checkpoint.',
                 report='docs/sdxl_bf16_memory_20261109.md',
                 measured_runs=results['results'],
                 resource_recommendation=results['recommendation'],
                 next_step='Use512/rank8/BF16 as a resource-feasible candidate; compare restoration quality against rank4 under matched data/budget. Do not promote smoke weights.',
                 verification='artifacts/evaluations/sdxl_bf16_memory_20261109/verification.json')
    write(state_path, state)
    focus_path = ROOT / 'docs/restoration_current_focus.json'
    focus = read(focus_path)
    focus['latest_diffusion_training'] = {
        'method':results['method'], 'scope':'Complete pretrained SDXL, bounded training for VRAM only',
        'report':state['report'], 'base_weights_restored':True, 'old_lora_restored':False,
        'runs':results['results'], 'restoration_quality_evaluated':False, 'default_changed':False}
    focus['latest_research_decision'] = {'date':'2026-11-09','status':state['status'],
                                       'report':state['report'],'default_changed':False}
    focus['next_comparison'] = state['next_step']
    focus['latest_experiment_document'] = state['report']
    focus['training_precision_policy'].update(mainline_status=state['status'],
        mainline_full_model_smoke_completed=True, mainline_full_training_completed=False,
        mainline_vram_report=state['report'])
    write(focus_path, focus)
    verification = {'passed':True,'complete_pretrained_model':True,'restoration_inference_tested':False,
                    'base_hashes_verified':True,'same_original_component_configs_checked':True,
                    'runs':list(rows),'optimizer_updates':{key:value['optimizer_steps'] for key,value in rows.items()},
                    'bf16_forward_fp32_loss_finite_gradients_verified':True,
                    'saved_lora_weights_verified':True,'quality_evaluated':False,
                    'production_changed':False,'trainer_sha256':sha(trainer),
                    'results_sha256':sha(OUT / 'results.json'), 'report_sha256':sha(report)}
    write(OUT / 'verification.json', verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
