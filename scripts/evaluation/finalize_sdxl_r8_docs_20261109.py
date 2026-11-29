"""Publish the verified run to current project documentation; never deploy weights."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_sdxl_r8_full_20261109 import OUT, read, write


def main():
    verification = read(OUT / 'delivery_verification.json')
    assert verification['passed']
    review = read(OUT / 'visual_review.json')
    training = read(OUT / 'training_execution.json')
    changes = read(OUT / 'changes.json')
    relative = 'artifacts/evaluations/sdxl_r8_full_20261109'
    report = 'docs/sdxl_r8_full_20261109.md'
    decision = dict(date='2026-11-10', status=review['status'], conclusion=review['conclusion'],
                    report=report, gallery=relative+'/index.html', detector_frozen=True,
                    default_changed=False, method='SDXL Inpainting + LoRA',
                    next_step=review['next_step'], changes=changes,
                    verification=relative+'/delivery_verification.json')
    decision['supplementary_step_check']=read(OUT/'schedule_check/review.json')
    write(OUT / 'decision.json', decision)
    write(OUT / 'completion.json', dict(completed=True, training_completed=True,
          evaluation_completed=True, visual_review_completed=True,
          verification_passed=True, production_changed=False, decision='decision.json'))
    write(OUT/'active_evaluation.json',dict(phase='complete',visual_review_completed=True,supplementary_check_completed=True))
    (OUT/'real_preview.html').write_text((OUT/'index.html').read_text(encoding='utf-8'),encoding='utf-8')
    text = (OUT / 'report.md').read_text(encoding='utf-8')
    text = text.replace('(index.html)', '(../'+relative+'/index.html)')
    text = text.replace('(schedule_check/index.html)', '(../'+relative+'/schedule_check/index.html)')
    text += '\n\n下一步：'+review['next_step']+'\n\n[执行与交付核验](../'+relative+'/delivery_verification.json)。\n'
    (ROOT / report).write_text(text, encoding='utf-8')
    mainline = read(ROOT/'docs/research_mainline.json')
    mainline.update(date='2026-11-10', status=review['status'], report=report,
                    full_model_inference_verified=True, full_quality_training_completed=True,
                    quality_evaluation_completed=True, verification=relative+'/delivery_verification.json',
                    next_step=review['next_step'], quality_conclusion=review['conclusion'],
                    formal_epoch_completed=True, quality_accepted=review['quality_accepted'],
                    old_lora_resumption='Old adapter absent; formal rank8 initialized fresh from restored base, not resumed or continued from smoke.',
                    resource_recommendation='512/rank8/BF16 is resource-feasible through429 updates at6.52GiB sampled whole-device peak; this is not a quality recommendation. Read the formal-run decision before more training.')
    mainline['formal_run'].update(evaluation_status='completed', quality_conclusion=review['conclusion'],
                                 gallery=relative+'/index.html', changes=changes,
                                 checkpoint=training['summary']['checkpoint'])
    mainline['formal_run']['step_check_conclusion']=decision['supplementary_step_check']['conclusion']
    write(ROOT/'docs/research_mainline.json', mainline)
    focus = read(ROOT/'docs/restoration_current_focus.json')
    focus.setdefault('historical_diffusion_memory_smoke_20261109', focus['latest_diffusion_training'])
    focus.update(date='2026-11-10', latest_experiment_document=report,
                 latest_research_decision=decision, current_gallery=relative+'/index.html',
                 current_gallery_role='Fixed-detector SDXL base / new rank8 LoRA / historical A, full photos',
                 next_comparison=review['next_step'],
                 limitations='571 training sources/1713 assistant_visual pairs; one epoch,429updates. Historical60 are regression, not new blind tests; auto-mask diagnostics have6 sources, known-mask validation66 sources. No matched full-epoch rank4 control.',
                 latest_diffusion_training=dict(method='SDXL Inpainting + LoRA',
                    report=report, resolution=512, rank=8, precision='bf16',
                    training_sources=571, training_pairs=1713, optimizer_steps=429,
                    historical_real_photos=60, auto_mask_held_sources=6, auto_mask_held_images=24,
                    known_mask_validation_sources=66, known_mask_validation_pairs=198,
                    checkpoint=training['summary']['checkpoint'], device_peak_MiB=training['device_peak_MiB'],
                    restoration_quality_evaluated=True, default_changed=False))
    focus['training_precision_policy'].update(mainline_status=review['status'],
                    mainline_full_training_completed=True, mainline_full_training_report=report)
    focus['status_field_meanings']['new_training'] = 'Includes completed Nov9-10 SDXL rank8/BF16 full epoch; earlierA training remains historical.'
    write(ROOT/'docs/restoration_current_focus.json', focus)
    intro = ('已完成[512 / rank 8 / BF16 正式一轮训练与对照]('+report+')：571个来源、1713对样本、429次更新，'
             '训练整卡峰值6.52GiB。固定检测器，完成[60张历史整图对照]('+relative+'/index.html)、24张自动掩码诊断和198对已知掩码验证。'
             +review['conclusion']+' 网页默认未替换。')
    readme = ROOT/'README.md'
    content = readme.read_text(encoding='utf-8')
    marker = '完整SDXL基础权重已恢复到 '
    if marker not in content:
        marker = '已完成[512 / rank 8 / BF16 正式一轮训练与对照]'
    start = content.index(marker)
    end = content.index('主线入口为 ', start)
    content = content[:start] + intro + '\n\n基础权重仍位于D盘；此前[显存短测](docs/sdxl_bf16_memory_20261109.md)保留供追溯，正式训练使用重新初始化的LoRA。\n\n' + content[end:]
    readme.write_text(content, encoding='utf-8')
    guide = ROOT/'docs/training.md'
    content = guide.read_text(encoding='utf-8')
    start = content.index('**最新执行结果')
    end = content.index('\n\n', start)
    content = content[:start] + '**最新执行结果（11月10日）：** '+intro.replace(report,'sdxl_r8_full_20261109.md').replace('('+relative,'(../'+relative) + content[end:]
    content = content.replace('已用随机初始化的小型UNet＋VAE验证真实2步训练、', '恢复前曾用随机初始化的小型UNet＋VAE验证真实2步训练、')
    content = content.replace('完整权重缺失，详见[主线恢复报告]', '当时完整权重缺失，详见历史[主线恢复报告]')
    content = content.replace('先完成完整模型恢复与训练峰值测量，再讨论升秩；不默认加宽A。', '该恢复步骤现已完成；历史小模型检查不能替代本轮完整SDXL记录，不默认加宽A。')
    guide.write_text(content, encoding='utf-8')
    agents = ROOT/'AGENTS.md'
    content = agents.read_text(encoding='utf-8')
    lines = content.splitlines()
    lines = [('- Mainline entry: `scripts/training/train_diffusion_lora.py`; latest status: `docs/research_mainline.json` and `docs/sdxl_r8_full_20261109.md`. Full512/rank8/BF16 epoch completed (1713 pairs,429updates) and fixed-detector comparison completed. Read the actual quality decision before proposing more training or promotion. Weights remain on D; production was not replaced. A is only a historical comparator.') if line.startswith('- Mainline entry:') else line for line in lines]
    agents.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Updated project documents and completion record; production unchanged')


if __name__ == '__main__':
    main()
