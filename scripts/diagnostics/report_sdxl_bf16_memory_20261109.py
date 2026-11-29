"""Summarize measured complete-model training, without claiming restoration gains."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/sdxl_bf16_memory_20261109"
BASE = Path("D:/PhotoRevivalData/models/sdxl-inpainting-0.1")


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(4)
    source = read(BASE / 'restoration_source.json')
    assert source['status'] == 'complete_sha256_verified'
    results = []
    for path in sorted(OUT.glob('*/execution.json')):
        execution = read(path)
        config = execution['config']
        summary = execution['training_summary']
        item = {'run': path.parent.name, 'rank': config['lora_r'], 'resolution': config['resolution'],
                'returncode': execution['returncode'], 'success': execution['returncode'] == 0 and summary is not None,
                'device_peak_MiB': execution['peak_device_used_MiB']}
        if item['success']:
            assert summary['method'] == 'SDXL Inpainting + LoRA' and summary['precision'] == 'bf16'
            assert summary['optimizer_steps'] == config['max_train_steps']
            trace = [json.loads(line) for line in Path(summary['memory_trace']).read_text().splitlines()]
            forward = [x for x in trace if x['stage'] == 'after_unet_forward']
            backward = [x for x in trace if x['stage'] == 'after_backward']
            updates = [x for x in trace if x['stage'] == 'after_optimizer_step']
            assert len(updates) == summary['optimizer_steps']
            assert len(forward) == len(backward) >= len(updates)
            assert all(x['prediction_dtype'] == 'torch.bfloat16' for x in forward)
            assert all(x['loss_dtype'] == 'torch.float32' and math.isfinite(x['loss']) for x in backward)
            assert all(math.isfinite(x['gradient_norm']) for x in updates)
            checkpoint = Path(summary['checkpoint']) / 'adapter_model.safetensors'
            weights = load_file(str(checkpoint))
            assert all('lora_' in name and value.dtype == torch.float32 for name, value in weights.items())
            nonzero_B = sum(bool(value.count_nonzero()) for name, value in weights.items() if 'lora_B' in name)
            assert nonzero_B > 0, 'LoRA B was zero at initialization; saved adapter must show real updates'
            item.update(optimizer_steps=summary['optimizer_steps'], microbatches=len(backward),
                        trainable_parameters=summary['trainable_parameter_count'],
                        unet_total_parameters=summary['total_parameter_count'],
                        peak_allocated_MiB=summary['peak_cuda_memory_allocated_bytes']/1024**2,
                        peak_reserved_MiB=summary['peak_cuda_memory_reserved_bytes']/1024**2,
                        loop_seconds=summary['elapsed_seconds'], checkpoint=str(checkpoint),
                        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        nonzero_lora_B_tensors=nonzero_B, finite_gradients=True,
                        observed_latent_shapes=sorted({tuple(x['input_shape']) for x in forward}),
                        minimum_cuda_reported_free_MiB=min(x['cuda_free_bytes'] for x in trace)/1024**2,
                        stage_peaks_MiB={stage:max(x['peak_allocated_bytes'] for x in trace if x['stage']==stage)/1024**2
                                        for stage in {x['stage'] for x in trace}})
        else:
            failure = Path(config['output_dir']) / 'training_failure.json'
            item['failure'] = read(failure) if failure.exists() else 'See console.log; failed before recorded training step'
        results.append(item)
    assert results
    by_run = {row['run']: row for row in results}
    rank8 = by_run.get('r8_512', {})
    recommendation = ('512分辨率、rank 8、BF16、microbatch 1、梯度累积4、梯度检查点；已实测完成6次更新。'
                      '后续质量实验与rank 4同预算比较；更高秩、更多损失和长训稳定性未验证。'
                      if rank8.get('success') else '以已成功运行的配置为限，尚不能确认512/rank 8可行。')
    decision = {'method':'SDXL Inpainting + LoRA', 'base_source':source['repo'], 'revision':source['revision'],
                'base_destination':str(BASE), 'base_bytes':source['total_bytes'], 'results':results,
                'old_lora_restored':False, 'lora_initialization':'fresh from pretrained backbone; not a resumed old adapter',
                'scope':'Full pretrained model, bounded real training with backward and optimizer updates; no quality evaluation',
                'recommendation':recommendation,
                'limits':['CUDA allocator peaks differ from whole-device sampled VRAM.',
                          'Stage peaks are cumulative within each training interval, not standalone operator memory.',
                          'Short fixed-shape runs do not establish safety for higher resolutions, batches, added image losses or long training.',
                          'More LoRA capacity is not evidence of better restoration or normal-structure protection.']}
    write(OUT / 'results.json', decision)
    lines = ['# 完整SDXL BF16训练显存实测（2026-11-09）','',
             f'基础权重恢复到 `{BASE}`，固定官方版本 `{source["revision"]}`，{source["total_bytes"]/1024**3:.2f} GiB。四组权重通过官方SHA256校验。旧LoRA端点缺失，本次重新初始化LoRA，不称续训。','',
             '完整预训练SDXL Inpainting；冻结主干，只训练q/k/v/out LoRA，alpha/r=1；BF16前向，LoRA参数/AdamW状态/损失FP32，VAE编码FP32。microbatch=1、累积4、梯度检查点开启、EMA关闭。固定提示词在CPU编码一次；检测器不参与训练。','',
             '| 运行 | 分辨率 | rank | 更新数 | 可训练参数 | 分配峰值 MiB | 保留峰值 MiB | 整卡采样峰值 MiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in results:
        if row['success']:
            lines.append(f'| {row["run"]} | {row["resolution"]} | {row["rank"]} | {row["optimizer_steps"]} | {row["trainable_parameters"]:,} | {row["peak_allocated_MiB"]:.1f} | {row["peak_reserved_MiB"]:.1f} | {row["device_peak_MiB"]:.0f} |')
        else:
            lines.append(f'| {row["run"]} | {row["resolution"]} | {row["rank"]} | 失败，见日志 | — | — | — | {row["device_peak_MiB"]} |')
    lines += ['', '这是真实完整模型的训练执行测量，不是推理，也不是此前小型A的训练。已核对BF16输出、FP32损失、有限梯度、更新次数及保存后非零LoRA B参数。短测不代表修复质量改善或长训已完成。', '',
              '## 升秩结论', '', recommendation, '',
              'allocated/reserved是训练期间PyTorch分配器峰值；整卡数字来自nvidia-smi采样，包含系统和其他程序，也包含加载/保存阶段，可能漏过短暂峰值。各阶段记录为累计峰值。开启同步测量会影响速度，不用此处耗时作为吞吐基准。','',
              'CUDA mem_get_info报告的可用预算与“整卡容量减nvidia-smi占用”并不相同，尤其Windows WDDM下不能把两者混用。逐步可用预算见results.json和训练trace；不要按整卡占用差额推断还能任意增大batch或增加图像域损失。','',
              '本次沿用旧配对数据，1911对/637来源，助手视觉审核标签保留；已做清单完整校验。真实照片回归、保护/去痕平衡和正式更高秩训练仍需后续独立评价。','',
              '来源：[官方SDXL Inpainting模型](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1)。详细证据见同目录results.json，各运行的protocol.json、execution.json、console.log，以及D盘对应输出中的training_memory.jsonl和适配器。']
    (OUT / 'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
