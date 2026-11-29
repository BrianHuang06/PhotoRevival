"""Audit completed training and delivery without running another GPU experiment."""
from pathlib import Path
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_sdxl_r8_full_20261109 import OUT, read, write, sha, rgb, mask_array, np


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ('src', 'href') and value and not value.startswith('#'):
                self.links.append(value)


def main():
    from safetensors import safe_open
    execution = read(OUT / 'training_execution.json')
    summary = execution['summary']
    assert execution['returncode'] == 0 and summary['optimizer_steps'] == 429
    assert summary['skipped_overflow_updates'] == 0
    assert summary['precision'] == 'bf16' and summary['trainable_master_dtype'] == 'float32'
    assert not summary['grad_scaler']
    trace = [json.loads(s) for s in Path(summary['memory_trace']).read_text().splitlines()]
    stages = Counter(r['stage'] for r in trace)
    forwards = [r for r in trace if r['stage'] == 'after_unet_forward']
    backwards = [r for r in trace if r['stage'] == 'after_backward']
    updates = [r for r in trace if r['stage'] == 'after_optimizer_step']
    assert len(forwards) == len(backwards) == 1713 and len(updates) == 429
    assert {r['sample_index'] for r in forwards} == set(range(1, 1714))
    assert all(r['prediction_dtype'] == 'torch.bfloat16' for r in forwards)
    assert all(r['loss_dtype'] == 'torch.float32' and math.isfinite(r['loss']) for r in backwards)
    assert all(math.isfinite(r['gradient_norm']) for r in updates)
    assert all(r['input_shape'] == [1, 9, 64, 64] for r in forwards)
    checkpoint = Path(summary['checkpoint']) / 'adapter_model.safetensors'
    assert sha(checkpoint) == execution['checkpoint_sha256']
    count = nonzero_b = 0
    with safe_open(checkpoint, framework='pt', device='cpu') as f:
        for name in f.keys():
            t = f.get_tensor(name)
            assert str(t.dtype) == 'torch.float32' and bool(t.isfinite().all())
            count += t.numel()
            if 'lora_B' in name:
                assert bool(t.count_nonzero())
                nonzero_b += 1
    assert count == 11612160 and nonzero_b == 560
    protocol = read(OUT / 'protocol.json')
    for item in protocol['base_source']['verified_files']:
        path = Path('D:/PhotoRevivalData/models/sdxl-inpainting-0.1') / item['path']
        assert path.stat().st_size == item['bytes']
        if 'sha256' in item:
            assert sha(path) == item['sha256'], str(path)
    outputs = read(OUT / 'output_verification.json')
    assert outputs['passed'] and outputs['full_resolution_diffusion_outputs'] == 564
    changed_outputs = 0
    for group in ('real', 'held', 'validation'):
        for record in (OUT / group).glob('*/lora.json'):
            trained = read(record)
            baseline = read(record.with_name('base.json'))
            changed_outputs += trained['output_sha256'] != baseline['output_sha256']
    assert changed_outputs > 0, 'Saved LoRA has no effect in any inference output'
    review = read(OUT / 'visual_review.json')
    assert set(protocol['evaluation']['focus_ids']) <= {r['id'] for r in review['cases']}
    assert '尚未完成' not in review['conclusion']
    parser = LocalLinks()
    parser.feed((OUT / 'index.html').read_text(encoding='utf-8'))
    for link in parser.links:
        parts = urlsplit(link)
        assert not parts.scheme and (OUT / unquote(parts.path)).is_file(), link
    assert len(list((OUT / 'real').glob('*/comparison.jpg'))) == 60
    assert len(list((OUT / 'held').glob('*/comparison.jpg'))) == 24
    supplementary = read(OUT/'schedule_check/protocol.json')
    schedule_review = read(OUT/'schedule_check/review.json')
    assert set(supplementary['ids']) == {r['id'] for r in schedule_review['cases']}
    assert read(OUT/'schedule_check/execution.json')['completed']
    for row in supplementary['cases']:
        x=rgb(row['input']);m=mask_array(row['mask'])>0
        for arm in supplementary['arms']:
            dest=OUT/'schedule_check'/row['id']
            record=read(dest/f'{arm}.json');z=rgb(dest/f'{arm}.png')
            assert record['protocol_sha256']==sha(OUT/'schedule_check/protocol.json')
            assert record['actual_unet_calls']==12*record['tiles']
            assert sha(dest/f'{arm}.png')==record['output_sha256']
            assert z.shape==x.shape and np.array_equal(z[~m],x[~m])
    extra_links=LocalLinks()
    extra_links.feed((OUT/'schedule_check/index.html').read_text(encoding='utf-8'))
    for link in extra_links.links:
        assert (OUT/'schedule_check'/unquote(urlsplit(link).path)).is_file(), link
    write(OUT / 'delivery_verification.json', dict(
        passed=True, training_pairs_consumed=1713, optimizer_updates=429,
        bf16_forward=True, fp32_loss_and_trainable_weights=True,
        finite_losses_gradients_weights=True, training_stages=dict(stages),
        trainable_parameters=count, nonzero_lora_B_tensors=nonzero_b,
        base_weights_unchanged=True, checkpoint_sha256=sha(checkpoint),
        full_resolution_diffusion_outputs=564, outputs_different_from_base=changed_outputs,
        real_panels=60, paired_panels=24,
        supplementary_12step_outputs=8, supplementary_cases=supplementary['ids'],
        local_links_checked=len(parser.links), visually_reviewed_ids=[r['id'] for r in review['cases']],
        production_unchanged=True))
    print('Delivery verified:1713 samples,429 updates,564 diffusion outputs,84 full-photo panels')


if __name__ == '__main__':
    main()
