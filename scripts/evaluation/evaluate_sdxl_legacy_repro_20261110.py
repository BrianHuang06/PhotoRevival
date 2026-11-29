"""Historical whole-image inference, without changing historical source files."""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/evaluation')]
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
OUT = ROOT / 'artifacts/evaluations/sdxl_legacy_repro_20261110'
PREVIOUS = ROOT / 'artifacts/evaluations/sdxl_r8_full_20261109'
ARMS = ('base', 'r8_old_inference', 'r4_reproduced')

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(p)

def picture(p, mode='RGB'):
    from PIL import Image
    with Image.open(p) as im:
        return im.convert(mode)

def rows():
    result = []
    for group in ('real', 'held'):
        for row in read(OUT / f'{group}_cases.json'):
            result.append(dict(row, group=group, seed=42))
    for row in read(OUT / 'dev_cases.json'):
        for seed in (42, 817):
            result.append(dict(id=row['id'], source=row['source_id'], group='dev', seed=seed,
                               input=str(ROOT / row['degraded_path']), target=str(ROOT / row['clean_path']),
                               mask=str(ROOT / row['mask_path'])))
    focus = ['D070','D071','D021','D038','N134','N081','P039','D005','D033','D072','D073','D074','D075']
    result.sort(key=lambda r: (0 if r['group'] == 'real' else 1 if r['group'] == 'held' else 2,
                              focus.index(r['id']) if r['id'] in focus else 99, r['id'], r['seed']))
    return result

def freeze():
    from evaluate_reconstruction_lora_pilot import dependency_files
    p = read(OUT / 'protocol.json')
    execution = read(OUT / 'training_execution.json')
    assert execution['returncode'] == 0 and execution['summary']['optimizer_steps'] == 429
    endpoint = Path(execution['summary']['checkpoint'])
    assert sha(endpoint / 'adapter_model.safetensors') == execution['checkpoint_sha256']
    assert read(endpoint / 'adapter_config.json')['r'] == 4
    # Runtime changes since October are disclosed, not hidden as exact identity.
    historical = read(ROOT / 'artifacts/evaluations/reconstruction_lora_pilot_20261017/inference_config.json')['config']
    files = [Path(__file__), *dependency_files()[1:]]
    paths = {str(f):sha(f) for f in files}
    record = dict(protocol_sha256=sha(OUT / 'protocol.json'), code=paths,
                  historical_code_match={f:paths.get(f) == digest for f,digest in historical['code_sha256'].items() if f in paths},
                  adapters={'base':None, 'r8_old_inference':str(Path(read(PREVIOUS / 'evaluation_implementation.json')['checkpoint']).parent),
                            'r4_reproduced':str(endpoint)},
                  expected_outputs_per_arm=156, training_precision='bf16', inference_precision='fp16',
                  explicit_transfer='rank8 trained512 is intentionally evaluated at historical256 for diagnosis; not its native setting')
    record['adapter_hashes'] = {k:sha(Path(v) / 'adapter_model.safetensors') for k,v in record['adapters'].items() if v}
    assert record['adapter_hashes']['r8_old_inference'] == read(PREVIOUS / 'training_execution.json')['checkpoint_sha256']
    dest = OUT / 'evaluation_implementation.json'
    if dest.exists():
        assert read(dest) == record, 'Frozen evaluation changed'
    else:
        write(dest, record)
    for name, digest in p['manifests'].items():
        assert sha(OUT / name) == digest
    print('Frozen historical inference and all three adapters', flush=True)

def infer(arm):
    import numpy as np
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
    from photo_revival import restoration_inputs as inputs
    from evaluate_reconstruction_lora_pilot import metrics, audit_loaded_adapter
    from evaluate_sdxl_r8_full_20261109 import metric
    f = read(OUT / 'evaluation_implementation.json')
    for path, digest in f['code'].items():
        assert sha(path) == digest, path
    assert sha(OUT / 'protocol.json') == f['protocol_sha256']
    adapter = f['adapters'][arm]
    if adapter:
        assert sha(Path(adapter) / 'adapter_model.safetensors') == f['adapter_hashes'][arm]
    runner = TwoStageRestorationPipeline(read(OUT / 'training_config.json')['base_model'], lora_path=adapter, device='cuda')
    runner.load_sdxl()
    runner.sdxl_pipe.set_progress_bar_config(disable=True)
    runner.sdxl_pipe.unet.eval()
    audit = audit_loaded_adapter(runner.sdxl_pipe.unet, Path(adapter))[0] if adapter else None
    all_rows = rows()
    assert len(all_rows) == f['expected_outputs_per_arm']
    start = time.monotonic()
    try:
        for i, row in enumerate(all_rows, 1):
            dest = OUT / row['group'] / row['id'] / str(row['seed'])
            record_path = dest / f'{arm}.json'
            if record_path.exists():
                record = read(record_path)
                assert record['implementation_sha256'] == sha(OUT / 'evaluation_implementation.json')
                assert sha(record['output']) == record['output_sha256']
                continue
            original = picture(row['input'])
            support = picture(row['mask'], 'L')
            work, fitted = runner._prepare_working_image(original, 256)
            work_mask = runner._mask_to_working(support, fitted, work.size)
            calls, raw = [], []
            def observe(module, args, output):
                value = output[0] if isinstance(output, tuple) else output.sample
                assert torch.isfinite(value).all()
                calls.append(str(value.dtype))
            handle = runner.sdxl_pipe.unet.register_forward_hook(observe)
            original_run = runner._run_sdxl
            def capture(*args, **kwargs):
                result = original_run(*args, **kwargs)
                raw.append(result.copy())
                return result
            runner._run_sdxl = capture
            tick = time.monotonic()
            try:
                with torch.inference_mode():
                    result = runner.run(original, stage1_strength=.4, stage2_strength=0,
                        use_swinir=False, seed=row['seed'], mode='restore', guidance_scale=7.5,
                        num_inference_steps=10, blend_factor=1., external_mask=support, target_size=256,
                        allow_resolution_mismatch=(arm == 'r8_old_inference'),
                        prompt_stage1='restored old photo, repaired, clean, no scratches')['final']
            finally:
                runner._run_sdxl = original_run
                handle.remove()
            assert len(calls) == (4 if work_mask.getbbox() else 0)
            assert all(v == 'torch.float16' for v in calls)
            x, z, m = np.asarray(original), np.asarray(result), np.asarray(support) > 0
            assert np.array_equal(z[~m], x[~m])
            if raw:
                reconstructed = inputs.composite_writeback(runner._to_original(
                    inputs.composite_writeback(raw[0], work, work_mask), fitted, original.size), original, support)
                assert np.array_equal(np.asarray(reconstructed), z)
            dest.mkdir(parents=True, exist_ok=True)
            output = dest / f'{arm}.png'
            result.save(output)
            record = dict(id=row['id'], group=row['group'], seed=row['seed'], arm=arm,
                source=row.get('source', row.get('source_id')), input_sha256=sha(row['input']),
                mask_sha256=sha(row['mask']), output=str(output), output_sha256=sha(output),
                implementation_sha256=sha(OUT / 'evaluation_implementation.json'),
                seconds=time.monotonic()-tick, actual_steps=len(calls), working_size=list(work.size),
                original_size=list(original.size), adapter_audit=audit, outside_mask_changed=0,
                vanished_work_mask=not bool(work_mask.getbbox()))
            if row['group'] != 'real':
                clean = picture(row['target'])
                record['primary_metrics'] = metrics(clean, result, original, support)
                y = np.asarray(clean)
                damaged = np.max(abs(x.astype(int)-y.astype(int)), axis=2) > 2
                record['selected_metrics'] = dict(normal_mae=metric(z,y,m & ~damaged),
                    damage_mse=metric(z,y,m & damaged,2),all_damage_mse=metric(z,y,damaged,2))
            write(record_path, record)
            write(OUT / f'{arm}_status.json', dict(completed=i,total=len(all_rows),last=row['id'],seconds=time.monotonic()-start))
            print(f'{arm} {i}/{len(all_rows)} {row["group"]} {row["id"]} seed{row["seed"]} {record["seconds"]:.1f}s', flush=True)
    finally:
        runner.cleanup()
        del runner
        gc.collect()
        torch.cuda.empty_cache()
    write(OUT / f'{arm}_completion.json', dict(complete=True,count=len(all_rows),seconds=time.monotonic()-start))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['freeze', *ARMS])
    args = ap.parse_args()
    freeze() if args.action == 'freeze' else infer(args.action)
