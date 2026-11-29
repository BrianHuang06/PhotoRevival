"""Execute the frozen full epoch, monitor GPU, and require all429 updates."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_r8_full_20261109'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=read(OUT/'protocol.json'); config=p['training_config']; dest=Path(config['output_dir'])
    assert sha(OUT/'training_config.json')==p['training_config_sha256']
    assert all(sha(path)==digest for path,digest in p['training_code_hashes'].items())
    if (OUT/'training_execution.json').exists() or (dest.exists() and any(dest.iterdir())):
        raise FileExistsError('Training already exists; never overwrite or silently retrain')
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',
        HF_HOME='D:/PhotoRevivalData/cache/huggingface',TORCH_HOME='D:/PhotoRevivalData/cache/torch')
    started=time.monotonic(); peak=0; last=0
    command=[sys.executable,'-X','utf8','scripts/training/train_diffusion_lora.py','--config',str(OUT/'training_config.json'),'--train']
    with (OUT/'training_console.log').open('w',encoding='utf-8') as log, (OUT/'device_memory.jsonl').open('w',encoding='utf-8') as trace:
        proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        print(f'Full-epoch training PID {proc.pid}',flush=True)
        while proc.poll() is None:
            sample=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],
                capture_output=True,text=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
            if sample.returncode==0:
                used,util=map(float,sample.stdout.strip().splitlines()[0].split(','));peak=max(peak,used)
                trace.write(json.dumps(dict(seconds=time.monotonic()-started,device_MiB=used,gpu_utilization=util))+'\n');trace.flush()
            if time.monotonic()-last>30:
                print(f'Training elapsed {time.monotonic()-started:.0f}s; device peak {peak:.0f} MiB',flush=True);last=time.monotonic()
            time.sleep(1)
    summary=read(dest/'training_summary.json') if (dest/'training_summary.json').exists() else None
    result=dict(returncode=proc.returncode,seconds=time.monotonic()-started,device_peak_MiB=peak,
                summary=summary,protocol_sha256=sha(OUT/'protocol.json'))
    if summary:
        result['checkpoint_sha256']=sha(Path(summary['checkpoint'])/'adapter_model.safetensors')
    (OUT/'training_execution.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    assert proc.returncode==0 and summary and summary['optimizer_steps']==429
    assert summary['train_samples']==1713 and summary['precision']=='bf16'
    print('COMPLETED: all1713 pairs,429 optimizer updates, saved final LoRA',flush=True)


if __name__=='__main__':
    main()
