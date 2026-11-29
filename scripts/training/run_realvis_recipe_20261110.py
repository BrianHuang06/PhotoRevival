"""Run both authorized recipes sequentially, recording actual GPU memory."""
from pathlib import Path
import sys,os,time,subprocess,json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110'
sys.path.insert(0,str(ROOT/'scripts/evaluation'))
from evaluate_sdxl_legacy_repro_20261110 import read,write,sha

def main():
 start=time.monotonic()
 while not (OUT/'protocol.json').exists():
  if time.monotonic()-start>3600:raise TimeoutError('Preparation did not complete')
  time.sleep(2)
 protocol=read(OUT/'protocol.json')
 files=[Path(__file__),ROOT/'scripts/training/train_realvis_recipe_20261110.py',ROOT/'scripts/training/realvis_recipe_support_20261110.py',OUT/'frozen_recipe_trainer.py']
 hashes={str(p):sha(p) for p in files}
 write(OUT/'implementation.json',dict(code=hashes,protocol_sha256=sha(OUT/'protocol.json')))
 env=os.environ.copy();env.update(PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 for arm in ('control','improved'):
  assert not (OUT/f'{arm}_execution.json').exists(),'Already executed; no implicit rerun'
  for p,h in hashes.items():assert sha(p)==h
  tick=time.monotonic();peak=0
  with (OUT/f'{arm}_console.log').open('w',encoding='utf-8') as log:
   command=[sys.executable,'-X','utf8','scripts/training/train_realvis_recipe_20261110.py',arm]
   proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
   while proc.poll() is None:
    result=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode==0:peak=max(peak,int(result.stdout.strip().splitlines()[0]))
    write(OUT/'training_status.json',dict(arm=arm,pid=proc.pid,seconds=time.monotonic()-tick,device_peak_MiB=peak))
    time.sleep(2)
  write(OUT/f'{arm}_execution.json',dict(returncode=proc.returncode,seconds=time.monotonic()-tick,device_peak_MiB=peak))
  if proc.returncode:
   print((OUT/f'{arm}_console.log').read_text(encoding='utf-8')[-4000:],flush=True)
   raise RuntimeError(arm+' training failed')
  print(arm+' completed full571 updates',flush=True)
 print('Both BF16 trainings complete; evaluating fixed masks',flush=True)
 result=subprocess.run([sys.executable,'-X','utf8','scripts/evaluation/evaluate_realvis_recipe_20261110.py'],cwd=ROOT,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
 assert result.returncode==0

if __name__=='__main__':main()
