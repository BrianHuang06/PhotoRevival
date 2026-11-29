"""Evaluate both trained recipes using the unchanged historical inference engine."""
from pathlib import Path
import sys,json,shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation')]
import evaluate_sdxl_legacy_repro_20261110 as legacy
from evaluate_sdxl_legacy_repro_20261110 import read,write,sha
OUT=ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110'
EVAL=OUT/'evaluation'
PRE=ROOT/'artifacts/evaluations/realvis_pretrained_20261110'
OLD=legacy.OUT

def main():
 for arm in ('control','improved'):
  assert read(OUT/f'{arm}_execution.json')['returncode']==0
  c=read(OUT/f'{arm}_completion.json');assert c['summary']['optimizer_steps']==571
 EVAL.mkdir(parents=True,exist_ok=True)
 for group in ('real','held'):write(EVAL/f'{group}_cases.json',read(OLD/f'{group}_cases.json'))
 write(EVAL/'dev_cases.json',[])
 write(EVAL/'training_config.json',read(OUT/'control_config.json'))
 write(EVAL/'protocol.json',dict(training_protocol_sha256=sha(OUT/'protocol.json'),precision='FP16 historical inference',selection='fixed final571, no claim of optimal checkpoint'))
 old=read(OLD/'evaluation_implementation.json')
 adapters={a:f'D:/PhotoRevivalData/experiments/realvis_lora_recipe_20261110/{a}/final' for a in ('control','improved')}
 record=dict(code=old['code'],protocol_sha256=sha(EVAL/'protocol.json'),adapters=adapters,
  adapter_hashes={a:sha(Path(p)/'adapter_model.safetensors') for a,p in adapters.items()},expected_outputs_per_arm=84)
 write(EVAL/'evaluation_implementation.json',record)
 legacy.OUT=EVAL
 for arm in adapters:legacy.infer(arm)
 # Reuse the full-photo report with explicitly relabelled arms.
 import report_realvis_20261110 as report
 gallery=EVAL/'gallery'
 report.OUT=gallery
 report.LABELS={'base':'RealVisXL + 原配方 LoRA','realvis':'RealVisXL + 改进配方 LoRA','r4_reproduced':'RealVisXL 未微调（参考）'}
 cases=read(PRE/'protocol.json')['cases']
 for row in cases:
  row['references']={
   'base':read(EVAL/row['group']/row['id']/'42/control.json'),
   'r4_reproduced':read(PRE/row['group']/row['id']/'realvis.json')}
 protocol=read(EVAL/'protocol.json');protocol['cases']=cases
 # Keep the frozen inference protocol unchanged; gallery gets its own manifest.
 write(gallery/'protocol.json',protocol)
 for row in cases:
  r=read(EVAL/row['group']/row['id']/'42/improved.json')
  r['protocol_sha256']=sha(gallery/'protocol.json');write(gallery/row['group']/row['id']/'realvis.json',r)
 write(gallery/'completion.json',dict(complete=True,new_outputs=168,training=False))
 report.main()
 page=(gallery/'index.html').read_text(encoding='utf-8')
 page=page.replace('RealVisXL 与原 SDXL','RealVisXL 两组 LoRA').replace('主对照两边均不加载 LoRA。','主对照为同一 RealVisXL 上的原配方与改进配方 LoRA。').replace('此前 rank 4 仅作额外参考。','未微调的 RealVisXL 仅作额外参考。').replace('展开旧 LoRA 参考','展开未微调底模参考')
 (gallery/'index.html').write_text(page,encoding='utf-8')
 print('Completed168 trained-model outputs and84 full-photo comparisons',flush=True)

if __name__=='__main__':main()
