from pathlib import Path
import sys,os,argparse,json
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME='D:/PhotoRevivalData/cache/huggingface',TORCH_HOME='D:/PhotoRevivalData/cache/torch')
from evaluate_sdxl_legacy_repro_20261110 import read,write,sha
from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig,preflight
OUT=ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('arm',choices=['control','improved']);args=ap.parse_args()
 protocol=read(OUT/'protocol.json');assert sha(OUT/'train_rows.json')==protocol['training_rows_sha256']
 assert sha(OUT/f'{args.arm}_config.json')==protocol['configs'][args.arm]
 config=DiffusionLoRAConfig.from_json(OUT/f'{args.arm}_config.json')
 report=preflight(config);assert not report['blockers'],report['blockers']
 rows=read(OUT/'train_rows.json')
 for r in rows:
  for k,v in r['hashes'].items():assert sha(r[k])==v
 config.recipe_arm=args.arm;config.recipe_rows={r['id']:r for r in rows}
 dest=Path(config.output_dir)
 assert not dest.exists() or not any(dest.iterdir()),'Never overwrite a training run'
 from realvis_recipe_support_20261110 import install_copy
 copy=OUT/'frozen_recipe_trainer.py'
 assert copy.is_file(),'Freeze trainer before training'
 import importlib.util
 spec=importlib.util.spec_from_file_location('frozen_recipe_trainer',copy);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 from photo_revival.training.common import set_seed
 set_seed(config.seed)
 train=[(Path(r['input']),Path(r['target']),Path(r['damage']),r['id']) for r in rows]
 module.train_lora(train,[],config)
 summary=read(dest/'training_summary.json')
 assert summary['optimizer_steps']==571 and summary['train_samples']==2284 and summary['precision']=='bf16'
 write(OUT/f'{args.arm}_completion.json',dict(summary=summary,adapter_sha256=sha(dest/'final/adapter_model.safetensors')))

if __name__=='__main__':main()
