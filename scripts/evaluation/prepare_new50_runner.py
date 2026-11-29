from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/new_real50_own_A_20261103'
numbers=[1,3,4,8,9,11,12,16,18,22,24,27,28,30,31,34,35,36,38,40,43,45,48,49,50,54,55,56,60,61,63,65,66,70,71,73,74,75,78,80,84,85,86,89,90,92,93,94,96,98]
assert len(numbers)==50
ids={f'Q{i:03d}' for i in numbers}
candidates=json.loads((OUT/'candidates.json').read_text(encoding='utf-8'))
items=[r for r in candidates['items'] if r['review_id'] in ids]
assert len(items)==50
(OUT/'selection.json').write_text(json.dumps(dict(items=items,selection='All100 input thumbnails reviewed; excluded dense-scratched plate portraits, negative/cyanotype examples, and some near-clean redundant subject examples. New means absent from scanned evaluation metadata, not unseen in training.',severity='Mixture of low contrast/fading, local marks, and relatively intact controls; not 50 severe-damage cases.',manual_masks=False),ensure_ascii=False,indent=2),encoding='utf-8')
source=(ROOT/'scripts/evaluation/more200_own.py').read_text(encoding='utf-8-sig')
run=source.split('def run():',1)[1].split("if __name__=='__main__':",1)[0]
run=run.replace('200','50').replace("hist", "hist")
run=run.replace("原图筛查，排除此前350张及上一批未采用候选相同来源/文件并进行感知相似筛查；仍不能保证完全独立。全部自动选区，无人工补画、无训练。P编号沿用240张候选，因此不连续。", "从100张新候选中选出50张；已核对586份本地实验记录并做来源、文件指纹和感知相似筛查。全部自动选区，无人工补画、无训练。Q编号沿用候选编号；并非50张重度破损照片。")
runner='"""Same verified automatic pipeline as prior200, new50 selection only."""\nfrom scripts.evaluation.more200_own import *\nOUT=ROOT/"artifacts/evaluations/new_real50_own_A_20261103"\ndef run():'+run+'\nif __name__=="__main__":run()\n'
# Root import path is set before importing the established runner helpers.
runner='import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parents[2]))\n'+runner
(ROOT/'scripts/evaluation/run_new_real50_20261103.py').write_text(runner,encoding='utf-8')
print('Selected50; created runner using unchanged algorithm from prior200.')
