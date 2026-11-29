"""Read-only compact progress for the ongoing fixed evaluation."""
from pathlib import Path
import json

p = Path(__file__).resolve().parents[2] / 'artifacts/evaluations/sdxl_r8_full_20261109'
state = json.loads((p / 'active_evaluation.json').read_text())
print('phase:', state['phase'])
for arm in ('base', 'lora'):
    records = []
    counts = {}
    for group in ('real', 'held', 'validation'):
        files = list((p / group).glob(f'*/{arm}.json'))
        counts[group] = len(files)
        records.extend(json.loads(f.read_text()) for f in files)
    if records:
        tiles = sum(r['tiles'] for r in records)
        seconds = sum(r['seconds'] for r in records)
        print(arm, counts, 'completed tiles:', tiles, '/2246', 'seconds/tile:', round(seconds/max(tiles,1), 2))
if state.get('log'):
    lines = Path(state['log']).read_text(encoding='utf-8').splitlines()
    print('\n'.join(lines[-2:]))
