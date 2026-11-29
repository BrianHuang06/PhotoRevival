"""Track reviewed board hashes; marking is a separate action after actual image inspection."""
import sys,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import preview_real_red_fusion_20261118_v2 as v
OUT=v.OUT;ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','mark']);args=ap.parse_args()
seen=v.read(OUT/'reviewed_repair_boards.json')
if args.stage=='prepare':
    records=v.read(OUT/('repair_visual_selection.json' if (OUT/'repair_visual_selection.json').exists() else 'repair_visual_ready.json'))
    pending=[r for r in records if seen.get(r['id'])!=r['sha256']]
    v.write(OUT/'pending_repair_boards.json',pending);v.pages(pending,'pending_repair_review')
    print('PENDING',len(pending),[r['id'] for r in pending],flush=True)
else:
    pending=v.read(OUT/'pending_repair_boards.json')
    for r in pending:assert v.sha(r['path'])==r['sha256'];seen[r['id']]=r['sha256']
    v.write(OUT/'reviewed_repair_boards.json',seen);print('RECORDED_REVIEW',len(pending),flush=True)
