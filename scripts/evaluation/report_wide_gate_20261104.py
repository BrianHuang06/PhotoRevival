"""Render the follow-up with the same evidence tables and full-photo gallery."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from photo_revival.wide_gate_research import OUT
import scripts.evaluation.report_wide_repair_20261104 as R
if __name__=='__main__':
    R.OUT=OUT;R.main()
