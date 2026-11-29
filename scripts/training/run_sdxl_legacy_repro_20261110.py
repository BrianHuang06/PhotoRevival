"""Reuse the verified full-epoch monitor with this run's separate frozen protocol."""
from pathlib import Path
import run_sdxl_r8_full_20261109 as monitor

if __name__ == '__main__':
    monitor.OUT = Path(__file__).resolve().parents[2] / 'artifacts/evaluations/sdxl_legacy_repro_20261110'
    monitor.main()
