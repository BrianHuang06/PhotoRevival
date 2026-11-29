"""Research mainline: explicit offline preflight, then SDXL + LoRA BF16 training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig, preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preflight", action="store_true", help="Check local assets; do not train or download")
    actions.add_argument("--train", action="store_true", help="Validate data and train the specified new run")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--supervision-protocol", type=Path, help="Frozen role-aware supervision experiment")
    parser.add_argument("--arm", choices=("automatic", "mixed"))
    args = parser.parse_args()
    config = DiffusionLoRAConfig.from_json(args.config)
    from photo_revival.training.method_lock import check_method_lock
    method_identity = check_method_lock(config)
    report = preflight(config)
    report.update(method_identity)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["blockers"]:
        return 2
    if args.preflight:
        return 0
    if args.supervision_protocol:
        if not args.arm:
            parser.error("--supervision-protocol requires --arm")
        from photo_revival.training.supervision_lora_trainer import train_supervision
        train_supervision(config, args.supervision_protocol, args.arm)
        return 0
    if args.arm:
        parser.error("--arm requires --supervision-protocol")
    output = Path(config.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory; no experiment may be overwritten")
    from train_lora import prepare_manifest_splits
    from photo_revival.training.common import set_seed
    from photo_revival.training.diffusion_lora_trainer import train_lora
    set_seed(config.seed)
    train, validation, splits = prepare_manifest_splits(config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "split_sample_ids.json").write_text(json.dumps(
        {key: [row.sample_id for row in rows] for key, rows in splits.items()}, indent=2), encoding="utf-8")
    train_lora(train, validation, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
