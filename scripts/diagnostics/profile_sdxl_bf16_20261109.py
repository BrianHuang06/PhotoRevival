"""Run real SDXL LoRA training while recording device-wide nvidia-smi samples."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--record-dir", type=Path, required=True)
    args = parser.parse_args()
    record = args.record_dir.resolve()
    record.mkdir(parents=True, exist_ok=True)
    if (record / "execution.json").exists():
        raise FileExistsError("Use a new profile record directory")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    env = os.environ.copy()
    env.update(HF_HOME="D:/PhotoRevivalData/cache/huggingface",
               HF_HUB_CACHE="D:/PhotoRevivalData/cache/huggingface/hub",
               TORCH_HOME="D:/PhotoRevivalData/cache/torch",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1")
    command = [sys.executable, "-X", "utf8", "scripts/training/train_diffusion_lora.py",
               "--config", str(args.config.resolve()), "--train"]
    evidence = {"config": config, "config_sha256": sha(args.config),
                "started_at": datetime.datetime.now().astimezone().isoformat(),
                "trainer_sha256": sha(ROOT / "src/photo_revival/training/diffusion_lora_trainer.py"),
                "command": command,
                "scope": "Complete pretrained SDXL, train LoRA only; bounded VRAM/execution check, not quality training"}
    (record / "protocol.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    started = time.monotonic()
    samples, last_print = [], 0
    with (record / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print(f"Training PID {process.pid}; log: {record / 'console.log'}", flush=True)
        with (record / "device_memory.jsonl").open("w", encoding="utf-8") as telemetry:
            while process.poll() is None:
                try:
                    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                    if result.returncode == 0:
                        used, total, utilization = map(float, result.stdout.strip().splitlines()[0].split(','))
                        row = {"elapsed_seconds": time.monotonic() - started, "device_used_MiB": used,
                               "device_total_MiB": total, "gpu_utilization_pct": utilization}
                        samples.append(row)
                        telemetry.write(json.dumps(row) + "\n")
                        telemetry.flush()
                        if time.monotonic() - last_print > 25:
                            print(f"Elapsed {row['elapsed_seconds']:.0f}s, device VRAM {used:.0f}/{total:.0f} MiB", flush=True)
                            last_print = time.monotonic()
                except (subprocess.TimeoutExpired, ValueError):
                    pass
                time.sleep(0.5)
    output = Path(config["output_dir"])
    summary = output / "training_summary.json"
    evidence.update(returncode=process.returncode, elapsed_seconds=time.monotonic() - started,
                    device_sample_count=len(samples),
                    peak_device_used_MiB=max((s["device_used_MiB"] for s in samples), default=None),
                    device_scope="Whole GPU sampled during data/loading/training/save; includes other apps, may miss short peaks",
                    training_summary=json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None)
    (record / "execution.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps({"returncode": process.returncode, "elapsed_seconds": evidence["elapsed_seconds"],
                      "summary_present": summary.exists(), "peak_device_used_MiB": evidence["peak_device_used_MiB"]}), flush=True)
    return 0 if process.returncode == 0 and summary.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
