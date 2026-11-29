"""Download the pinned official NVIDIA MiT-B0 encoder into the workspace."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models/weights/segformer_mit_b0_imagenet"
REPO = "nvidia/mit-b0"
REVISION = "80983a413c30d36a39c20203974ae7807835e2b4"
WEIGHT_SHA = "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc"
WEIGHT_SIZE = 14380029


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ("config.json", "preprocessor_config.json", "pytorch_model.bin", "README.md"):
        path = OUT / name
        if not path.exists():
            response = requests.get(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}",
                                    stream=True, timeout=(30, 180))
            response.raise_for_status()
            partial = path.with_suffix(path.suffix + ".part")
            with partial.open("wb") as stream:
                for block in response.iter_content(1024 * 1024):
                    if block:
                        stream.write(block)
            partial.replace(path)
        if name == "pytorch_model.bin":
            assert path.stat().st_size == WEIGHT_SIZE and sha(path) == WEIGHT_SHA
        hashes[name] = sha(path)
        print(name, path.stat().st_size, flush=True)
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    assert config["hidden_sizes"] == [32, 64, 160, 256] and config["depths"] == [2, 2, 2, 2]
    provenance = {"repo": REPO, "revision": REVISION,
                  "source": f"https://huggingface.co/{REPO}/tree/{REVISION}",
                  "remote_lfs_sha256": WEIGHT_SHA, "files_sha256": hashes,
                  "scope": "ImageNet encoder; new scratch segmentation head is trained locally"}
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Pinned encoder verified.", flush=True)


if __name__ == "__main__":
    main()
