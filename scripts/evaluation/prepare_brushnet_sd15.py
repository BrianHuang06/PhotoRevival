"""Fetch a pinned, minimal set of public BrushNet baseline assets into this project."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import io
import zipfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/brushnet_sd15_baseline_20261005"
SD_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
BRUSH_REPO = "krnl/brushnet"
VENDOR = ROOT / "third_party/brushnet_official"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "PhotoRevival-baseline-audit/1.0"})
    with urllib.request.urlopen(request, timeout=60) as r:
        return r.read()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def inventory():
    import psutil
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"environment": {x: importlib.metadata.version(x) for x in
            ("torch", "diffusers", "transformers", "accelerate", "huggingface-hub", "peft")},
            "python": sys.version, "ram_available_gib": psutil.virtual_memory().available / 2**30,
            "disk_free_gib": shutil.disk_usage(ROOT).free / 2**30}
    queries = {
        "sd15": f"https://huggingface.co/api/models/{SD_REPO}?blobs=true",
        "brushnet_mirror": f"https://huggingface.co/api/models/{BRUSH_REPO}?blobs=true",
        "official_space": "https://huggingface.co/api/spaces/TencentARC/BrushNet/tree/main?recursive=true&expand=false",
        "brushnet_commit": "https://api.github.com/repos/TencentARC/BrushNet/commits/main",
    }
    for key, url in queries.items():
        try:
            data[key] = json.loads(get(url))
        except Exception as e:
            data[key] = {"error": repr(e)}
    commit = data["brushnet_commit"].get("sha")
    if commit:
        data["code_tree"] = json.loads(get(f"https://api.github.com/repos/TencentARC/BrushNet/git/trees/{commit}?recursive=1"))
    write(OUT / "asset_inventory.json", data)
    print(json.dumps({k: v for k,v in data.items() if k in ("environment", "python", "ram_available_gib", "disk_free_gib")}, indent=2), flush=True)
    for key in ("sd15", "brushnet_mirror"):
        item = data[key]
        print(key, "revision", item.get("sha"), "error", item.get("error"), flush=True)
        for f in item.get("siblings", []):
            name=f["rfilename"]
            if (key == "sd15" and (name.endswith(".json") or "fp16.safetensors" in name or name.startswith("tokenizer/"))) or name.startswith("random_mask_brushnet_ckpt/"):
                print(name, f.get("size"), f.get("lfs",{}).get("sha256"), flush=True)
    tree=data.get("code_tree",{}).get("tree",[])
    print("code", commit, "total_bytes", sum(f.get("size",0) for f in tree), "source_bytes", sum(f.get("size",0) for f in tree if f["path"].startswith("src/diffusers/")), flush=True)
    print("official_space", json.dumps(data["official_space"])[:7000], flush=True)


def fetch_code():
    data=read(OUT/"asset_inventory.json"); revision=data["brushnet_commit"]["sha"]
    url=f"https://codeload.github.com/TencentARC/BrushNet/zip/{revision}"
    archive=get(url)
    expected={f["path"]:f for f in data["code_tree"]["tree"] if f["type"]=="blob"}
    saved={}
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for info in z.infolist():
            rel="/".join(info.filename.split("/")[1:])
            if info.is_dir() or not (rel.startswith("src/diffusers/") or rel in
                    {"LICENSE","README.md","setup.py","examples/brushnet/test_brushnet.py","examples/brushnet/evaluate_brushnet.py"}):
                continue
            target=(VENDOR/rel).resolve()
            assert target.is_relative_to(VENDOR.resolve())
            content=z.read(info)
            git_sha=hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()
            assert git_sha==expected[rel]["sha"]
            if target.exists():
                assert target.read_bytes()==content, f"Existing vendor source differs: {rel}"
            else:
                target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(content)
            saved[rel]=hashlib.sha256(content).hexdigest()
    write(OUT/"vendor_manifest.json",dict(repository="TencentARC/BrushNet",revision=revision,
          source_url=url,archive_bytes=len(archive),files=saved,source_bytes=sum((VENDOR/r).stat().st_size for r in saved)))
    print(json.dumps({"vendor_files":len(saved),"archive_bytes":len(archive),"revision":revision}),flush=True)


def download_file(repo, revision, item, target):
    size=item["size"]; expected=item.get("lfs",{}).get("sha256")
    if target.exists():
        assert target.stat().st_size==size
        if expected: assert sha(target)==expected
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    part=target.with_suffix(target.suffix+".part")
    url=f'https://huggingface.co/{repo}/resolve/{revision}/{item["rfilename"]}'
    offset=part.stat().st_size if part.exists() else 0
    headers={"User-Agent":"PhotoRevival-baseline-audit/1.0"}
    if offset: headers["Range"]=f"bytes={offset}-"
    request=urllib.request.Request(url,headers=headers)
    started=time.monotonic(); last=0.
    with urllib.request.urlopen(request,timeout=90) as response:
        if offset and response.status!=206:
            raise RuntimeError("Server did not honor resume; preserving partial file for investigation")
        with part.open("ab" if offset else "wb") as dest:
            downloaded=offset
            while True:
                chunk=response.read(4*1024**2)
                if not chunk: break
                dest.write(chunk); downloaded+=len(chunk)
                assert downloaded<=size
                if time.monotonic()-last>15:
                    state=dict(file=item["rfilename"],downloaded=downloaded,expected=size,
                               elapsed_seconds=time.monotonic()-started)
                    write(OUT/"download_progress.json",state)
                    print(json.dumps(state),flush=True); last=time.monotonic()
    assert part.stat().st_size==size, "Incomplete download retained as .part"
    if expected: assert sha(part)==expected, "Downloaded weight SHA256 mismatch"
    part.replace(target)


def fetch_models():
    data=read(OUT/"asset_inventory.json")
    selected=[]
    for key,repo,folder in (("sd15",SD_REPO,ROOT/"models/base/sd15_official_fp16"),
                            ("brushnet_mirror",BRUSH_REPO,ROOT/"models/base/brushnet_random_mask")):
        entry=data[key]
        for item in entry["siblings"]:
            name=item["rfilename"]
            if key=="sd15":
                include=(name=="model_index.json" or name.startswith("tokenizer/") or
                         any(name==f"{part}/{config}" for part,config in
                         (("unet","config.json"),("vae","config.json"),("text_encoder","config.json"),
                          ("scheduler","scheduler_config.json"),("safety_checker","config.json"),
                          ("feature_extractor","preprocessor_config.json"))) or name.endswith(".fp16.safetensors"))
                rel=name
            else:
                include=name in {"random_mask_brushnet_ckpt/config.json","random_mask_brushnet_ckpt/diffusion_pytorch_model.safetensors"}
                rel=name.split("/")[-1]
            if include: selected.append((repo,entry["sha"],item,folder/rel))
    total=sum(item["size"] for _,_,item,_ in selected)
    assert total<5.3e9 and shutil.disk_usage(ROOT).free>total+8*2**30
    print(json.dumps({"planned_model_bytes":total,"files":len(selected)}),flush=True)
    manifest=[]
    for repo,revision,item,path in selected:
        download_file(repo,revision,item,path)
        manifest.append(dict(repo=repo,revision=revision,remote_path=item["rfilename"],
            path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=sha(path),
            lfs_sha256=item.get("lfs",{}).get("sha256")))
        write(OUT/"model_manifest_partial.json",manifest)
        print("Verified",path.relative_to(ROOT).as_posix(),flush=True)
    write(OUT/"model_manifest.json",dict(files=manifest,total_bytes=total,
         provenance_note="SD1.5 public repository; BrushNet random-mask checkpoint from public krnl mirror, hash bb94edf13c2284098a5cac01280d810abba53cf4e5f0d795ddc65ff36f0754e6 also published by jimmywong mirror. Not claimed independently verified against author Google Drive."))


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("action", choices=["inventory","fetch_code","fetch_models"])
    args=p.parse_args()
    globals()[args.action]()
