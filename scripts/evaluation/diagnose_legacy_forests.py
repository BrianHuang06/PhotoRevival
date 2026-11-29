"""Post-hoc response sanity check; never changes the frozen comparison."""
from __future__ import annotations
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
import compare_legacy_scratch as exp
from photo_revival.paths import TEXTURES_DIR, DATASETS_DIR


def main():
    out = exp.OUT / "response_diagnostic.json"
    if out.exists():
        raise RuntimeError("Preserve previous diagnostic")
    cv2.setNumThreads(1)
    first, second, info = exp.load_forests()
    texture_root = TEXTURES_DIR / "Resource-Boy-Grunge-Textures"
    clean_root = DATASETS_DIR / "archive/03_Synthetic_Dataset/Train_GT_Clean"
    protocol = exp.read(exp.OUT / "protocol.json")
    references = [i for i in protocol["inputs"] if i["kind"] == "real"]
    params = dict(kind="post-hoc diagnostic prompted by empty old-forest masks, not a new quality benchmark",
                  texture_sampler="original v2 line-response sampler, requested 128 candidates",
                  clean_sampler="original v2 sampler, requested 128 candidates",
                  real_sampler="5x5 fixed equally spaced 32px patches per real image at working1024 and resized512",
                  thresholds_unchanged=True, sample_selection_uses_output_masks=False,
                  texture_root=str(texture_root), clean_root=str(clean_root),
                  code_sha256=exp.sha(__file__))
    exp.write(exp.OUT / "response_diagnostic_protocol.json", params)
    groups = {"texture_line_candidates": exp.v2.extract_scratch_patches_from_textures(str(texture_root), num_patches=128)}
    if clean_root.is_dir():
        groups["legacy_clean_candidates"] = exp.v2.extract_normal_patches_from_clean(str(clean_root), num_patches=128)
    for item in references:
        gray = cv2.cvtColor(np.asarray(Image.open(exp.OUT / item["input_path"]).convert("RGB")), cv2.COLOR_RGB2GRAY)
        for size in (1024, 512):
            scale = min(1, size/max(gray.shape))
            working = cv2.resize(gray, (round(gray.shape[1]*scale), round(gray.shape[0]*scale)), interpolation=cv2.INTER_AREA) if scale < 1 else gray
            coords = [(int(y), int(x)) for y in np.linspace(0, working.shape[0]-32, 5).round() for x in np.linspace(0, working.shape[1]-32, 5).round()]
            groups[f"{item['sample_id']}_{size}"] = [working[y:y+32, x:x+32] for y, x in coords]
    results = {}
    for name, patches in groups.items():
        if not patches:
            results[name] = dict(patches=0)
            continue
        start = time.perf_counter()
        results[name] = dict(patches=len(patches), models={})
        for mode, extractor, detector, threshold in (("rf_v1", first.trainer.feature_extractor, first.trainer, .5), ("rf_v2", second.extractor, second, .3)):
            raw = np.array([extractor.extract(p) for p in patches])
            values = (raw-detector.scaler_mean)/detector.scaler_std
            assert np.isfinite(values).all()
            response = detector.classifier.predict_proba(values)[:, 1]
            results[name]["models"][mode] = dict(min=float(response.min()), max=float(response.max()), mean=float(response.mean()),
                fraction_above_default=float(np.mean(response > threshold)), percentiles=np.percentile(response, [5, 25, 50, 75, 95]).tolist())
        results[name]["seconds"] = time.perf_counter()-start
        print(name, results[name], flush=True)
    exp.write(out, dict(protocol=params, runtime=info, groups=results,
                       caveat="Texture/clean candidates are heuristic labels; patch responses are not real scratch precision/recall. Resized512 patches have different fields of view; this is not a controlled scale quality comparison."))


if __name__ == "__main__":
    main()
