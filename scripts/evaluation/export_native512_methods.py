"""Export only a preselected candidate that passed independent confirmation."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.training import compare_native512_methods as exp


def main():
    import numpy as np
    import torch
    from photo_revival.native_method_scratch_detection import NativeMethod512ScratchDetector
    p = exp.check(inputs=True)
    s, summary = exp.read(exp.OUT / "selection.json"), exp.read(exp.OUT / "summary.json")
    audit = exp.read(exp.OUT / "confirmation/verification.json")
    exp.require(audit["status"] == "passed" and audit["summary_sha256"] == exp.sha(exp.OUT / "summary.json"), "Unverified final result")
    exp.require(summary["accepted"] and summary["selected_arm"] == s["selected_arm"], "No confirmed preselected candidate")
    arm = s["selected_arm"]
    runtime = exp.read(exp.OUT / arm / "runtime.json")
    implementation = ROOT / "src/photo_revival/native_method_scratch_detection.py"
    files = [implementation, Path(__file__), exp.OUT / "protocol.json", exp.OUT / "selection.json",
             exp.OUT / "summary.json", exp.OUT / "confirmation/verification.json", exp.OUT / arm / "runtime.json"]
    config = dict(status="confirmed_research_candidate", native_size=512, arm=arm,
                  threshold=s["arms"][arm]["threshold"], checkpoint_path=exp.rel(exp.OUT / arm / "final.pt"),
                  checkpoint_sha256=runtime["checkpoint_sha256"], protocol_sha256=exp.sha(exp.OUT / "protocol.json"),
                  selection_path=exp.rel(exp.OUT / "selection.json"), summary_path=exp.rel(exp.OUT / "summary.json"),
                  versions=p["extra_versions"], confirmation_gate_passed=True, production_default_changed=False,
                  bindings={**p["dependencies"], **{exp.rel(f): exp.sha(f) for f in files}},
                  limitations=p["limitations"] + ["Only native512 uint8 inputs; arbitrary-size inference is not validated."])
    config_path = exp.OUT / "selected_detector.json"
    exp.require(not config_path.exists(), "Preserve existing export")
    exp.write(config_path, config)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    detector = NativeMethod512ScratchDetector(config_path)
    sources = set(p["visual_sources"])
    rows = [r for r in p["confirmation"] if r["source_id"] in sources]
    exp.require(len(rows) == 18, "Expected fixed six-source replay")
    cache = {(r["id"], r["arm"]): r for r in exp.read(exp.OUT / "confirmation/response_manifest.json")}
    outputs = {(r["id"], r["method"]): r for r in exp.read(exp.OUT / "confirmation/prediction_records.json")}
    checked = []
    for index, row in enumerate(rows, 1):
        result = detector.detect_with_details(exp.old.native(ROOT / row["degraded_path"], rgb=True))
        expected = np.load(ROOT / cache[(row["id"], arm)]["response_path"], allow_pickle=False)
        exp.require(np.array_equal(result.score, expected), "Reusable response differs")
        exp.require(np.array_equal(result.mask, exp.old.native(ROOT / outputs[(row["id"], arm)]["mask_path"])), "Reusable mask differs")
        checked.append(row["id"])
        if index % 3 == 0:
            print(json.dumps(dict(replayed=index, total=18)), flush=True)
    invalid = [np.zeros((256, 256, 3), np.uint8), np.zeros((512, 512, 3), np.float32),
               np.zeros((512, 512, 2), np.uint8)]
    for image in invalid:
        try:
            detector.detect(image)
        except ValueError:
            continue
        raise RuntimeError("Unsupported input accepted")
    exp.write(exp.OUT / "implementation_parity.json", dict(
        status="passed", checked_pairs=checked, score_maps_bitwise_equal=True, masks_bitwise_equal=True,
        unsupported_size_dtype_channels_rejected=True, configuration_sha256=exp.sha(config_path),
        implementation_sha256=exp.sha(implementation), production_default_changed=False))
    print(json.dumps(dict(status="passed", arm=arm, threshold=config["threshold"], checked_pairs=len(checked))), flush=True)


if __name__ == "__main__":
    main()
