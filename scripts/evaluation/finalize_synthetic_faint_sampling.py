"""Record reviewed synthetic results, retain branches, and update next-step notes."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.training import refine_synthetic_faint_sampling as exp


def main():
    p = exp.check(); out = exp.OUT
    assert exp.read(out / "verification.json")["status"] == "passed"
    assert exp.read(out / "selection_verification.json")["status"] == "passed"
    observations = exp.read(out / "observations.json")
    assert observations["visual_review"]["predefined_native_boards"] == 12
    data = exp.read(out / "confirmation.json"); arms = data["arms"]
    probe = exp.read(out / "supplementary_probe.json")["arms"]
    fixed = exp.read(out / "supplementary_probe_fixed039.json")
    assert fixed["status"] == "passed"
    body = (out / "index.html").read_text(encoding="utf-8")
    if 'id="final-assessment"' not in body:
        findings = '''<section id="final-assessment"><h2>本轮判断</h2><p>增加细弱采样使细弱来源召回从常规续训的64.76%升至65.97%，54个来源均提高；统一0.39阈值仍提高约1.13个百分点。但普通短亮痕来源召回下降约2.14个百分点，全部短碎召回略降，非注入区域修复误差略增。短碎精确率仍未达到90%。</p><p>两组新权重保留为研究候选。补充绘制样式的完整修复结果没有超过原基线；下一轮继续保留原始像素基线作共同起点和跨样式参照。</p><p>下一步优先保留普通短线和断续样本配额，检验将部分容易长线预算用于细弱样本；先确认生成器实际类型，保留弱长线，继续用补充样式检查退步。</p></section>'''
        body = body.replace('<section><h2>54个历史确认来源', findings + '<section><h2>54个历史确认来源', 1)
        table = "".join(f'<tr><td>{a}</td><td>{v["metrics"]["source_macro_recall"]:.2%}</td><td>{v["metrics"]["precision"]:.2%}</td></tr>' for a, v in fixed["arms"].items())
        body = body.replace('</html>', f'''<section><h2>补充样式 · 统一0.39阈值</h2><p>确认后在预先规定的0.39档补充描述，不选择新阈值或权重。补强组相对原基线的召回约增0.50个百分点，精确率下降约5.60个百分点。更换工作点不能单独解释全部变化。</p><table><tr><th>方法</th><th>来源召回</th><th>精确率</th></tr>{table}</table><p><a href="supplementary_probe_fixed039.json">补充数据与核验</a> · <a href="observations.json">逐图观察及判断</a> · <a href="protocol_addendum.json">继承忽略区的措辞说明</a></p></section></html>''')
        (out / "index.html").write_text(body, encoding="utf-8")
    resources = re.findall(r'(?:src|href)="([^"#]+)"', body)
    assert all((out / path).exists() for path in resources)
    exp.write(out / "completion.json", {"status": "completed", "verification": "passed", "resources": len(resources),
        "html_sha256": exp.sha(out / "index.html"), "observations_sha256": exp.sha(out / "observations.json"),
        "finalizer_sha256": exp.sha(__file__), "browser_render_tested": False, "product_default_changed": False})
    exp.write(out / "status.json", {"status": "completed", "verification": "passed", "visual_review_pending": False,
        "report_resources": len(resources), "product_default_changed": False})
    record_path = ROOT / "docs/scratch_detector_iteration.json"
    state = exp.read(record_path)
    current = state["current_iteration_candidate"]
    if "real_supervision" in current["id"]:
        state["retained_real_iteration_candidate"] = current
        state["deferred_real_annotation_iteration"]["initialization"] = current["checkpoint"]
        state["deferred_real_annotation_iteration"]["frozen_reference"] = current["checkpoint"]
    baseline_config = exp.base.OUT / "original512_research_detector.json"
    state["current_iteration_candidate"] = {"id": "segformer_original_pixel_crops_original512_20261024", "status": "retained_synthetic_baseline_and_common_start",
        "use_as_next_training_start": True, "checkpoint": str(Path(p["initialization"]["path"]).relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": p["initialization"]["sha256"], "detector_config": str(baseline_config.relative_to(ROOT)).replace("\\", "/"),
        "detector_config_sha256": exp.sha(baseline_config), "reported_threshold": .39,
        "report": "artifacts/evaluations/segformer_original_pixel_crops_20261024/index.html",
        "reason": "用户暂缓真实标注，转回合成方向；新增两分支保留局部收益，但补充绘制样式尚未超过此基线。"}
    for arm in exp.ARMS[1:]:
        identifier = f"segformer_synthetic_faint_sampling_{arm}_20261025"
        if any(v["id"] == identifier for v in state["retained_additional_candidates"]):
            continue
        result = arms[arm]
        state["retained_additional_candidates"].append({"id": identifier, "status": "retained_partial_improvement", "use_as_next_main_training_start": False,
            "checkpoint": f"artifacts/evaluations/{out.name}/{arm}/endpoint.pt", "checkpoint_sha256": result["checkpoint_sha256"],
            "detector_config": f"artifacts/evaluations/{out.name}/{arm}_research_detector.json", "detector_config_sha256": exp.sha(out / f"{arm}_research_detector.json"),
            "report": f"artifacts/evaluations/{out.name}/index.html", "reported_threshold": result["threshold"],
            "faint_source_macro_recall": result["faint"]["source_macro_recall"], "fragment_source_macro_recall": result["metrics"]["fragments"]["source_macro_recall"],
            "fragment_precision": result["metrics"]["fragments"]["rates"]["precision"], "Telea": result["repairs"]["all"],
            "supplementary_probe_recall": probe[arm]["metrics"]["source_macro_recall"],
            "reason": "保留原有合成分布上的改善；C细弱检出高于B但普通短线退步，两组在补充绘制样式上均未形成完整收益。"})
    identifier = out.name
    old = state.get("last_completed_iteration")
    if old and old["id"] != identifier and not any(v["id"] == old["id"] for v in state["iteration_history"]):
        state["iteration_history"].append(old)
    state["last_completed_iteration"] = {"id": identifier, "status": "completed", "verification": "passed", "report": f"artifacts/evaluations/{identifier}/index.html",
        "diagnosis_report": f"artifacts/evaluations/{exp.diagnosis.OUT.name}/index.html", "new_real_annotations": 0,
        "both_new_weights_retained": True, "decision": observations["decision"]}
    state["next_iteration"] = {"status": "planned_not_started", "track": "synthetic_supervision_without_new_real_annotations",
        "initialization": state["current_iteration_candidate"]["checkpoint"], "initialization_sha256": p["initialization"]["sha256"],
        "frozen_reference": state["current_iteration_candidate"]["detector_config"], "requires_new_real_annotations": False,
        "use_real_sparse_positive_finetuning": False, "training_started": False,
        "existing_ignore_regions": "沿用已有冻结忽略区，不新增真实标注。",
        "priority": ["保留普通短线和断续样本配额，比较从部分容易长线任务调配细弱训练预算；先核查实际生成类型，保留弱长线。",
                     "同一起点、训练预算、模型和损失；除原有合成确认外，继续核查跨绘制样式的精确率与Telea误改。",
                     "局部收益保留为候选，单种子小幅变化先作研究证据；历史54来源不称新盲测。"],
        "source_separation": "继续571训练、12开发、54历史确认来源隔离，阈值仅在开发集选择。",
        "ground_truth_scope": "只对新增可见注入有精确真值；原有底图破损仍未完整标注。"}
    state["updated"] = "2026-10-25"; exp.write(record_path, state)
    doc = ROOT / "docs/scratch_detection.md"
    text = doc.read_text(encoding="utf-8")
    heading = "## 2026-10-25：细弱采样对照结果与保留决策"
    if heading not in text:
        text += f'''

{heading}

上述B/C均完成4轮2284次更新，耗时182.52/173.75秒，参数各3,449,569，峰值预留显存0.555GiB；编码器有更新、BN固定、无跳过更新。固定末轮后，仅在12个开发来源选择A/B/C工作点0.39/0.53/0.52，三组开发约束均合格；选择规则与文件哈希独立复算通过，再冻结评价脚本后评分54个历史确认来源的702张输入。此实验无新增真实标注、无真实稀疏正样本微调，但沿用原有冻结忽略区；措辞说明保存在 `protocol_addendum.json`。

| 方法 | 细弱短碎来源召回 | 全部短碎来源召回 | 短碎精确率 | 长线来源召回 | Telea整图MSE | 非注入区MSE |
|---|---:|---:|---:|---:|---:|---:|
| A 原始像素基线 | 63.51% | 83.25% | 86.52% | 98.70% | 1.184594 | 0.288652 |
| B 常规继续训练 | 64.76% | 84.07% | 87.45% | 98.76% | 1.174489 | 0.279630 |
| C 增加细弱采样 | 65.97% | 83.86% | 87.35% | 98.81% | 1.173224 | 0.280022 |

C相对B细弱来源召回提高1.213个百分点，54/54来源提高；统一0.39阈值下，B/C细弱召回66.19%/67.32%，仍提高约1.13个百分点，说明差异不完全来自工作点。与此同时，C普通短亮痕来源召回93.12%→90.98%，全部短碎召回下降0.209个百分点，非注入区MSE略增约0.14%。C相对A有多项收益，但短碎精确率仍未到90%；不能用局部召回提升称全面升级。单种子和固定四轮不证明差异跨种子稳定。

补充216个未训练的RGB增减9/18绘制组合，在同54背景上检查连续/断续及亮暗线；未用于选择阈值或权重。各自冻结工作点下，A/B/C来源召回61.90%/59.20%/59.90%，精确率68.73%/68.06%/66.50%，整图MSE0.58744/0.61807/0.62456，非注入区MSE0.26809/0.27723/0.28524。确认后另在预先规定的0.39档做描述性计数，A/B/C召回61.90%/61.94%/62.41%，精确率68.73%/64.72%/63.14%；不添加新阈值或修复档。这表明采样收益尚未延伸为跨绘制方式的完整改善，不能仅归因于工作点。

独立核验通过4568次实际训练任务重建，272个替换位置及2012个未改位置一致性，702个确认输入真值核对，2106次自动掩码/Telea结果回放，648次补充样式回放；A的702份原响应与历史原始像素基线逐像素相同。三个研究适配器与保存响应相同、CPU核查通过，所有修复掩膜外像素保持。首个确认来源的12类预定原像素局部已逐张查看，观察和报告资源记录保存在本轮目录；未做浏览器渲染测试。

B权重SHA `857a0d112a7e4b03e9d349bf4d7b39d55c34203fe25bceae11bb7076c6c0ef00`、C权重SHA `9cd1b64d8e854c5a9a2f4ef90b8f3a82a78faeca80df678164c2867c00e0879a`及研究配置全部保留。原始像素基线保留为共同起点和跨绘制方式参照，产品默认不变。下一轮优先检验保留普通短线/断续配额、将部分容易长线预算调给细弱样本；这是待验证方向，尚未启动。入口 `artifacts/evaluations/{identifier}/index.html`。
'''
        doc.write_text(text, encoding="utf-8")
    print("Finalized reviewed reports, retained both candidates, updated synthetic-only plan", flush=True)


if __name__ == "__main__":
    main()
