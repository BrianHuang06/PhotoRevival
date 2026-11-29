"""Record a completed research decision without starting any experiment."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/research/scratch_detector_methods_20261025"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan = read(OUT / "experiment_plan.json")
    evidence = read(OUT / "local_evidence.json")
    review = read(OUT / "research_review.json")
    assert len(review["papers"]) == 10 and len(plan["candidates"]) == 2
    assert not plan["training_started"] and not evidence["training_started"]
    assert plan["budget"]["runs"] * plan["budget"]["updates_per_run"] == 20556
    assert len(evidence["numeric_preflight"]["cases"]) == 8
    assert all(r["status"] == "passed" for r in evidence["numeric_preflight"]["cases"])
    assert evidence["model_sha256"] == plan["initialization_sha256"]
    app = OUT / "report/src/data.json"
    snapshot = read(OUT / "reviewed_snapshot.json")
    snapshot["id"] = read(app)["id"]
    snapshot["buildStatus"] = "complete"
    write(app, snapshot)

    content = OUT / "report/src/content/report/ResearchContent.jsx"
    text = content.read_text(encoding="utf-8")
    text = text.replace('id="report-summary" title="本轮选定两个能独立检验的方案" queries={["literature", "experiment"]}',
                        'id="report-summary" title="本轮选定两个能独立检验的方案" queries={["literature", "candidates", "protocol"]}')
    text = text.replace('id="candidate-a" title="方案A：保住类别配额，改变合成外观" queries={["literature", "experiment"]}',
                        'id="candidate-a" title="方案A：保住类别配额，改变合成外观" queries={["literature", "candidates"]} sourceOverrides={{literature:papers.filter(p=>p.id==="scrs"), candidates:reviewedRows("candidates").filter(c=>c.id==="multi_renderer")}}')
    text = text.replace('id="candidate-b" title="方案B：用已有合成标签约束细线边界" queries={["literature", "feasibility", "experiment"]}',
                        'id="candidate-b" title="方案B：用已有合成标签约束细线边界" queries={["literature", "feasibility", "candidates"]} sourceOverrides={{literature:papers.filter(p=>p.id==="boundary"), candidates:reviewedRows("candidates").filter(c=>c.id==="local_distance")}}')
    text = text.replace('queries={["experiment"]}', 'queries={["experiment", "protocol"]}')
    text = text.replace('id="implementation-details" title="实施顺序与可复查细节" queryId="experiment" sourceRows={arms}',
                        'id="implementation-details" title="实施顺序与可复查细节" queryId="protocol" sourceRows={reviewedRows("protocol")}')
    text = text.replace('合成支持区3像素内', '合成支持区的7×7邻域内（切比雪夫半径3）')
    text = text.replace('既有确认集边界外3像素带', '既有确认集边界外7×7邻域')
    text = text.replace('{field:"case",label:"情形"}', '{field:"case",label:"情形",renderCell:v=>({one_pixel:"单像素细线",three_pixel:"三像素宽线",broken:"断续线",diagonal:"斜线",ignore:"部分忽略",empty:"空标签",all_ignored:"全部忽略",control:"控制底图"}[v]||v)}')
    content.write_text(text, encoding="utf-8")

    state_path = ROOT / "docs/scratch_detector_iteration.json"
    state = read(state_path)
    backup = OUT / "iteration_before_research.json"
    if not backup.exists():
        backup.write_bytes(state_path.read_bytes())
    previous = read(backup)
    state["last_completed_research"] = {"id": "scratch_detector_methods_20261025", "date": "2026-10-25",
        "status": "complete", "review": str((OUT / "research_review.json").relative_to(ROOT)),
        "experiment_plan": str((OUT / "experiment_plan.json").relative_to(ROOT)),
        "report": str((OUT / "report/.data-app-offline/exports/research-report.html").relative_to(ROOT)),
        "selected_candidates": review["selected"], "papers_or_projects_reviewed": 10,
        "numeric_checks_passed": 8, "training_started": False,
        "superseded_next_iteration": previous["next_iteration"]}
    next_plan = dict(state["next_iteration"])
    next_plan.update({"status": "planned_not_started", "training_started": False,
        "plan": str((OUT / "experiment_plan.json").relative_to(ROOT)),
        "requires_new_real_annotations": False,
        "priority": ["先完成多绘制合成配方与局部距离损失的实现预检查，冻结协议。",
                     "常规续训/A合成配方/B距离损失各3个训练随机种子，每次4轮2284更新。",
                     "阈值仅在12开发来源选择；历史54来源回归、既有216探针、新648跨绘制压力测试，固定Telea3。",
                     "局部收益与退步均保留；独立通过且互补才另行比较A+B。"],
        "selected_candidates": review["selected"], "planned_training_runs": 9})
    state["next_iteration"] = next_plan
    assert state["current_iteration_candidate"] == previous["current_iteration_candidate"]
    assert state["retained_additional_candidates"] == previous["retained_additional_candidates"]
    write(state_path, state)

    doc = ROOT / "docs/scratch_detection.md"
    marker = "## 2026-10-25：无新增真实标注的方法调研与两方案计划"
    if marker not in doc.read_text(encoding="utf-8"):
        with doc.open("a", encoding="utf-8") as f:
            f.write("\n\n" + marker + "\n\n用户要求先完成调研、筛出两个方案，再安排实验。本轮核查10项论文/项目、已有实验和公开实现，选择A多绘制方式合成训练与B适配细线的局部距离辅助损失。仍为原生512RGB、3,449,569参数SegFormer、自动检测→预测掩膜→Telea半径3。没有新增真实标注，没有开始训练。\n\nA保留原类别任务配额，按类混合原绘制和有限高斯横截面加性绘制；B沿用控制输入/标签，仅在原BCE+Dice上加局部距离项。SCRS完整框架需要干净芯片图块且检测器约60.8M参数，因此只借鉴可控合成；Boundary Loss前景距离约定需适配单像素细线，本项目改版经过8项CPU张量检查，未验证效果。DSConv、clDice保留为候补；DRAEM、SAM框提示等的数据前提不直接满足。OPDD/OPRD列为未核实下载与许可的外部线索。\n\n对照为常规续训、A、B各3训练seed，每次4轮2284更新，共20556更新，另保留冻结旧基线。12开发来源选阈值；54历史来源只称回归，保持702原输入和216既有探针，再预注册648新绘制压力输入。报告同时区分来源召回、精确率、边界外响应与Telea误改。旧诊断3像素邻域实际为7×7方形膨胀（切比雪夫距离）；训练新损失用欧氏EDT，定义分别记录。\n\n调研、可复查证据与完整未执行计划位于 `artifacts/research/scratch_detector_methods_20261025/`。主报告为 `report/.data-app-offline/exports/research-report.html`。`research_review.json`记录每项阅读深度和来源，`experiment_plan.json`记录方案/种子/预算/判断标准，`local_evidence.json`记录数值检查和源文件哈希。迭代状态已指向本计划，原先采样再分配建议与全部权重保留。页面构建已通过；本机预览连接受限，视觉检查未完成。\n")
    verification = {"status": "passed_content_and_numeric_checks", "training_started": False,
        "new_real_annotations": False, "source_isolation": "571/12/54 source_id, content_group and clean_sha256 disjoint",
        "baseline_checkpoint_hash": "passed", "numeric_cases": 8, "planned_runs": 9,
        "budget_arithmetic": "9*2284=20556", "existing_candidates_preserved": True,
        "report_queries": len(snapshot["queries"]), "browser_render_verified": False,
        "browser_blocker": "cua IAB localhost ERR_CONNECTION_TIMED_OUT; local HTTP check denied by socket permissions. No visual or interaction acceptance claimed.",
        "files": [{"path": str(p.relative_to(ROOT)), "sha256": digest(p)} for p in (OUT / "research_review.json", OUT / "experiment_plan.json", OUT / "local_evidence.json", content, app)]}
    write(OUT / "verification.json", verification)
    print("Research complete; 2 candidates, 9 planned runs, 8 numeric checks; no training. UI inspection unavailable.")


if __name__ == "__main__":
    main()
