"""Build reviewed report data from the frozen local evidence and research plan."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/research/scratch_detector_methods_20261025"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def query(rows, label, files, caveats, definitions=None):
    return {"rows": rows, "source": {"label": label, "files": files,
            "caveats": caveats, "metricDefinitions": definitions or [],
            "evidenceFlow": [{"title": "来源与转换", "detail": "读取列出的项目证据文件；没有SQL或外部数据写入。数值保留原始率，展示时转换为百分比。"}]}}


def main():
    evidence, review, plan = read("local_evidence.json"), read("research_review.json"), read("experiment_plan.json")
    snapshot = {"surface": "report", "title": "划痕检测：先比较合成方式与细线边界监督",
                "generatedAt": "2026-10-25", "status": "reviewed", "buildStatus": "creating", "filters": [],
                "report": {"title": "划痕检测：先比较合成方式与细线边界监督", "asOf": "2026-10-25"},
                "queries": {}}
    q = snapshot["queries"]
    q["recent_results"] = query(evidence["recent_results"], "已完成的同预算合成采样实验", ["artifacts/evaluations/segformer_synthetic_faint_sampling_20261025/observations.json"],
        ["54历史确认来源；各组阈值由12开发来源选择；单个训练seed；新增可见注入真值不等于真实完整标签。"],
        [{"label": "细弱来源召回", "definition": "按照片来源计算细弱组召回后取平均；率以0至1保存。", "componentIds": ["report-evidence", "recent-table"]},
         {"label": "短碎精确率", "definition": "短线、断续与细弱组的像素汇总TP/(TP+FP)，针对可见注入真值。", "componentIds": ["recent-table"]}])
    q["diagnosis"] = query([{"metric": "细弱组占漏检像素", "value": evidence["diagnosis"]["faint_miss_share"]},
                             {"metric": "标注外预测落在支持区3px内", "value": evidence["diagnosis"]["near_support_false_positive_share"]}],
                            "12开发来源失效诊断", ["artifacts/evaluations/segformer_synthetic_diagnosis_20261025/existing.json"],
                            ["阈值0.39；描述位置分布，不构成边界外扩的因果证明。"],
                            [{"label": "位置与漏检占比", "definition": "原诊断summary[0.39]中细弱两组miss_share之和、false_positive_location.within3px_share。", "componentIds": ["report-evidence"]}])
    q["literature"] = query(review["papers"], "作者论文、官方实现及机构论文记录", ["research_review.json"],
                             ["各行read_scope记录阅读深度；未运行的论文实现不称已复现；代码或下载入口未核实不代表不存在。"])
    q["experiment"] = query(plan["arms"], "已安排、未执行的对照计划", ["experiment_plan.json"],
                             ["9次训练和20,556更新为计划预算，尚未产生实验结果；筛选阈值为工程决策标准。"])
    q["candidates"] = query(plan["candidates"], "两个候选方案的具体设计", ["experiment_plan.json"],
                            ["均为待验证的项目方案，不称原论文复现。"])
    q["protocol"] = query([{k: v for k, v in plan.items() if k not in ("arms", "candidates")}],
                           "共同预算、数据划分与决策规则", ["experiment_plan.json"],
                           ["计划未执行；仅8项张量数值检查已经完成。"])
    q["feasibility"] = query(evidence["numeric_preflight"]["cases"], "CPU张量梯度检查", ["local_evidence.json", "scripts/diagnostics/prepare_scratch_research_plan.py"],
                              ["只验证梯度方向、忽略区和空标签等8种情况；没有加载模型、更新权重或测量效果。"])
    snapshot["researchPlan"] = plan
    snapshot["reviewScope"] = review["scope"]
    (OUT / "reviewed_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Reviewed snapshot ready: 7 queries; 10 paper/project entries; no training.")


if __name__ == "__main__":
    main()
