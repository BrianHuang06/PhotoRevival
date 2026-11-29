"""Add interpretation and a real-photo pair without changing scored outputs."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/osediff_screen_20261016"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    summary, records, protocol = read("summary.json"), read("records.json"), read("protocol.json")
    assert summary["complete"] and read("execution.json")["status"] == "complete"
    native = [r for r in records if r["method"] == "osediff"]
    assert len(native) == 10
    for r in records:
        assert hashlib.sha256((ROOT / r["image_path"]).read_bytes()).hexdigest() == r["image_sha256"]
    path = OUT / "index.html"
    document = path.read_text(encoding="utf-8")
    if '<!-- final-interpretation -->' not in document:
        panel = '''<!-- final-interpretation -->
<article><h2>本轮结论：能运行，有增强能力，尚未通过破损修复基线筛选</h2>
<p>OSEDiff 原生整图输出在局部破损组平均 PSNR 为 23.97 dB，在做旧组为 26.07 dB。
做旧组高于现有 SDXL＋LoRA 的 24.06 dB，但两组共 10 张的整图 PSNR 均低于不处理的输入。
因此不能以“胜过 Telea”作为修复成功的充分证据。</p>
<p>局部破损组加入真值掩码写回后达到 32.98 dB，说明原生输出的区域外改动是整图误差的重要来源；
损伤区 MSE 仍为 590.10，高于 Telea 的 97.36。区域保护并没有解决损伤区修复不足。
真值掩码写回属于诊断，不算模型自动识别或学会保护正常区域。</p>
<p>人物示例的面部、衣物更清晰，同时发生细节重绘；真实照片的屋顶白色长裂痕仍在。
原始参考本身可能含颗粒与模糊，因此低 PSNR 不能单独否定视觉增强，但也不能据清晰度证明忠实修复。</p>
<p>建议保留该模型作为复原预训练候选，暂不替换现有方案或启动长训练。
若继续使用，应单独验证损伤条件与区域保护能否改善损伤区，同时降低内容改写。</p>
<p><strong>复现范围：</strong>使用公开 OSEDiff 参数和 RAM＋DAPE，适配当前 Diffusers 接口；
已核对权重与活动适配器，但未与作者原始环境逐像素对齐，不能称为论文严格复现。
本轮仅 10 张既有开发样本与 1 张无参考真实照片，没有训练，也不是独立测试集结论。</p>
</article>'''
        document = document.replace('<div class="table">', panel + '<div class="table">', 1)
    for row in protocol.get("real_samples", []):
        source = ROOT / row["degraded_path"]
        target = OUT / "real" / (row["id"] + "_input.png")
        shutil.copy2(source, target)
        assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(target.read_bytes()).digest()
        old = f'<p>无干净参考，仅定性查看。</p><img src="real/{row["id"]}.png">'
        new = (f'<p>无干净参考，仅定性查看。左：输入；右：OSEDiff。可点击查看原尺寸。</p>'
               f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">'
               f'<a href="real/{row["id"]}_input.png"><img alt="真实破损输入" src="real/{row["id"]}_input.png"></a>'
               f'<a href="real/{row["id"]}.png"><img alt="OSEDiff真实照片输出" src="real/{row["id"]}.png"></a></div>')
        document = document.replace(old, new)
    path.write_text(document, encoding="utf-8")
    print(json.dumps({"report": str(path), "paired_outputs": len(native), "status": "verified"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
