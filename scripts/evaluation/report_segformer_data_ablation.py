"""Inspectable Chinese report for the fixed three-arm detector-data experiment."""
from __future__ import annotations
import html
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.evaluation import evaluate_segformer_data_ablation as ev

OUT, exp, NAMES = ev.OUT, ev.exp, ev.NAMES
GATE_NAMES = {"development_eligible": "开发集约束", "fragment_precision90": "短碎精确率90%", "legacy_precision95": "长线精确率95%",
              "normal_fp_budget": "标注外误选预算", "control_budget": "参考对照选中面积预算", "fragment_recall_gain3points": "短碎来源召回增加3个百分点",
              "legacy_recall_drop_at_most1point": "长线来源召回下降不超过1个百分点", "whole_Telea_mse_no_worse": "整图修复误差不增加",
              "normal_Telea_mse_no_worse": "标注外改动误差不增加"}
STYLE = "body{font:17px system-ui,'Microsoft YaHei',sans-serif;color:#eaf3f8;background:#10212b;margin:0}main{max-width:1550px;margin:auto;padding:28px}p,li{line-height:1.8}a{color:#8ed9ed}h1{font-size:30px}h2{margin-top:38px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:12px;text-align:left;border-bottom:1px solid #405764;white-space:nowrap}.scroll{overflow:auto}.note{padding:18px;background:#244653;border-radius:8px}.warn{color:#ffcc89}article{border-top:1px solid #405764;padding:20px 0}img{max-width:100%;height:auto}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}figure{margin:0}summary{padding:12px;cursor:pointer}.small{font-size:14px;color:#b4c8d1}@media(max-width:800px){main{padding:14px}.grid{grid-template-columns:1fr}}"


def esc(text):
    return html.escape(str(text))


def relative(path, page):
    return html.escape(os.path.relpath(Path(path), Path(page).parent).replace("\\", "/"), quote=True)


def link(path, label, page):
    return f'<a href="{relative(path, page)}">{esc(label)}</a>'


def picture(path, label, page):
    return f'<figure><a href="{relative(path,page)}"><img loading="lazy" src="{relative(path,page)}" alt="{esc(label)}"></a><figcaption>{esc(label)}</figcaption></figure>'


def document(title, body):
    return f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title><style>{STYLE}</style><main><h1>{esc(title)}</h1>{body}</main></html>'


def training_previews():
    rows = exp.read(OUT / "training_examples/manifest.json")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    for start in (0, 4):
        board = Image.new("RGB", (4 * 256, 2 * 284), (20, 30, 40))
        draw = ImageDraw.Draw(board)
        for n, row in enumerate(rows[start:start + 4]):
            folder = Path(row["folder"])
            for j, name in enumerate(("reference", "new_input")):
                draw.text((n * 256 + 4, j * 284 + 3), f'{start+n} ' + ("参考" if j == 0 else "C 新合成"), fill="white", font=font)
                panel = Image.open(folder / f"{name}.png").convert("RGB").crop((128, 128, 384, 384))
                board.paste(panel, (n * 256, j * 284 + 28))
        board.save(OUT / "training_examples" / f"native_preview_{start // 4 + 1}.png")


def learning_plot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    plt.rcParams["font.family"] = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for arm, color in zip(exp.ARMS, ("#5a82a8", "#d47c3d", "#459e7c")):
        rows = exp.read(OUT / arm / "learning_curve.json")
        for ax, family in zip(axes, ("fragments", "legacy")):
            ax.plot([r["epoch"] for r in rows], [100 * r["metrics"][family]["source_macro_recall"] if r["eligible"] else np.nan for r in rows], "o-", markersize=3,
                    color=color, label=NAMES[arm] + ("（复用）" if arm == "original" else ""))
    for ax, title in zip(axes, ("短碎划痕开发集召回", "长划痕开发集召回")):
        ax.set(title=title, xlabel="训练轮数", ylabel="来源平均召回（%）", ylim=(0, 100), xticks=[1, 5, 10, 15, 20])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("同一 SegFormer、初始权重和20轮预算；只显示存在合格开发阈值的轮次")
    fig.savefig(OUT / "learning_curves.png", dpi=160)
    plt.close(fig)


def synthetic_examples():
    p = exp.check()
    original = p["evaluation"]["confirmation"]
    styles = exp.read(OUT / "style_challenge/manifest.json")
    cases = [("confirmation", next(r for r in original if r["group"] == group)) for group in ("thin_dark", "weak_bright", "short_bright", "faint_dark")]
    cases += [("style_challenge", next(r for r in styles if r["group"] == group)) for group in exp.STYLE_GROUPS]
    folder = OUT / "examples"
    folder.mkdir(exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    records = []
    for split, row in cases:
        image = exp.rgb(row["files"]["input"]["path"])
        clean, truth = exp.rgb(row["clean_path"]), exp.gray(row["files"]["truth"]["path"])
        panels = [[("输入", image), ("注入像素真值", ev.overlay(image, truth, (35, 235, 90)))], [("参考", clean), ("输入", image)]]
        for arm in exp.ARMS:
            output = ev.output_dir(arm, split) / row["id"]
            panels[0].append((NAMES[arm], ev.overlay(image, exp.gray(output / "mask.png"))))
            panels[1].append((NAMES[arm] + " Telea", exp.rgb(output / "repair.png")))
        board = Image.new("RGB", (5 * 256, 2 * 284), (20, 30, 40))
        draw = ImageDraw.Draw(board)
        for j, parts in enumerate(panels):
            for i, (label, array) in enumerate(parts):
                draw.text((i * 256 + 4, j * 284 + 3), label, font=font, fill="white")
                board.paste(Image.fromarray(array).crop((128, 128, 384, 384)), (i * 256, j * 284 + 28))
        path = folder / f'{split}_{row["id"]}.png'
        board.save(path)
        records.append({"split": split, "id": row["id"], "group": row["group"], "path": str(path), "sha256": exp.sha(path), "native_crop": [128, 128, 384, 384]})
    exp.write(folder / "manifest.json", {"selection": "First confirmation source in each predeclared group, fixed native center256crop; no model-response selection",
                                       "truth_used_for_inference_or_repair": False, "truth_used_for_display_and_metrics": True, "examples": records})
    return records


def audit_report():
    audit = exp.read(exp.AUDIT / "frozen_audit.json")
    page = exp.AUDIT / "index.html"
    body = f'<p>{link(OUT/"index.html","返回三组对照",page)}</p><div class="note">571个训练来源均查看概览，76个来源查看现有512参考图的逐像素对照。助手判定8个来源存在原有线痕、3个有其他照片缺损，6个仍有争议。17个来源共忽略{audit["total_ignored_pixels"]:,}像素，占全部训练参考像素的{100*audit["total_ignored_pixels"]/audit["all_training_pixels"]:.3f}%。</div>'
    if (OUT / 'resolution_provenance.json').exists():
        body += f'<p class="warn">分辨率表述更正：现有512底图在早期制作时已从原图裁剪并缩小。本轮直接检查512文件像素，不等于检查原始照片分辨率；冻结清单中的native/原生字段应按此理解。{link(OUT/"resolution_provenance.json","缩放来源核查",page)}</p>'
    body += '<p>橙色只代表不参与正常监督的区域，不是划痕正标签。确认和存疑项分别列出；其余区域仍沿用原有弱负样本标签，这一轮没有得到经过完整认证的干净数据集。新增合成划痕的可见正像素优先保留；照片本身不修改。</p>'
    body += f'<p>{link(exp.AUDIT/"frozen_audit.json","冻结的核查决定与坐标",page)} · {link(exp.AUDIT/"manifest.json","571来源与筛查响应",page)}</p>'
    body += '<h2>逐项核查</h2>'
    kinds = {"native_linear_defect": "助手判断：原生线痕", "native_photo_defect": "助手判断：其他照片缺损", "uncertain_surface_mark": "不确定：保守忽略"}
    for row in audit["decisions"]:
        body += f'<article><h3>{esc(row["audit_id"])} · {esc(kinds[row["kind"]])}</h3><p>{esc(row["note"])}</p><p class="small">来源：{esc(row["source_id"])}；忽略{row["ignored_pixels"]:,}像素。</p>'
        body += picture(exp.AUDIT / "overlays" / f'{row["audit_id"]}.png', "左：现有512参考；右：忽略区。点击查看文件像素。", page)
        body += f'<p>{link(row["clean_path"],"原始参考",page)} · {link(row["ignore_path"],"忽略掩码",page)}</p></article>'
    body += '<h2>保留的正常结构</h2><ul>' + ''.join(f'<li>{esc(k)}：{esc(v)}</li>' for k, v in audit["normal_examples_preserved"].items()) + '</ul>'
    body += '<details><summary>全部571来源的概览与已核查512逐像素页</summary><div class="grid">'
    body += ''.join(picture(row["path"], Path(row["path"]).stem, page) for row in audit["overview_sheets"])
    body += '</div><p>' + ' · '.join(link(r["path"], Path(r["path"]).stem, page) for r in audit["reviewed_sheets"]) + '</p></details>'
    body += '<h2>线痕外观近似的范围</h2><p>C组使用5个训练来源现有512参考图上的8个局部残差模板，在稀疏线痕路径附近做平滑收窄，避免复制矩形纸纹。模板从局部中值背景估计提取，仍可能保留颗粒，不能当成真实干净/破损配对真值，也不代表原图像素宽度。补充挑战使用另外3个来源的4个模板；这些来源的背景历史上仍参加过训练。</p>'
    body += f'<p>{link(exp.AUDIT/"template_gallery.png","原始残差模板概览（合成时另做路径收窄）",page)}</p>'
    page.write_text(document("训练弱负样本：原有损伤标签冲突核查", body), encoding="utf-8")


def original_export_report():
    root = OUT / 'original_resolution_review'
    if not (root / 'records.json').exists():
        return
    observations = exp.read(root / 'observations.json')
    page = root / 'index.html'
    body = f'<p>{link(OUT/"index.html","返回三组数据对照",page)} · {link(OUT/"real_review/index.html","历史缩小输入对照",page)}</p><div class="note">{esc(observations["summary"])}</div>'
    body += '<p>这里直接读取MarkedImages中的7张原始导出文件，只解码为RGB，不缩放照片。三组仍使用主开发集已经冻结的同一权重/阈值与固定Telea半径3。此追加检查在发现历史缓存有5张缩小后统一加入，没有挑选新照片，没有据结果调参。两张重度人像的历史缓存与原始导出RGB像素相同。</p>'
    body += '<p class="warn">没有真实完整像素标签。候选面积不是准确率或召回率，长线候选也可能混有正常结构。整图拼图仅为显示缩小，下面的中心384裁块直接展示原始导出文件像素。</p>'
    body += f'<p>{link(root/"cohort.json","冻结的追加检查范围",page)} · {link(root/"records.json","逐图输出记录",page)} · {link(root/"verification.json","原始尺寸输出核验",page)}</p>'
    body += '<div class="scroll"><table><tr><th>照片</th><th>本页原始导出尺寸</th><th>历史输入尺寸</th><th>历史输入RGB相同</th></tr>'
    rows = exp.read(root / 'records.json')
    for row in rows:
        body += f'<tr><td>{esc(row["id"])}</td><td>{row["shape"][1]}×{row["shape"][0]}</td><td>{row["historical_shape"][1]}×{row["historical_shape"][0]}</td><td>{"是" if row["same_decoded_input"] else "否"}</td></tr>'
    body += '</table></div>'
    for row in rows:
        folder = root / row['id']
        body += f'<article><h2>{esc(row["id"])}</h2><p>{esc(observations["cases"][row["id"]])}</p>'
        body += picture(folder / 'contact.png', '上：自动检测覆盖；下：固定Telea修复。显示拼图缩小，推理输入未缩放。', page)
        body += picture(folder / 'native_center.png', '固定中心384文件像素裁块，三组同一区域。', page)
        body += '<p>' + link(folder/'input.png','原始输入',page) + ' · ' + ' · '.join(link(folder/f'{a}_repair.png',NAMES[a]+'完整修复',page) for a in exp.ARMS) + '</p></article>'
    page.write_text(document('原始导出分辨率：三组自动检测与Telea',body),encoding='utf-8')


def report():
    p = exp.check()
    results = exp.read(OUT / "confirmation.json")
    audit = exp.read(exp.AUDIT / "frozen_audit.json")
    learning_plot()
    training_previews()
    examples = synthetic_examples()
    audit_report()
    page = OUT / "index.html"
    verification = exp.read(OUT / "verification.json") if (OUT / "verification.json").exists() else {"status": "pending"}
    observation_path = OUT / "real_review/observations.json"
    historical_observations = exp.read(observation_path) if observation_path.exists() else {"summary": "真实照片已导出，尚待目视核查。", "cases": {}}
    raw_observation_path = OUT / 'original_resolution_review/observations.json'
    observations = exp.read(raw_observation_path) if raw_observation_path.exists() else historical_observations
    body = '<div class="note"><strong>流程：原图 → 自动划痕检测 → 预测掩码 → 固定Telea修复。</strong><br>同一3449569参数的SegFormer、相同初始权重和每组20轮/11420次更新；本轮只改训练监督与部分合成划痕外观。</div>'
    if (OUT / 'resolution_provenance.json').exists():
        scale = exp.read(OUT / 'resolution_provenance.json')
        body += f'<p class="warn"><strong>分辨率更正：</strong>571张训练底图都在早期制作时从大图裁剪后缩小到512，缩放比例为原裁块的{scale["scale_x_min"]:.3f}–{scale["scale_x_max"]:.3f}倍。本轮没有再次缩放，但不能称为原始照片像素训练；此前“原生512训练”的表述不准确。8张从原图重建后与现有参考逐像素一致。三组本轮输入与冻结条件保持不变，真实照片推理仍使用不缩放的512滑窗。{link(OUT/"resolution_provenance.json","查看来源记录",page)} · {link(OUT/"protocol_addendum.json","协议表述更正",page)}</p>'
    body += f'<p>{esc(observations["summary"])}</p><p>{link(exp.AUDIT/"index.html","查看训练标签冲突核查",page)} · {link(OUT/"original_resolution_review/index.html","7张原始导出照片对照",page)} · {link(OUT/"real_review/index.html","历史缩小输入对照",page)} · {link(OUT/"protocol.json","冻结实验条件",page)} · {link(OUT/"confirmation.json","完整结果",page)} · {link(OUT/"verification.json","独立核验",page)}</p>'
    body += f'<p class="small">核验状态：{"已通过" if verification["status"] == "passed" else "进行中"}。产品默认检测器未替换。历史54来源已被多轮观察，不是新盲测。</p>'
    body += '<h2>三组具体差别</h2><div class="scroll"><table><tr><th>组别</th><th>训练数据改动</th><th>训练预算</th></tr>'
    body += '<tr><td>A 原始数据</td><td>原始弱负标签与长线/短碎合成</td><td>复用上一轮已完成20轮</td></tr><tr><td>B 忽略冲突</td><td>图像与注入划痕同A；17个来源局部损伤/存疑区不作正常监督</td><td>从相同初始权重新训20轮</td></tr><tr><td>C 线痕外观近似</td><td>同B忽略规则；按固定随机规则替换约一半短碎任务，加入路径收窄的局部残差划痕</td><td>从相同初始权重新训20轮</td></tr></table></div>'
    body += '<p>A组复用相同初始化、样本顺序、增强、优化器和预算的历史训练；重新回放前4次更新，损失差在1e-5以内，不宣称位级完全复现。B/C从最初的ImageNet编码器与同一随机检测头开始，未从训练后的A模型继续微调。</p>'
    body += '<h2>原有合成确认集：54来源，648个注入样本与54个对照</h2><div class="scroll"><table><tr><th>组别</th><th>所选轮数/阈值</th><th>短碎精确率</th><th>短碎来源召回</th><th>弱亮召回</th><th>弱暗召回</th><th>长线精确率</th><th>长线来源召回</th><th>整图Telea误差↓</th><th>标注外改动误差↓</th></tr>'
    for arm in exp.ARMS:
        r = results["arms"][arm]
        m = r["metrics"]
        body += f'<tr><td>{esc(NAMES[arm])}</td><td>{r["epoch"]} / {r["threshold"]}</td><td>{100*m["fragments"]["rates"]["precision"]:.2f}%</td><td>{100*m["fragments"]["source_macro_recall"]:.2f}%</td><td>{100*m["group_rates"]["faint_bright"]["recall"]:.2f}%</td><td>{100*m["group_rates"]["faint_dark"]["recall"]:.2f}%</td><td>{100*m["legacy"]["rates"]["precision"]:.2f}%</td><td>{100*m["legacy"]["source_macro_recall"]:.2f}%</td><td>{r["repairs"]["all"]["whole_mse"]:.4f}</td><td>{r["repairs"]["all"]["normal_mse"]:.4f}</td></tr>'
    body += '</table></div><p>精确率为所选像素中属于注入划痕的比例；来源召回先按每个来源汇总再平均。弱亮/弱暗列为对应类别的像素召回。误差是0–255像素值的MSE。参考图可能自带损伤，标注外误选与改动误差均是弱正常代理指标，不能解释为真实照片的完整误检率。</p>'
    body += '<p>开发集主约束状态：' + '；'.join(esc(NAMES[a]) + ('通过' if exp.read(OUT/a/'selection.json')['eligible'] else '无合格阈值，仅按F1作诊断') for a in exp.ARMS) + '。</p>'
    body += '<details><summary>开发集两类精确率均≥95%的补充工作点</summary><p>同一所选权重上另选的固定阈值，已在打开本轮确认结果前冻结。下表为实际确认值，可能低于开发集95%约束。</p><div class="scroll"><table><tr><th>组别</th><th>阈值</th><th>开发约束</th><th>确认短碎精确率</th><th>确认短碎来源召回</th><th>确认长线精确率</th></tr>'
    for arm in exp.ARMS:
        s = results['arms'][arm]['precision95']
        m = s['metrics']
        body += f'<tr><td>{esc(NAMES[arm])}</td><td>{s["threshold"]}</td><td>{"通过" if s["eligible_on_development"] else "未通过，仅诊断"}</td><td>{100*m["fragments"]["rates"]["precision"]:.2f}%</td><td>{100*m["fragments"]["source_macro_recall"]:.2f}%</td><td>{100*m["legacy"]["rates"]["precision"]:.2f}%</td></tr>'
    body += '</table></div></details>'
    body += '<details><summary>参考区域误选与改动</summary><p>这些仍是相对参考图的弱正常代理指标；参考图自带损伤时，检出它也可能被计成误选。</p><div class="scroll"><table><tr><th>组别</th><th>标注外误选率</th><th>未注入对照选中面积</th><th>对照Telea改动误差↓</th></tr>'
    for arm in exp.ARMS:
        r = results['arms'][arm]
        body += f'<tr><td>{esc(NAMES[arm])}</td><td>{100*r["metrics"]["rates"]["normal_fpr"]:.4f}%</td><td>{100*r["metrics"]["control_area"]:.4f}%</td><td>{r["repairs"]["control_mse"]:.5f}</td></tr>'
    body += '</table></div></details>'
    body += '<h2>预先固定的综合门槛</h2><p>开发集长线精确率≥95%、短碎≥90%，控制标注外误选与对照面积，再最大化两类来源召回。确认时要求短碎来源召回增加至少3个百分点、长线下降不超过1个百分点，且整图与标注外Telea误差均不增加。未在看完结果后修改门槛。</p><ul>'
    for comparison in results["comparisons"]:
        failed = [k for k, v in comparison["gate_clauses"].items() if not v]
        body += f'<li>{esc(NAMES[comparison["candidate"]])} 对 {esc(NAMES[comparison["reference"]])}：{"通过" if comparison["all_synthetic_gates_passed"] else "未通过"}；短碎来源召回差{100*comparison["mean_differences"][0]:+.2f}个百分点，{comparison["source_recall_wins"]}/54来源增加。<span class="small">未通过条款：{esc("、".join(GATE_NAMES[k] for k in failed) or "无")}。</span></li>'
    body += '</ul>'
    body += '<h2>保留样式的补充挑战：216个合成样本</h2><p>使用另外3个训练来源的4个残差模板，覆盖亮/暗及稀疏/密集组合，背景仍为54个确认来源。模板来源与C合成训练模板分开，但模板源照片历史上是训练背景，因此不是完全独立的真实泛化测验。全部采用原有开发集选出的阈值，不用这批挑战调参。</p><div class="scroll"><table><tr><th>组别</th><th>精确率</th><th>来源召回</th><th>整图Telea误差↓</th><th>标注外改动误差↓</th></tr>'
    for arm in exp.ARMS:
        r = results["arms"][arm]["style_challenge"]
        body += f'<tr><td>{esc(NAMES[arm])}</td><td>{100*r["metrics"]["rates"]["precision"]:.2f}%</td><td>{100*r["metrics"]["source_macro_recall"]:.2f}%</td><td>{r["repairs"]["all"]["whole_mse"]:.4f}</td><td>{r["repairs"]["all"]["normal_mse"]:.4f}</td></tr>'
    body += '</table></div><h2>训练变化与固定样例</h2>' + picture(OUT / "learning_curves.png", "开发集学习曲线；只显示存在合格阈值的轮次，空缺代表未达到开发约束。", page)
    body += '<details><summary>训练合成预览：固定前8个新样式任务的文件像素中心裁块</summary>'
    body += ''.join(picture(OUT / "training_examples" / f"native_preview_{i}.png", "上：现有512参考；下：C新合成；每格直接取256中心文件像素。", page) for i in (1, 2)) + '</details>'
    for split in ("confirmation", "style_challenge"):
        body += f'<details><summary>{"原有合成" if split == "confirmation" else "保留样式挑战"}固定对比样例</summary>'
        body += ''.join(picture(r["path"], r["group"] + "；每格直接取现有输入256中心文件像素。绿色仅用于显示注入真值，推理和修复不用真值。", page) for r in examples if r["split"] == split) + '</details>'
    limits = ["本轮沿用已多次观察的571/12/54来源划分，不能当成新的盲测。",
              "底图早期制作时已经缩小；本轮没有测试直接从原始照片裁512的训练方案。",
              "只对76来源的现有512参考做逐像素核查；其余弱负标签没有得到全面认证。",
              "忽略区域和稀疏纹理提取来自助手判断，没有独立真人复核，也没有新增真实划痕正标签。",
              "C训练模板仅来自5个来源；补充挑战模板来自另外3个来源，但这些照片的背景历史上参加过训练。",
              "合成标签只精确标记这次注入的可见变化，不能代表参考图原有损伤已经标完整。模型检出原生损伤可能被计为表观误检。",
              "每组只有一个种子与20轮预算，不能证明稳定收益或已经收敛。",
              "A组复用历史同条件训练；前4次更新数值回放通过，不代表训练轨迹位级完全一致。",
              "7张真实照片没有完整像素真值，只记录目视观察，不报告真实准确率。"]
    body += '<h2>解释范围</h2><ul>' + ''.join(f'<li>{esc(x)}</li>' for x in limits) + '</ul>'
    body += '<p class="small">每个来源的配对差与条件自助区间见完整结果；区间没有包含模型/阈值选择及单种子训练的不确定性。</p>'
    page.write_text(document("SegFormer：训练标签冲突与划痕外观三组对照", body), encoding="utf-8")
    page = OUT / "real_review/index.html"
    body = f'<p>{link(OUT/"index.html","返回三组数据对照",page)} · {link(OUT/"original_resolution_review/index.html","另看7张原始导出文件",page)}</p><div class="note">{esc(historical_observations["summary"])}</div><p>本页保留历史评估缓存：5张此前已缩小，两张重度人像与原始导出RGB像素相同。三组仅使用自己的自动预测掩码，固定Telea半径3，512重叠滑窗、步长384，本轮不再次缩放输入。检测面积只描述响应范围，不是真实精确率或召回率。</p>'
    for row in exp.read(OUT / "real_review/records.json"):
        folder = OUT / "real_review" / row["id"]
        body += f'<article><h2>{esc(row["id"])}</h2><p>{esc(historical_observations.get("cases", {}).get(row["id"], "待目视核查"))}</p>'
        body += picture(folder / "contact.png", "上：自动检测覆盖；下：固定Telea修复；点击放大。", page)
        if (folder / "native_detail.png").exists():
            body += picture(folder / "native_detail.png", "固定原生像素局部，未按结果挑选区域。", page)
        body += '<p>' + ' · '.join(link(folder / f"{a}_repair.png", NAMES[a] + "完整修复", page) for a in exp.ARMS) + '</p></article>'
    page.write_text(document("历史评估输入：三组自动检测与固定Telea对照", body), encoding="utf-8")
    original_export_report()
    print("Reports written", OUT / "index.html", flush=True)


if __name__ == "__main__":
    report()
