"""Readable local report for the completed geometry/intensity matched comparison."""
from __future__ import annotations
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote,urlsplit

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.training import compare_matched_scratch_renderer as exp
from scripts.evaluation import evaluate_matched_scratch_renderer as ev

OUT,OLD=exp.OUT,exp.OLD
ARMS=("control","multi_renderer","matched")
NAMES={"control":"同预算常规续训","multi_renderer":"旧 A：多绘制合成","matched":"新 A：几何／强度匹配"}
SUITES={"regression":"旧合成回归","additive":"加性探针回归","withheld":"R2 绘制回归"}
LABELS={"r2_recall_plus2pp":"R2 召回至少增加 2 个百分点","positive_in_two_orders":"至少 2/3 次重复的 R2 召回增加",
    "r2_precision_retained":"R2 精确率下降不超过 0.5 个百分点","development_eligible":"三个开发集工作点均合格",
    "faint_recall_retained":"旧细弱召回下降不超过 0.5 个百分点","fragment_recall_retained":"旧短碎召回下降不超过 0.5 个百分点",
    "each_old_class_retained":"每个旧类别召回下降不超过 1 个百分点","telea_whole_and_normal_retained":"三个评价集的整图与非注入区修复误差增幅均不超过 1%"}


def panels(p):
    rows=exp.read(OUT/"evaluation_inputs.json");sid=p["evaluation"]["confirmation"][0]["source_id"]
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",15); records=[]
    for row in rows:
        if row["source_id"]!=sid or row["control"]:continue
        image,truth,ignore=ev.e.load_input(row);clean=exp.rgb(row["clean_path"])
        boxes=[(x,y,x+256,y+256) for y in (0,256) for x in (0,256)]
        box=max(boxes,key=lambda b:int(truth[b[1]:b[3],b[0]:b[2]].sum()));x,y,xx,yy=box
        truth_overlay=image.copy();truth_overlay[truth]=np.rint(.4*image[truth]+.6*np.array([40,220,110])).astype(np.uint8)
        truth_overlay[ignore]=np.rint(.4*image[ignore]+.6*np.array([250,180,30])).astype(np.uint8)
        board=Image.new("RGB",(1536,580),"#17212c");draw=ImageDraw.Draw(board)
        tiles=[("参考底图",clean),("待修图",image),("注入标签：绿／忽略：黄",truth_overlay)]
        folders=[]
        for arm in ARMS:
            folder=(OUT if arm=="matched" else OLD)/f"{arm}_s1"/row["dataset"];folders.append(folder)
            mask=exp.gray(folder/"masks"/f'{row["id"]}.png')>0
            overlay=image.copy();overlay[mask]=np.rint(.45*image[mask]+.55*np.array([255,65,100])).astype(np.uint8)
            tiles.append((NAMES[arm],overlay))
        for col,(label,array) in enumerate(tiles):
            board.paste(Image.fromarray(array[y:yy,x:xx]),(col*256,34));draw.text((col*256+5,8),label,font=font,fill="white")
        for col,(arm,folder) in enumerate(zip(ARMS,folders),3):
            restored=exp.rgb(folder/"repairs"/f'{row["id"]}.png')
            board.paste(Image.fromarray(restored[y:yy,x:xx]),(col*256,324));draw.text((col*256+5,298),"预测掩膜 → Telea",font=font,fill="white")
        draw.text((8,310),f'{SUITES[row["dataset"]]} / {row["group"]}\n固定来源，固定第 1 次重复\n原生 256 像素裁块，无缩放\n粉红为检测器自动选中区域',font=font,fill="#dce6f1",spacing=8)
        path=OUT/"examples"/f'{row["dataset"]}_{row["group"]}.png';path.parent.mkdir(exist_ok=True);board.save(path)
        records.append(dict(dataset=row["dataset"],group=row["group"],source_id=sid,box=box,path=str(path),sha256=exp.sha(path)))
    assert len(records)==28
    exp.write(OUT/"examples.json",records)
    return records


def error_components():
    _,_,results=ev.results();means={}
    for arm in ARMS:
        means[arm]={}
        for d in ev.DATASETS:
            values=[]
            for s in range(1,4):
                result=results[f"{arm}_s{s}"][d]
                for row in result["records"]:
                    if row["control"]:continue
                    counts=row["points"][str(result["threshold"])]["counts"];r=row["repair"]
                    outside=r["normal_mse"]*(counts["fp"]+counts["tn"])/(512*512)
                    inside=r["scratch_mse"]*(counts["tp"]+counts["fn"])/(512*512)
                    ignored=r["whole_mse"]-outside-inside;assert ignored>=-1e-9
                    values.append(dict(whole=r["whole_mse"],outside=outside,injected=inside,ignored=ignored))
            means[arm][d]={k:float(np.mean([v[k] for v in values])) for k in values[0]}
    differences={other:{d:{k:means["matched"][d][k]-means[other][d][k] for k in means[other][d]} for d in ev.DATASETS}
                 for other in ("control","multi_renderer")}
    value=dict(posthoc=True,used_for_selection=False,definition="Each disjoint regional MSE multiplied by region pixel count /262144; exact whole-image decomposition",
        means=means,matched_minus=differences)
    exp.write(OUT/"posthoc_repair_error_components.json",value)
    return value


def control_backgrounds():
    """Posthoc summary of existing untouched-input records; no new fitting."""
    _,_,results=ev.results();per_run={};means={}
    for arm in ARMS:
        for seed in range(1,4):
            ident=f"{arm}_s{seed}";r=results[ident]["regression"];t=str(r["threshold"])
            rows=[x for x in r["records"] if x["control"]];assert len(rows)==54
            assert all(x["repair"]["input_mse"]==0 for x in rows)
            per_run[ident]=dict(mask_pixels=sum(x["points"][t]["selected"] for x in rows),
                valid_fp_pixels=sum(x["points"][t]["counts"]["fp"] for x in rows),
                whole_mse=float(np.mean([x["repair"]["whole_mse"] for x in rows])),
                normal_mse=float(np.mean([x["repair"]["normal_mse"] for x in rows])))
        means[arm]={k:float(np.mean([per_run[f"{arm}_s{s}"][k] for s in range(1,4)])) for k in per_run[ident]}
    value=dict(posthoc=True,used_for_selection=False,sources=54,per_run=per_run,means=means,
        caveat="Uninjected source crops, not newly human-verified scratch-free photos; metric measures departure from the reference image.",
        interpretation="Higher cost also appears without synthetic injection, so injection-boundary widening alone is not a sufficient explanation.")
    exp.write(OUT/"posthoc_uninjected_controls.json",value)
    return value


def report():
    p=exp.check();a=exp.read(OUT/"analysis.json");v=exp.read(OUT/"verification.json");pre=exp.read(OUT/"preflight.json")
    assert v["status"]=="passed" and v["analysis_sha256"]==exp.sha(OUT/"analysis.json")
    decision=exp.read(OUT/"decision_notes.json")
    images=panels(p);components=error_components();backgrounds=control_backgrounds();c=a["comparisons"]["control"];previous=a["comparisons"]["multi_renderer"]
    _,_,all_results=ev.results()
    rows=[]
    for label,key in (("旧细弱划痕召回","faint_recall"),("旧短碎划痕召回","fragment_recall"),("旧合成整体召回","old_recall"),("旧合成整体精确率","old_precision"),
                      ("R2 绘制召回","r2_recall"),("R2 绘制精确率","r2_precision"),("加性探针召回","additive_recall")):
        rows.append('<tr><td>'+label+'</td>'+''.join(f'<td>{a["means"][arm][key]*100:.2f}%</td>' for arm in ARMS)+f'<td>{c["mean_delta"][key]*100:+.2f} pp</td></tr>')
    additive_precision={arm:float(np.mean([all_results[f"{arm}_s{s}"]["additive"]["selected"]["all"]["precision"] for s in range(1,4)])) for arm in ARMS}
    rows.append('<tr><td>加性探针精确率</td>'+''.join(f'<td>{additive_precision[arm]*100:.2f}%</td>' for arm in ARMS)+f'<td>{(additive_precision["matched"]-additive_precision["control"])*100:+.2f} pp</td></tr>')
    exp.write(OUT/"detection_precision_supplement.json",dict(descriptive=True,used_for_selection=False,
        additive_precision=additive_precision,result_hashes={arm:[a["result_hashes"][f"{arm}_s{s}"]["additive"] for s in range(1,4)] for arm in ARMS}))
    repairs=[]
    for ds,title in SUITES.items():
        for key,label in (("whole_mse","整图"),("normal_mse","非注入、非忽略区域")):
            repairs.append('<tr><td>'+title+' · '+label+'</td>'+''.join(f'<td>{a["repair_means"][arm][ds][key]:.5f}</td>' for arm in ARMS)+f'<td>{c["repair_relative"][ds][key]*100:+.2f}%</td></tr>')
    checks=''.join(f'<tr><td>{LABELS[k]}</td><td class="{"pass" if ok else "fail"}">{"通过" if ok else "未通过"}</td></tr>' for k,ok in {**a["signal"],**a["guardrails"]}.items())
    order_rows=[]
    for pair in c["paired_orders"]:
        ident=f'matched_s{pair["seed"]}'
        order_rows.append(f'<tr><td>{pair["seed"]}</td><td>{a["thresholds"][ident]:.3f}</td><td>{pair["r2_recall"]*100:+.2f} pp</td><td>{pair["faint_recall"]*100:+.2f} pp</td><td>{pair["r2_precision"]*100:+.2f} pp</td></tr>')
    fixed_rows=''.join(f'<tr><td>{NAMES[arm]}</td><td>{a["fixed039_detection_only"][arm]["faint_recall"]*100:.2f}%</td><td>{a["fixed039_detection_only"][arm]["r2_recall"]*100:.2f}%</td><td>{a["fixed039_detection_only"][arm]["r2_precision"]*100:.2f}%</td></tr>' for arm in ARMS)
    comp_rows=''.join(f'<tr><td>{SUITES[ds]}</td>'+''.join(f'<td>{components["matched_minus"]["control"][ds][k]:+.5f}</td>' for k in ("whole","outside","injected","ignored"))+'</tr>' for ds in ev.DATASETS)
    background_rows=''.join(f'<tr><td>{NAMES[arm]}</td><td>{backgrounds["means"][arm]["mask_pixels"]:.1f}</td><td>{backgrounds["means"][arm]["whole_mse"]:.5f}</td></tr>' for arm in ARMS)
    cards=''.join(f'<figure data-suite="{r["dataset"]}"><figcaption>{SUITES[r["dataset"]]} / {escape(r["group"])}</figcaption><a href="examples/{Path(r["path"]).name}" target="_blank"><img loading="lazy" src="examples/{Path(r["path"]).name}" alt="{escape(r["group"])}：原图、三种检测结果和固定 Telea 修复对照"></a></figure>' for r in images)
    training_examples=''.join(f'<a href="preflight_examples/{Path(r["path"]).name}" target="_blank">{r["group"]}</a>' for r in pre["examples"])
    config_links=''.join(f'<a href="matched_s{s}_research_detector.json">第 {s} 次重复研究配置</a>' for s in range(1,4))
    ci=c["descriptive_source_cluster_bootstrap"]["withheld_all"]["ci95"]
    runtime=[exp.read(OUT/f"matched_s{s}"/"runtime.json") for s in range(1,4)]
    title="固定划痕边界和强度后，A 还有效吗？"
    page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f5f7fa;color:#172333;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1400px;margin:auto;padding:40px 28px}}h1{{font-size:34px;line-height:1.3;margin:12px 0}}h2{{margin-top:38px;font-size:24px}}.eyebrow{{font-weight:600;color:#456278}}.lead{{font-size:21px;max-width:1050px}}.note{{background:#eaf0f6;padding:16px 20px;border-radius:10px}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:25px 0}}.card{{background:white;border:1px solid #dce3eb;border-radius:12px;padding:20px}}.number{{font-size:29px;font-weight:700}}small,.muted{{color:#566b7d}}table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}td,th{{padding:12px 14px;border-bottom:1px solid #dee5ed;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#eaf0f6}}.table-wrap{{overflow:auto}}.pass{{color:#117147}}.fail{{color:#b43b34}}a{{color:#165f9d}}.links{{display:flex;flex-wrap:wrap;gap:10px 20px}}figure{{margin:22px 0;background:white;border:1px solid #dce3eb;padding:12px;border-radius:10px}}figcaption{{font-weight:600;margin-bottom:10px}}img{{display:block;width:100%;height:auto}}button{{padding:9px 16px;margin:5px;border:1px solid #bbcbd9;border-radius:8px;background:white;cursor:pointer}}button.active{{background:#1b4e73;color:white}}.hidden{{display:none}}@media(max-width:800px){{main{{padding:24px 14px}}.grid{{grid-template-columns:repeat(2,1fr)}}h1{{font-size:28px}}td,th{{padding:8px}}}}</style></head>
<body><main><div class="eyebrow">PhotoRevival · 2026-10-25 · 合成划痕检测实验</div><h1>{title}</h1>
<p class="lead">{escape(decision["conclusion"])}</p><p class="note">本轮已完成 3 次新训练、4,698 次检测输出—掩膜—修复核验。流程保持“照片 → 自动检测划痕 → 预测掩膜 → Telea 修复”。全部 54 个评价来源和三类绘制样式均已在先前实验中使用；本页是重复回归检查，不是新的盲测，也不代表真实照片上的准确率。</p>
<div class="grid"><div class="card"><div class="number">853 / 853</div><div>替换样本标签与忽略区完全一致</div></div><div class="card"><div class="number">2,684,953</div><div>可见划痕像素，与 R0 完全一致</div></div><div class="card"><div class="number">3,449,569</div><div>模型参数，未增加</div></div><div class="card"><div class="number">0</div><div>新增真实标注</div></div></div>
<h2>检测结果</h2><p>以下为三种固定训练顺序的平均结果，分别使用相同开发集规则选出的工作阈值。召回率按来源平均；精确率为每次重复汇总像素计数后的比值，再对三次求平均。pp 表示百分点。</p><div class="table-wrap"><table><thead><tr><th>指标</th>{''.join('<th>'+NAMES[x]+'</th>' for x in ARMS)}<th>新 A − 常规续训</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>新 A 相对常规续训的 R2 召回差，来源聚类描述性 95% 区间为 [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] 个百分点。该区间没有消除反复使用同一评价集产生的选择偏差。</p>
<h2>是否减少修复误改</h2><p>Telea 半径固定为 3，修复掩膜完全来自检测器。MSE 越低越好，使用 0–255 RGB 数值。旧回归的修复均值包含 648 张注入图；另外 54 张控制图参与检测检查。非注入区指未注入且未忽略的像素，不等于经人工确认没有真实损伤。</p><div class="table-wrap"><table><thead><tr><th>修复误差</th>{''.join('<th>'+NAMES[x]+'</th>' for x in ARMS)}<th>新 A 相对常规续训</th></tr></thead><tbody>{''.join(repairs)}</tbody></table></div>
<h2>预先冻结的判定</h2><p>{escape(decision["decision"])}</p><table><tbody>{checks}</tbody></table>
<h2>这次到底固定了什么</h2><p>从相同的原始第 20 轮权重开始，沿用 571 个训练来源、12 个开发来源、原生 512 像素 RGB 输入、每次 4 轮 / 2,284 次更新。853 个增强位置与旧 A 完全相同，其余输入保持 R0。旧常规续训与旧 A 共 6 个模型使用已冻结结果，通过权重、输入、顺序和日志校验复用，本轮没有重复训练它们。</p>
<p>新 A 保持原始可见标签和忽略区逐像素一致，并按“笔画归属 × 原始净亮暗方向”精确匹配最大 RGB 变化幅度的直方图。在这些限制下，把强度按旧 A 的高斯轮廓重新排列，并使用加性亮暗残差。{pre["changed_jobs"]} 个样本发生外观变化；{pre["redistributed_magnitude_pixels"]:,} 个像素重新分配了变化幅度。像素范围不足时使用容量约束分配，仍保持直方图和标签完全一致。</p>
<p>这固定了可见宽度和所定义的强度分布，没有固定完整 RGB 残差或空间强度相关性；它是去除宽度与强度混杂的组合诊断，不能单独区分二者各自贡献。真实标注没有新增；既有冻结忽略区继续使用。</p><div class="links">{training_examples}</div>
<h2>三次重复与固定阈值补充</h2><p>三次共享相同初始权重和合成样本，仅改变预先冻结的轮内顺序；同次对照顺序相同，不能当作三个独立数据集。新模型训练总耗时 {sum(r["seconds"] for r in runtime):.1f} 秒，每次都完成 2,284 次有效更新。</p>
<table><thead><tr><th>重复</th><th>新 A 阈值</th><th>R2 召回差</th><th>旧细弱召回差</th><th>R2 精确率差</th></tr></thead><tbody>{''.join(order_rows)}</tbody></table>
<details><summary>统一阈值 0.39 的检测结果（不包含修复结论）</summary><table><thead><tr><th>方法</th><th>旧细弱召回</th><th>R2 召回</th><th>R2 精确率</th></tr></thead><tbody>{fixed_rows}</tbody></table></details>
<h2>误差来自哪里</h2><p>这是结果生成后的解释性分解，不用于选模型或选阈值。将各区域平均误差乘以其占全图的像素比例，得到整图误差的可加贡献。下表为新 A 减常规续训，正值表示误差增加。</p><table><thead><tr><th>评价集</th><th>整图</th><th>非注入区贡献</th><th>注入区贡献</th><th>忽略区贡献</th></tr></thead><tbody>{comp_rows}</tbody></table>
<p>另看 54 张未添加合成划痕的控制图：输入与参考图完全一致，检测器选中的区域仍会驱动 Telea。新 A 的额外修复误差在这些图上也存在，所以不能只归因于合成划痕边界变宽。控制图并非新经人工确认的无损照片；此处衡量偏离原图的程度，不能据此给真实损伤下结论。</p><table><thead><tr><th>方法</th><th>54 张图的选中像素数（三次均值）</th><th>整图 MSE（三次均值）</th></tr></thead><tbody>{background_rows}</tbody></table>
<h2>固定照片对照</h2><p>固定历史清单第一个来源，全部 28 个非控制情形，固定第 1 次重复。每张选注入像素最多的 256 像素象限，同分取左上；没有按新模型效果挑图。上排看检测，下排看同一掩膜驱动的 Telea。点击图片可查看原始尺寸。</p>
<div id="filters"><button class="active" data-filter="all">全部 28 组</button><button data-filter="regression">旧合成 12 组</button><button data-filter="additive">加性探针 4 组</button><button data-filter="withheld">R2 绘制 12 组</button></div>{cards}
<h2>保留结果与下一步</h2><p>{escape(decision["next_direction"])}</p><p>三个新端点、全部旧权重和对照均保留。产品默认检测器没有替换。</p><div class="links">{config_links}<a href="../{OLD.name}/index.html">上一轮 A/B 完整对照</a><a href="protocol.json">冻结实验方案</a><a href="preflight.json">样本核查</a><a href="analysis.json">完整指标与来源区间</a><a href="verification.json">核验记录</a><a href="decision_notes.json">判定记录</a><a href="posthoc_repair_error_components.json">误差分解</a><a href="posthoc_uninjected_controls.json">未注入控制图</a></div>
<p class="muted">所有结果均来自本地保存的数据和模型。报告不依赖外部资源。模型输入只包含待修图，不使用标签或参考底图。</p></main>
<script>document.querySelectorAll('#filters button').forEach(b=>b.addEventListener('click',()=>{{document.querySelectorAll('#filters button').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('figure[data-suite]').forEach(f=>f.classList.toggle('hidden',b.dataset.filter!=='all'&&f.dataset.suite!==b.dataset.filter));}}));</script></body></html>'''
    (OUT/"index.html").write_text(page,encoding="utf-8")
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.values=[]
        def handle_starttag(self,tag,attrs):
            self.values.extend(v for k,v in attrs if k in ("src","href") and v)
    links=Links();links.feed(page);checked=[]
    for link in links.values:
        url=urlsplit(link)
        if url.scheme or not url.path:continue
        path=(OUT/unquote(url.path)).resolve();assert path.exists(),path;checked.append(str(path))
    exp.write(OUT/"report_link_check.json",dict(status="passed",local_links=len(checked),all_exist=True,browser_render_tested=False))
    state=exp.read(ROOT/"docs/scratch_detector_iteration.json")
    state["updated"]="2026-10-25"
    state["next_iteration"]=dict(status="completed_geometry_intensity_match",completed_experiment=OUT.name,training_started=True,
        training_complete=True,requires_new_real_annotations=False,passed_candidates=["matched"] if a["passed"] else [],
        report=str(OUT/"index.html"),direction=decision["next_direction"])
    state.setdefault("retained_additional_candidates",[])
    candidate=dict(id=OUT.name,status=decision["retention_status"],use_as_next_main_training_start=False,
        checkpoints=[str(OUT/f"matched_s{s}"/"endpoint.pt") for s in range(1,4)],
        report=str(OUT/"index.html"),results=str(OUT/"analysis.json"),verification=str(OUT/"verification.json"),
        thresholds=a["thresholds"],reason=decision["conclusion"],new_real_annotations=0)
    state["retained_additional_candidates"]=[x for x in state["retained_additional_candidates"] if x["id"]!=OUT.name]+[candidate]
    exp.write(ROOT/"docs/scratch_detector_iteration.json",state)
    exp.write(OUT/"completion.json",dict(status="complete_verified",completed_utc=exp.now(),new_runs=3,updates=6852,
        verified_score_mask_repair_replays=4698,report=str(OUT/"index.html"),report_sha256=exp.sha(OUT/"index.html"),
        analysis_sha256=exp.sha(OUT/"analysis.json"),verification_sha256=exp.sha(OUT/"verification.json"),
        decision_sha256=exp.sha(OUT/"decision_notes.json"),report_script_sha256=exp.sha(__file__),
        new_real_annotations=0,product_default_changed=False,benchmark_previously_seen=True))
    exp.write(OUT/"status.json",dict(status="complete_verified",completed_utc=exp.now()))
    print("REPORT COMPLETE",OUT/"index.html",len(images),"fixed panels;",len(checked),"valid links",flush=True)


if __name__=="__main__":report()
