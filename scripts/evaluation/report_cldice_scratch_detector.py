"""Local verified clDice experiment report with fixed photo and gap examples."""
from __future__ import annotations
from pathlib import Path
from html import escape
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.training import compare_cldice_scratch_detector as exp
from scripts.evaluation import evaluate_cldice_scratch_detector as ev
OUT,OLD=exp.OUT,exp.OLD
NAMES={"control":"同预算常规续训","cldice":"增加 clDice"}
SUITES={"regression":"旧合成回归","additive":"加性探针回归","withheld":"R2 绘制回归","gaps":"固定断口探针"}
LABELS={"faint_recall_plus1pp":"细弱召回增加至少 1 个百分点","positive_in_two_orders":"至少 2/3 次细弱召回增加",
    "development_eligible":"三个开发集工作点合格","fragments_retained":"短碎召回下降不超过 0.5 个百分点",
    "old_classes_retained":"任一旧类别召回下降不超过 1 个百分点","old_precision_retained":"旧合成精确率下降不超过 0.5 个百分点",
    "r2_precision_retained":"R2 精确率下降不超过 0.5 个百分点","telea_all_suites_retained":"四组测试的整图和非注入区 MSE 增加不超过 1%",
    "uninjected_controls_retained":"未注入控制图 MSE 增加不超过 1%","gap_recall_retained":"断口探针召回下降不超过 0.5 个百分点",
    "bridge_rate_retained":"断口桥接率增加不超过 1 个百分点","gap_fill_retained":"断口选中比例增加不超过 0.5 个百分点"}


def overlay(image,mask,color):
    value=image.copy();value[mask]=np.rint(.45*image[mask]+.55*np.asarray(color)).astype(np.uint8);return value


def panels(p):
    rows=exp.read(OUT/"evaluation_inputs.json");sid=p["evaluation"]["confirmation"][0]["source_id"]
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",15);records=[];gap_records=[]
    for row in rows:
        if row["source_id"]!=sid or row["control"]:continue
        image,truth,ignore=ev.e.load_input(row);clean=exp.rgb(row["clean_path"])
        boxes=[(x,y,x+256,y+256) for y in (0,256) for x in (0,256)]
        box=max(boxes,key=lambda b:int(truth[b[1]:b[3],b[0]:b[2]].sum()));x,y,xx,yy=box
        truth_overlay=overlay(overlay(image,truth,(40,220,110)),ignore,(250,180,30))
        values=[("参考底图",clean),("待修图",image),("注入标签：绿／忽略：黄",truth_overlay)];repaired=[]
        for arm in ("control","cldice"):
            folder=(OLD if arm=="control" and row["dataset"]!="gaps" else OUT)/f"{arm}_s1"/row["dataset"]
            mask=exp.gray(folder/"masks"/f'{row["id"]}.png')>0
            values.append((NAMES[arm],overlay(image,mask,(255,65,100))))
            repaired.append(exp.rgb(folder/"repairs"/f'{row["id"]}.png'))
        board=Image.new("RGB",(1280,580),"#17212c");draw=ImageDraw.Draw(board)
        for col,(title,value) in enumerate(values):
            board.paste(Image.fromarray(value[y:yy,x:xx]),(256*col,34));draw.text((256*col+5,8),title,font=font,fill="white")
        for col,value in enumerate(repaired,3):
            board.paste(Image.fromarray(value[y:yy,x:xx]),(256*col,324));draw.text((256*col+5,298),"预测掩膜 → Telea",font=font,fill="white")
        draw.text((8,310),f'{SUITES[row["dataset"]]} / {row["group"]}\n固定来源、固定第 1 次重复\n原生 256 像素裁块，无缩放\n粉红为自动检测区域',font=font,fill="#dce6f1",spacing=8)
        path=OUT/"examples"/f'{row["dataset"]}_{row["group"]}.png';path.parent.mkdir(exist_ok=True);board.save(path)
        records.append(dict(dataset=row["dataset"],group=row["group"],box=box,path=str(path),sha256=exp.sha(path)))
        if row["dataset"]=="gaps":
            g=ev.geometry(row);marked=overlay(truth_overlay,np.any(g["gaps"],axis=0),(60,180,255))
            full=Image.new("RGB",(1536,1090),"#17212c");paint=ImageDraw.Draw(full)
            for col,(title,value) in enumerate((("合成输入",image),values[3],values[4])):
                full.paste(Image.fromarray(value),(512*col,34));paint.text((512*col+8,8),title,font=font,fill="white")
            for col,(title,value) in enumerate((("绿色：注入／蓝色：已知未注入断口",marked),("常规续训 → Telea",repaired[0]),("clDice → Telea",repaired[1]))):
                full.paste(Image.fromarray(value),(512*col,578));paint.text((512*col+8,552),title,font=font,fill="white")
            path=OUT/"examples"/f'full_{row["group"]}.png';full.save(path)
            gap_records.append(dict(group=row["group"],path=str(path),sha256=exp.sha(path)))
    assert len(records)==32 and len(gap_records)==4
    exp.write(OUT/"examples.json",dict(fixed_crops=records,full_gap_views=gap_records))
    return records,gap_records


def report():
    p=exp.check();a=exp.read(OUT/"analysis.json");v=exp.read(OUT/"verification.json");decision=exp.read(OUT/"decision_notes.json")
    assert v["status"]=="passed" and v["analysis_sha256"]==exp.sha(OUT/"analysis.json")
    slices={}
    for arm in ("control","cldice"):
        folder=OLD if arm=="control" else OUT
        repeated=[exp.read(folder/f"{arm}_s{s}/withheld/result.json")["selected"] for s in range(1,4)]
        slices[arm]=dict(groups={g:{k:float(np.mean([r["groups"][g][k] for r in repeated]))
            for k in ("source_macro_recall","precision")} for g in repeated[0]["groups"]},bins=[])
        for i,b in enumerate(repeated[0]["bins"]):
            assert all(r["bins"][i]["positive"]==b["positive"] for r in repeated)
            if b["positive"]:
                slices[arm]["bins"].append(dict(low=b["low"],high=b["high"],positive_pixels_per_order=b["positive"],
                    recall=float(np.mean([r["bins"][i]["tp"]/b["positive"] for r in repeated]))))
    exp.write(OUT/"failure_slice_review.json",dict(post_hoc=True,scope="Descriptive R2 slices; not used for thresholds or frozen decision rules",
        bins_definition="Actual injected max absolute RGB difference, not local background contrast",values=slices,
        result_hashes={i:ds["withheld"] for i,ds in a["result_hashes"].items()}))
    slice_rows=''.join(f'<tr><td>{b["low"]}–{b["high"]-1}</td><td>{b["positive_pixels_per_order"]:,}</td><td>{b["recall"]*100:.2f}%</td><td>{c["recall"]*100:.2f}%</td></tr>'
        for b,c in zip(slices["control"]["bins"],slices["cldice"]["bins"]))
    pictures,gap_pictures=panels(p);rows=[]
    for label,key in (("旧细弱划痕召回","faint_recall"),("旧短碎划痕召回","fragment_recall"),("旧合成整体精确率","old_precision"),
        ("R2 样式召回","r2_recall"),("R2 样式精确率","r2_precision"),("加性探针召回","additive_recall"),
        ("加性探针精确率","additive_precision"),("断口探针召回","gap_recall"),("断口探针精确率","gap_precision")):
        rows.append(f'<tr><td>{label}</td><td>{a["means"]["control"][key]*100:.2f}%</td><td>{a["means"]["cldice"][key]*100:.2f}%</td><td>{a["mean_delta"][key]*100:+.2f} pp</td></tr>')
    rows.append(f'<tr><td>旧支持区附近的非标签选中像素</td><td>{a["means"]["control"]["near_band_fp"]:,.1f}</td><td>{a["means"]["cldice"]["near_band_fp"]:,.1f}</td><td>{a["mean_delta"]["near_band_fp"]/a["means"]["control"]["near_band_fp"]*100:+.2f}%</td></tr>')
    repairs=[]
    for ds,title in SUITES.items():
        for key,label in (("whole_mse","整图"),("normal_mse","未注入且未忽略区域")):
            repairs.append(f'<tr><td>{title} · {label}</td><td>{a["repair_means"]["control"][ds][key]:.5f}</td><td>{a["repair_means"]["cldice"][ds][key]:.5f}</td><td>{a["repair_relative"][ds][key]*100:+.2f}%</td></tr>')
    repairs.append(f'<tr><td>54 张未添加划痕的控制图 · 整图</td><td>{a["means"]["control"]["control_whole_mse"]:.5f}</td><td>{a["means"]["cldice"]["control_whole_mse"]:.5f}</td><td>{a["control_mse_relative"]*100:+.2f}%</td></tr>')
    bridge_rows=[]
    for arm in ("control","cldice"):
        for s in range(1,4):
            ident=f"{arm}_s{s}";b=a["gap_summary"][ident]
            bridge_rows.append(f'<tr><td>{NAMES[arm]} · {s}</td><td>{b["bridged"]} / {b["eligible_tracks"]}</td><td>{b["bridge_rate"]*100:.2f}%</td><td>{b["both_anchor_rate"]*100:.2f}%</td><td>{b["gap_fill_fraction"]*100:.2f}%</td></tr>')
    checks=''.join(f'<tr><td>{LABELS[k]}</td><td class="{"pass" if ok else "fail"}">{"通过" if ok else "未通过"}</td></tr>' for k,ok in {**a["signal"],**a["guardrails"]}.items())
    repeats=''.join(f'<tr><td>{r["seed"]}</td><td>{a["thresholds"]["cldice_s"+str(r["seed"])]:.2f}</td><td>{r["faint_recall"]*100:+.2f} pp</td><td>{r["fragment_recall"]*100:+.2f} pp</td><td>{r["bridge_rate"]*100:+.2f} pp</td></tr>' for r in a["paired"])
    fixed=''.join(f'<tr><td>{SUITES[d]}</td><td>{a["fixed039_detection_only"]["control"][d]["recall"]*100:.2f}%</td><td>{a["fixed039_detection_only"]["cldice"][d]["recall"]*100:.2f}%</td><td>{a["fixed039_detection_only"]["control"][d]["precision"]*100:.2f}%</td><td>{a["fixed039_detection_only"]["cldice"][d]["precision"]*100:.2f}%</td></tr>' for d in SUITES)
    cards=''.join(f'<figure data-suite="{r["dataset"]}"><figcaption>{SUITES[r["dataset"]]} / {escape(r["group"])}</figcaption><a href="examples/{Path(r["path"]).name}" target="_blank"><img loading="lazy" src="examples/{Path(r["path"]).name}" alt="固定裁块的检测与Telea对照"></a></figure>' for r in pictures)
    gap_cards=''.join(f'<figure><figcaption>完整断口图 / {r["group"]}</figcaption><a href="examples/{Path(r["path"]).name}" target="_blank"><img loading="lazy" src="examples/{Path(r["path"]).name}" alt="原生512断口测试"></a></figure>' for r in gap_pictures)
    ci=a["descriptive_source_bootstrap"]["regression_faint"]["ci95"]
    runtimes=[exp.read(OUT/f"cldice_s{s}"/"runtime.json") for s in range(1,4)]
    sources='<a href="https://arxiv.org/abs/2003.07311">clDice 论文</a> · <a href="https://github.com/jocpae/clDice">作者实现</a>'
    configs=''.join(f'<a href="cldice_s{s}_research_detector.json">第 {s} 次重复研究配置</a>' for s in range(1,4))
    page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>clDice 划痕检测对照</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f5f7fa;color:#182535;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1400px;margin:auto;padding:40px 28px}}h1{{font-size:34px;line-height:1.3}}h2{{font-size:24px;margin-top:38px}}.eyebrow{{color:#456278;font-weight:600}}.lead{{font-size:21px}}.note{{background:#eaf0f6;padding:16px 20px;border-radius:10px}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0}}.card{{padding:20px;background:white;border:1px solid #dce3eb;border-radius:12px}}.number{{font-size:29px;font-weight:700}}table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}td,th{{padding:12px 14px;border-bottom:1px solid #dce3eb;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#eaf0f6}}.table-wrap{{overflow:auto}}.pass{{color:#117147}}.fail{{color:#b43b34}}a{{color:#165f9d}}.links{{display:flex;flex-wrap:wrap;gap:10px 20px}}figure{{margin:22px 0;padding:12px;background:white;border:1px solid #dce3eb;border-radius:10px}}figcaption{{font-weight:600;margin-bottom:10px}}img{{display:block;width:100%;height:auto}}button{{padding:9px 16px;margin:5px;background:white;border:1px solid #bbcbd9;border-radius:8px;cursor:pointer}}button.active{{background:#1b4e73;color:white}}.hidden{{display:none}}small{{color:#566b7d}}@media(max-width:800px){{main{{padding:24px 14px}}h1{{font-size:28px}}.grid{{grid-template-columns:repeat(2,1fr)}}td,th{{padding:8px}}}}</style></head><body><main>
<div class="eyebrow">PhotoRevival · 2026-10-25 · 合成划痕检测实验</div><h1>加入细线结构约束后，检测与修复是否改善？</h1><p class="lead">{escape(decision["conclusion"])}</p>
<p class="note">本轮已完成 3 次新训练和 5,994 次检测输出—掩膜—修复复算。流程仍是“照片 → 自动划痕检测 → 预测掩膜 → Telea 修复”。未新增真实标注。既有 54 个评价来源和三类绘制样式重复使用；新增断口几何也使用这些背景，因此不是新的独立来源盲测。</p>
<div class="grid"><div class="card"><div class="number">3,449,569</div><div>模型参数，未增加</div></div><div class="card"><div class="number">6,852</div><div>本轮有效训练更新</div></div><div class="card"><div class="number">216</div><div>固定断口测试输入</div></div><div class="card"><div class="number">0</div><div>新增真实标注</div></div></div>
<h2>检测结果</h2><p>以下为三种冻结训练顺序的平均结果。每次使用原有开发集规则选阈值；召回按来源平均，精确率先汇总像素计数再对三次求平均。pp 为百分点。</p><div class="table-wrap"><table><thead><tr><th>指标</th><th>常规续训</th><th>增加 clDice</th><th>差值</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>细弱召回差的来源聚类描述性 95% 区间为 [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}] 个百分点。这不消除反复使用同一评价集带来的选择偏差。末行统计真值与忽略区的 3 像素方形邻域内、排除真值与忽略区后的选中像素，并对三次训练取平均；它不是完整真实划痕标注下的误检数。</p>
<details><summary>剩余漏检：R2 的实际注入幅度分层</summary><p>这是看完结果后的描述性检查，不参与冻结的判定或阈值选择。幅度为注入前后最大 RGB 通道差，不是相对邻域的视觉对比度。下表按各档像素汇总召回，再对三次训练求平均，与上方按来源平均的召回口径不同。</p><table><thead><tr><th>RGB 变化幅度</th><th>每次评价的真值像素</th><th>常规召回</th><th>clDice 召回</th></tr></thead><tbody>{slice_rows}</tbody></table><p><a href="failure_slice_review.json">完整分层记录</a></p></details>
<h2>修复改动是否可控</h2><p>Telea 半径固定为 3，只使用检测器预测掩膜。MSE 按 0–255 RGB 计算，越低越好；非注入区为未注入且未忽略的区域，不等同于人工确认无损的真实背景。旧回归修复均值包含 648 张注入图，另列 54 张未注入控制图。</p><div class="table-wrap"><table><thead><tr><th>评价集与区域</th><th>常规续训 MSE</th><th>clDice MSE</th><th>相对变化</th></tr></thead><tbody>{''.join(repairs)}</tbody></table></div>
<h2>有没有把断口错误连起来</h2><p>固定 12 或 24 像素未注入断口，亮暗两种方向，每张两条宽度分别为 1、2 像素的轨迹。若预测掩膜在固定局部走廊内连通断口两侧可见锚点，计一次桥接；同时报告两侧锚点都检出的比例，避免漏检造成“没有桥接”的假象。断口带选中比例检查尚未形成完整连接的侵入。几何规则在训练前冻结。</p>
<table><thead><tr><th>方法与重复</th><th>桥接 / 合格轨迹</th><th>桥接率</th><th>两侧锚点检出率</th><th>断口带选中比例</th></tr></thead><tbody>{''.join(bridge_rows)}</tbody></table>
<h2>冻结的判定条件</h2><p>{escape(decision["decision"])}</p><table><tbody>{checks}</tbody></table>
<h2>单因素对照如何实现</h2><p>共用原始第 20 轮权重、571 个训练来源、12 个开发来源、原生 512 RGB 输入和三组固定训练顺序。每次 4 轮、2,284 次更新；全部使用原始 R0 合成输入，没有使用上一轮 A 的绘制方式。三个常规续训对照复用既有冻结权重与结果，并核对全部训练任务顺序和输入。</p>
<p>保留原 BCE/Dice，在有划痕的样本上增加权重 0.2 的前景 clDice，骨架迭代固定 10 次。空前景控制图仍只计算原 BCE。忽略位置不进入损失求和，其预测在骨架运算中作为停止梯度的邻域上下文；没有新增负标签，忽略位置的直接梯度为零。这是部分标注适配，不能把论文的理论结论直接当成当前模型的拓扑保证。参考：{sources}。</p>
<p>独立的骨架运算核对、漏检梯度、错误桥接梯度、忽略区梯度及实际训练接入检查均已通过。三个新模型训练耗时合计 {sum(r["seconds"] for r in runtimes):.1f} 秒，无跳过更新；新增损失不进入部署推理。</p>
<h2>重复结果与阈值补充</h2><p>三次共享初始化和样本，仅轮内顺序不同，不能当成三个独立数据集。下表差值均相对相同顺序的常规续训。</p><table><thead><tr><th>重复</th><th>clDice 阈值</th><th>细弱召回差</th><th>短碎召回差</th><th>桥接率差</th></tr></thead><tbody>{repeats}</tbody></table>
<details><summary>统一阈值 0.39 的检测补充，不包含修复结论</summary><table><thead><tr><th>评价集</th><th>常规召回</th><th>clDice 召回</th><th>常规精确率</th><th>clDice 精确率</th></tr></thead><tbody>{fixed}</tbody></table></details>
<h2>固定照片对照</h2><p>固定历史清单第一个来源，全部 32 个非控制情形，固定第 1 次重复。取注入像素最多的 256 像素象限，同分取左上，不按新模型效果挑图。点击可查看原始尺寸；断口另提供完整 512 像素视图。</p>
<div id="filters"><button data-filter="all" class="active">全部 32 组</button><button data-filter="regression">旧合成</button><button data-filter="additive">加性探针</button><button data-filter="withheld">R2 绘制</button><button data-filter="gaps">断口探针</button></div>{cards}
<details><summary>展开 4 张完整断口图</summary>{gap_cards}</details>
<h2>保留与后续方向</h2><p>{escape(decision["next_direction"])}</p><p>后续结构候选参考：<a href="https://arxiv.org/abs/2307.08388">Dynamic Snake Convolution 论文</a>与<a href="https://github.com/YaoleiQi/DSCNet">作者实现</a>；本轮没有接入或训练该候选。原有权重、三个新端点和完整对照均保留，产品默认没有修改。</p><div class="links">{configs}<a href="protocol.json">冻结方案</a><a href="preflight.json">接入检查</a><a href="analysis.json">完整指标</a><a href="verification.json">核验记录</a><a href="decision_notes.json">判定说明</a><a href="../segformer_geometry_matched_rendering_20261025/index.html">上一轮匹配绘制对照</a></div>
<p><small>本页图像与指标均来自本地实验。真实照片效果仍未由本轮合成评价证明。</small></p></main><script>document.querySelectorAll('#filters button').forEach(b=>b.addEventListener('click',()=>{{document.querySelectorAll('#filters button').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('figure[data-suite]').forEach(f=>f.classList.toggle('hidden',b.dataset.filter!=='all'&&f.dataset.suite!==b.dataset.filter));}}));</script></body></html>'''
    (OUT/"index.html").write_text(page,encoding="utf-8")
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.values=[]
        def handle_starttag(self,tag,attrs):self.values.extend(v for k,v in attrs if k in ("src","href") and v)
    links=Links();links.feed(page);count=0
    for link in links.values:
        url=urlsplit(link)
        if url.scheme or not url.path:continue
        assert (OUT/unquote(url.path)).resolve().exists(),link;count+=1
    exp.write(OUT/"report_link_check.json",dict(status="passed",local_links=count,all_exist=True,browser_render_tested=False))
    state=exp.read(ROOT/"docs/scratch_detector_iteration.json");state["updated"]="2026-10-25"
    state["next_iteration"]=dict(status="completed_cldice_comparison",completed_experiment=OUT.name,training_complete=True,
        requires_new_real_annotations=False,passed_candidates=["cldice"] if a["passed"] else [],report=str(OUT/"index.html"),direction=decision["next_direction"])
    candidate=dict(id=OUT.name,status=decision["retention_status"],use_as_next_main_training_start=False,
        checkpoints=[str(OUT/f"cldice_s{s}"/"endpoint.pt") for s in range(1,4)],report=str(OUT/"index.html"),results=str(OUT/"analysis.json"),
        verification=str(OUT/"verification.json"),thresholds=a["thresholds"],reason=decision["conclusion"],new_real_annotations=0)
    state["retained_additional_candidates"]=[r for r in state.get("retained_additional_candidates",[]) if r["id"]!=OUT.name]+[candidate]
    history=state.setdefault("iteration_history",[])
    for key in ("last_completed_iteration","last_completed_experiment"):
        previous=state.get(key)
        if previous and previous.get("id")!=OUT.name and not any(r.get("id")==previous.get("id") for r in history):
            history.append(previous)
    completed=dict(id=OUT.name,status="completed_verified",verification="passed",report=str(OUT/"index.html"),
        analysis=str(OUT/"analysis.json"),verification_record=str(OUT/"verification.json"),updates=6852,
        new_real_annotations=0,passes_frozen_rules=a["passed"],decision=decision["decision"],
        previous_main_candidate_preserved=True)
    state["last_completed_iteration"]=completed
    state["last_completed_experiment"]=completed
    exp.write(ROOT/"docs/scratch_detector_iteration.json",state)
    exp.write(OUT/"completion.json",dict(status="complete_verified",completed_utc=exp.now(),new_runs=3,updates=6852,
        verified_pipeline_replays=5994,report=str(OUT/"index.html"),report_sha256=exp.sha(OUT/"index.html"),
        analysis_sha256=exp.sha(OUT/"analysis.json"),verification_sha256=exp.sha(OUT/"verification.json"),
        decision_sha256=exp.sha(OUT/"decision_notes.json"),report_script_sha256=exp.sha(__file__),parameters=3449569,
        new_real_annotations=0,product_default_changed=False,benchmark_previously_seen=True))
    exp.write(OUT/"status.json",dict(status="complete_verified",completed_utc=exp.now()))
    print("REPORT COMPLETE",OUT/"index.html",len(pictures),"fixed crops;",len(gap_pictures),"gap views;",count,"valid links",flush=True)


if __name__=="__main__":report()
