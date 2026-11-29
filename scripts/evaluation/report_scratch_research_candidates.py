"""Publish local experiment evidence without changing the product default."""
from __future__ import annotations
from pathlib import Path
import sys
import argparse
import html
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.training import compare_scratch_research_candidates as exp
from scripts.evaluation import evaluate_scratch_research_candidates as evaluation

OUT=exp.OUT
NAMES={"frozen":"原始基线","control":"同预算常规续训","multi_renderer":"A 多绘制合成","local_distance":"B 局部距离损失"}
CHECK_NAMES={"withheld_recall_plus2pp":"新绘制召回至少提高2个百分点","positive_in_two_seeds":"至少2次重复的召回提高",
    "near_band_fp_minus10pct":"邻近边界标注外选中像素至少减少10%","decreased_in_two_seeds":"至少2次重复的边界外选中减少",
    "faint_recall_retained":"细弱召回下降不超过0.5个百分点","development_eligible":"全部开发集工作点合格",
    "fragment_recall_retained":"全部短碎召回下降不超过0.5个百分点","each_class_retained":"任一旧类别召回下降不超过1个百分点",
    "telea_all_datasets_retained":"三个评价集的整图及非注入区修复误差增幅均不超过1%","withheld_precision_retained":"新绘制精确率下降不超过0.5个百分点"}


def mark_started():
    path=ROOT/"docs/scratch_detector_iteration.json"
    state=exp.read(path)
    state["next_iteration"].update(status="implementation_and_preflight_running",execution_authorized=True,
        execution_request="你做了实验了吗，没有的话就开始往下做",experiment=str(OUT.relative_to(ROOT)),
        live_status=str((OUT/"status.json").relative_to(ROOT)))
    exp.write(path,state)


def mean_value(data,arm,dataset,getter,fixed=False):
    ids=["frozen"] if arm=="frozen" else [f"{arm}_s{s}" for s in range(1,4)]
    return float(np.mean([getter(data["per_run"][ident][dataset]["fixed039" if fixed else "selected"]) for ident in ids]))


def error_components(data):
    per_run={}
    for ident in data["selections"]:
        per_run[ident]={}
        for ds in evaluation.DATASETS:
            path=OUT/ident/ds/"result.json";result=exp.read(path);values=[]
            for row in result["records"]:
                if row["control"]:continue
                c=row["points"][str(result["threshold"])]["counts"];r=row["repair"]
                outside=r["normal_mse"]*(c["fp"]+c["tn"])/(512*512)
                injected=r["scratch_mse"]*(c["tp"]+c["fn"])/(512*512)
                ignored=r["whole_mse"]-outside-injected
                assert ignored>=-1e-9
                values.append(dict(whole=r["whole_mse"],outside_injection=outside,injected=injected,ignored=ignored))
            per_run[ident][ds]=dict(means={k:float(np.mean([v[k] for v in values])) for k in values[0]},result_sha256=exp.sha(path))
    means={arm:{ds:{k:float(np.mean([per_run[f"{arm}_s{s}"][ds]["means"][k] for s in range(1,4)])) for k in ("whole","outside_injection","injected","ignored")} for ds in evaluation.DATASETS} for arm in exp.ARMS}
    delta={ds:{k:means["multi_renderer"][ds][k]-means["control"][ds][k] for k in means["control"][ds]} for ds in evaluation.DATASETS}
    result=dict(posthoc=True,used_for_selection=False,definition="Whole-image MSE decomposed by disjoint injection/outside/ignored pixel sets; region mean MSE times region pixel count/262144.",per_run=per_run,three_seed_means=means,A_minus_control=delta)
    exp.write(OUT/"posthoc_repair_error_components.json",result)
    return result


def panels(data):
    inputs=exp.read(OUT/"evaluation_inputs.json");p=exp.check()
    sid=p["evaluation"]["confirmation"][0]["source_id"]
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",15)
    images=[]
    for row in inputs:
        if row["source_id"]!=sid or row["control"]:continue
        image,truth,ignore=evaluation.load_input(row);clean=exp.rgb(row["clean_path"])
        boxes=[(x,y,x+256,y+256) for y in (0,256) for x in (0,256)]
        box=max(boxes,key=lambda b:int(truth[b[1]:b[3],b[0]:b[2]].sum()))
        x,y,xx,yy=box
        truth_overlay=image.copy();truth_overlay[truth]=np.rint(.4*image[truth]+.6*np.array([40,220,110])).astype(np.uint8)
        truth_overlay[ignore]=np.rint(.4*image[ignore]+.6*np.array([250,180,30])).astype(np.uint8)
        board=Image.new("RGB",(1536,580),"#17212c");draw=ImageDraw.Draw(board)
        tiles=[("参考底图",clean),("待修图",image),("已知注入：绿／忽略：黄",truth_overlay)]
        for arm in exp.ARMS:
            ident=f"{arm}_s1";folder=OUT/ident/row["dataset"]
            mask=exp.gray(folder/"masks"/f'{row["id"]}.png')>0
            overlay=image.copy();overlay[mask]=np.rint(.45*image[mask]+.55*np.array([255,65,100])).astype(np.uint8)
            tiles.append((NAMES[arm]+" 检测",overlay))
        for col,(title,arr) in enumerate(tiles):
            board.paste(Image.fromarray(arr[y:yy,x:xx]),(col*256,34));draw.text((col*256+5,8),title,font=font,fill="white")
        for col,arm in enumerate(exp.ARMS,3):
            restored=exp.rgb(OUT/f"{arm}_s1"/row["dataset"]/"repairs"/f'{row["id"]}.png')
            board.paste(Image.fromarray(restored[y:yy,x:xx]),(col*256,324));draw.text((col*256+5,298),NAMES[arm]+" Telea",font=font,fill="white")
        draw.text((8,310),f'{row["dataset"]} / {row["group"]}\n固定来源、固定 seed1\n原生256像素裁块，无缩放',font=font,fill="#dce6f1",spacing=8)
        path=OUT/"examples"/f'{row["dataset"]}_{row["group"]}.png';path.parent.mkdir(exist_ok=True);board.save(path)
        images.append(dict(dataset=row["dataset"],group=row["group"],source_id=sid,box=box,path=str(path),sha256=exp.sha(path)))
    exp.write(OUT/"examples.json",images)
    return images


def report():
    data=exp.read(OUT/"analysis.json");verification=exp.read(OUT/"verification.json")
    assert verification["status"]=="passed"
    components=error_components(data)
    oracle=exp.read(OUT/"posthoc_oracle_repair_diagnostic.json")
    oracle_rows=[];component_rows=[]
    for ds,title in (("regression","旧合成回归"),("additive","旧加性探针"),("withheld","新保留绘制")):
        o=oracle["summary"][ds];v=components["A_minus_control"][ds]
        oracle_rows.append(f'<tr><td>{title}</td><td>{o["input_mse"]:.5f}</td><td>{o["oracle_whole_mse"]:.5f}</td><td>{o["oracle_worse_than_input_cases"]}/{o["cases"]}</td></tr>')
        component_rows.append(f'<tr><td>{title}</td><td>{v["whole"]:+.5f}</td><td>{v["outside_injection"]:+.5f}</td><td>{v["injected"]:+.5f}</td><td>{v["ignored"]:+.5f}</td></tr>')
    a_result=data["comparisons"]["multi_renderer"];b_result=data["comparisons"]["local_distance"]
    a_signal=all(a_result["signal"].values()) and a_result["mean_differences"]["withheld_precision"]>=-.005
    if a_signal and not a_result["passes"]:
        verdict="A的跨绘制收益值得保留，但旧任务或修复误差未守住门槛，不能直接替换当前基线。"
        direction="停止当前A配方直接升级，先诊断其实际可见宽度/强度变化，并准备保持标签几何可比的外观对照；不依据确认结果反复调同一配方。B未达标时暂停当前0.1系数微调。只有独立通过的候选才考虑组合；结构候补仍保留DSConv/clDice。"
    elif any(c["passes"] for c in data["comparisons"].values()):
        verdict="有候选通过本轮预定门槛；结论限于已知合成注入，保留全部种子结果。"
        direction="优先延续独立通过者；仅两者都通过且收益互补时另行注册组合实验。"
    else:
        verdict="本轮两候选均未达到全部预定门槛，保留当前基线和全部研究结果。"
        direction="停止当前配方/系数的小幅调参，先检查失败切片，再考虑DSConv细节分支或clDice候补。"
    exp.write(OUT/"decision_notes.json",dict(verdict=verdict,next_direction=direction,A_cross_renderer_signal_retained=a_signal,
        B_signal_passed=all(b_result["signal"].values()),retention_is_not_product_promotion=True))
    images=panels(data);table=[];fixed=[];detail=[]
    for arm in ("frozen",)+exp.ARMS:
        get=lambda d,f:mean_value(data,arm,d,f)
        r=[NAMES[arm],f'{get("regression",lambda m:m["faint"]["source_macro_recall"])*100:.2f}%',
            f'{get("regression",lambda m:m["fragments"]["source_macro_recall"])*100:.2f}%',
            f'{get("regression",lambda m:m["fragments"]["precision"])*100:.2f}%',
            f'{get("regression",lambda m:m["near_band_fp"]):,.0f}',
            f'{get("additive",lambda m:m["all"]["source_macro_recall"])*100:.2f}%',
            f'{get("withheld",lambda m:m["all"]["source_macro_recall"])*100:.2f}%',
            f'{get("withheld",lambda m:m["all"]["precision"])*100:.2f}%',
            f'{get("regression",lambda m:m["repairs"]["whole_mse"]):.4f}']
        table.append("<tr>"+"".join(f"<td>{v}</td>" for v in r)+"</tr>")
        fget=lambda d,f:mean_value(data,arm,d,f,True)
        fixed.append("<tr>"+"".join(f"<td>{v}</td>" for v in [NAMES[arm],f'{fget("regression",lambda m:m["faint"]["source_macro_recall"])*100:.2f}%',f'{fget("regression",lambda m:m["fragments"]["precision"])*100:.2f}%',f'{fget("withheld",lambda m:m["all"]["source_macro_recall"])*100:.2f}%',f'{fget("withheld",lambda m:m["all"]["precision"])*100:.2f}%'])+"</tr>")
    for arm,c in data["comparisons"].items():
        m=c["mean_differences"]
        ci=c["paired"]["withheld_all"]["ci95"];fci=c["paired"]["regression_faint"]["ci95"]
        checks={**c["signal"],**c["shared_guardrails"]}
        seed_range=c["seed_delta_ranges"]["withheld_recall"]
        detail.append(f'<p>{NAMES[arm]}的新绘制召回差值在3个种子中为 {seed_range[0]*100:+.2f} 至 {seed_range[1]*100:+.2f} 个百分点，{c["seed_directions"]["withheld_recall"]["positive"]}/3 为正；边界外像素数有 {c["seed_directions"]["near_band_fp"]["negative"]}/3 下降。</p>')
        detail.append(f'<section><h2>{NAMES[arm]}：{"通过本轮预定门槛" if c["passes"] else "未通过全部门槛"}</h2><p>相对同预算控制：新绘制召回 {m["withheld_recall"]*100:+.2f} 个百分点（来源配对95%描述区间 {ci[0]*100:+.2f} 至 {ci[1]*100:+.2f}）；精确率 {m["withheld_precision"]*100:+.2f} 个百分点。原细弱召回 {m["faint_recall"]*100:+.2f} 个百分点（{fci[0]*100:+.2f} 至 {fci[1]*100:+.2f}）。邻近边界标注外选中像素 {m["near_band_fraction"]*100:+.2f}%。</p><ul>'+"".join(f'<li>{CHECK_NAMES[k]}：{"通过" if v else "未通过"}</li>' for k,v in checks.items())+'</ul></section>')
    run_rows=[]
    for ident,s in data["selections"].items():
        reg=data["per_run"][ident]["regression"]["selected"];new=data["per_run"][ident]["withheld"]["selected"]
        runtime=exp.read(OUT/ident/"runtime.json")
        run_rows.append(f'<tr><td>{ident}</td><td>{s["threshold"]:.2f}</td><td>{"通过" if s["eligible"] else "未通过"}</td><td>{reg["faint"]["source_macro_recall"]*100:.2f}%</td><td>{new["all"]["source_macro_recall"]*100:.2f}%</td><td>{new["all"]["precision"]*100:.2f}%</td><td>{runtime.get("seconds",0):.1f}</td><td><a href="{ident}_research_detector.json">配置</a></td></tr>')
    repair_rows=[]
    for ds,title in (("regression","旧合成回归"),("additive","旧加性探针"),("withheld","新保留绘制")):
        for arm in ("frozen",)+exp.ARMS:
            whole=mean_value(data,arm,ds,lambda m:m["repairs"]["whole_mse"])
            normal=mean_value(data,arm,ds,lambda m:m["repairs"]["normal_mse"])
            repair_rows.append(f'<tr><td>{title}</td><td>{NAMES[arm]}</td><td>{whole:.5f}</td><td>{normal:.5f}</td></tr>')
    group_tables=[]
    for ds,title in (("regression","12类旧划痕"),("withheld","新绘制的宽度、强度和明暗")):
        rows=[]
        for group in data["per_run"]["frozen"][ds]["selected"]["groups"]:
            label=exp.diagnosis.label(group) if ds=="regression" else group
            cells=[html.escape(label)]
            for arm in ("frozen",)+exp.ARMS:
                r=mean_value(data,arm,ds,lambda m:m["groups"][group]["source_macro_recall"])
                pr=mean_value(data,arm,ds,lambda m:m["groups"][group]["precision"])
                cells.append(f'{r*100:.2f}% / {pr*100:.2f}%')
            rows.append('<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>')
        group_tables.append(f'<details><summary>{title}：逐类召回 / 精确率</summary><div class="scroll"><table><tr><th>类别</th>'+''.join(f'<th>{NAMES[a]}</th>' for a in ("frozen",)+exp.ARMS)+'</tr>'+''.join(rows)+'</table></div></details>')
    distribution=exp.read(OUT/"training_distribution_audit.json")
    r0_area=sum(g["r0_positive_pixels"] for g in distribution["groups"].values())
    r1_area=sum(g["r1_positive_pixels"] for g in distribution["groups"].values())
    gallery=[]
    for ds,title in (("regression","12类旧合成回归"),("additive","4种旧加性探针"),("withheld","12种新保留绘制")):
        gallery.append(f'<details><summary>{title}：固定实例检测与修复</summary>'+"".join(f'<figure><figcaption>{html.escape(r["group"])}</figcaption><a href="examples/{Path(r["path"]).name}"><img loading="lazy" src="examples/{Path(r["path"]).name}" alt="{html.escape(r["group"])} 检测和Telea对照"></a></figure>' for r in images if r["dataset"]==ds)+'</details>')
    source=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>两方案三种子实验 · 划痕检测</title><style>
    body{{margin:0;background:#f4f6f8;color:#182735;font:16px/1.7 "Microsoft YaHei",sans-serif}}main{{max-width:1420px;margin:auto;padding:36px 24px}}h1{{font-size:30px;line-height:1.35}}h2{{font-size:22px}}section,details,.card{{background:white;border:1px solid #dce3e9;border-radius:12px;padding:22px;margin:22px 0}}.muted{{color:#526575}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #dce3e9}}th{{background:#eaf2f5}}a{{color:#006d83}}summary{{cursor:pointer;font-weight:700}}figure{{margin:20px 0}}img{{max-width:100%;height:auto}}figcaption{{font-weight:700}}code{{word-break:break-all}}li{{margin:4px 0}}</style><main>
    <p class="muted">PhotoRevival · 2026-10-25 · 本地实验</p><h1>多绘制合成与局部距离损失：9次匹配训练结果</h1>
    <p>已完成9次训练，共20,556次更新；每个方案3个优化随机种子。模型仍为3,449,569参数，推理结构不变。流程保持“自动检测 → 预测掩膜 → Telea半径3”。</p>
    <div class="card"><b>{verdict}</b><p>{direction}</p></div>
    <div class="card"><b>证据范围</b><p>571训练来源、12开发来源、54历史确认来源隔离。所有阈值先在开发集冻结，再评价702个旧输入、216个旧加性探针和648个新绘制输入。三种子共享合成任务，仅每轮训练顺序不同；同一种子下三组顺序完全匹配。网络未启用随机失活，因此在训练前修正了原计划，避免把只改种子但过程不变的重复当成随机性检验。54来源已反复使用，且底图可能有未标原生破损；以下数字只衡量已知注入，不等于真实照片准确率。</p></div>
    <section><h2>各自开发集阈值下的结果</h2><p>候选与控制为3种子均值；精确率先每种子汇总像素再平均；召回先按来源汇总再平均。原始基线固定阈值0.39。</p><div class="scroll"><table><tr><th>组别</th><th>细弱召回</th><th>短碎召回</th><th>短碎精确率</th><th>边界外选中像素</th><th>旧探针召回</th><th>新绘制召回</th><th>新绘制精确率</th><th>旧集Telea MSE</th></tr>{''.join(table)}</table></div></section>
    {''.join(detail)}
    <section><h2>固定Telea修复误差</h2><p>越低越好，RGB像素范围0–255。非注入区排除可见真值和不可见注入忽略区，但原照片本身仍可能有未标破损。这衡量模型对参考底图的偏离，不是真实修复质量评分。</p><div class="scroll"><table><tr><th>评价集</th><th>组别</th><th>整图MSE</th><th>非注入区MSE</th></tr>{''.join(repair_rows)}</table></div></section>
    <section><h2>事后诊断：修复误差增加在哪里</h2><p>下表将A相对常规续训的整图误差变化，按已知注入、注入外和忽略区精确拆分；区域误差先按像素数量折算成整图贡献，再取平均。此诊断未参与选阈值或修改门槛。</p><div class="scroll"><table><tr><th>评价集</th><th>整图变化</th><th>注入外贡献</th><th>注入内贡献</th><th>忽略区贡献</th></tr>{''.join(component_rows)}</table></div><p>另用已知合成掩膜运行同一Telea，检查修复本身的代价。它是诊断参考，不是自动检测结果，也不是数学意义上的性能上限；正式结果仍全部使用自动掩膜。</p><div class="scroll"><table><tr><th>评价集</th><th>未修复输入MSE</th><th>已知掩膜Telea MSE</th><th>已知掩膜仍变差的样本</th></tr>{''.join(oracle_rows)}</table></div><p><a href="posthoc_repair_error_components.json">误差拆分数据</a> · <a href="posthoc_oracle_repair_diagnostic.json">已知掩膜诊断记录</a></p></section>
    <section><h2>分类别检查</h2><p>每格依次为召回率 / 精确率。新绘制标识中 w 为名义宽度、d 为加性RGB峰值，bright/dark 表示主峰明暗。</p>{''.join(group_tables)}</section>
    <section><h2>统一阈值0.39补充检查</h2><p>仅比较检测，不用此阈值重新选择权重。修复评价采用各自冻结工作点。</p><div class="scroll"><table><tr><th>组别</th><th>细弱召回</th><th>短碎精确率</th><th>新绘制召回</th><th>新绘制精确率</th></tr>{''.join(fixed)}</table></div></section>
    <section><h2>逐次运行记录</h2><div class="scroll"><table><tr><th>运行</th><th>阈值</th><th>开发门槛</th><th>细弱召回</th><th>新绘制召回</th><th>新绘制精确率</th><th>训练秒数</th><th>研究配置</th></tr>{''.join(run_rows)}</table></div></section>
    <section><h2>固定原像素实例</h2><p>同一预定来源、全部任务、seed1；不是最优种子或按预测挑图。绿色为已知注入，黄色为不可见注入忽略区，红色为预测。256像素裁块取真值最多象限，同分取左上。点击图片可按原像素查看。</p>{''.join(gallery)}</section>
    <section><h2>实现与复核</h2><p>旧长线训练图实际混合3–8条笔画，A按实际组成分层，每层约半数改为高斯加性绘制。旧图逐像素复现；A标签随真实像素变化重算；B完整沿用控制输入，仅增加0.1局部距离项。已有冻结忽略区保留，无新增真实标注。</p><p>A替换的853个任务中，可见注入像素由{r0_area:,}增加到{r1_area:,}（{r1_area/r0_area:.2f}倍）。路径和名义宽度相同，但高斯边缘扩大实际可见范围。因此A检验的是整套合成配方，不能将变化单独归因于外观多样性。<a href="training_distribution_audit.json">查看分布核查</a>。</p><p>复核了{verification["training_update_checks"]:,}条更新记录、{verification["input_checks"]:,}个评价输入和{verification["full_pipeline_replays"]:,}次完整检测—Telea输出；{verification["baseline_scores_exact"]}份基线分数与历史结果逐像素一致；10个配置均通过独立检测入口检查。</p><p>来源配对区间由54来源聚类重采样2,000次得到，描述当前队列差异，不能消除反复查看同一来源的限制。产品默认未变更。</p><p><a href="analysis.json">完整指标、逐类结果与区间</a> · <a href="verification.json">复核记录</a> · <a href="protocol.json">冻结训练协议</a> · <a href="evaluation_protocol.json">冻结评价协议</a> · <a href="preflight.json">输入预检查</a></p></section></main></html>'''
    (OUT/"index.html").write_text(source,encoding="utf-8")
    state_path=ROOT/"docs/scratch_detector_iteration.json";state=exp.read(state_path)
    state["last_completed_experiment"]=dict(id=OUT.name,status="completed_verified",report=str((OUT/"index.html").relative_to(ROOT)),
        analysis=str((OUT/"analysis.json").relative_to(ROOT)),verification=str((OUT/"verification.json").relative_to(ROOT)),
        updates=20556,new_real_annotations=0,decisions={a:dict(passes=c["passes"],deltas=c["mean_differences"]) for a,c in data["comparisons"].items()})
    state.setdefault("retained_research_experiments",[])
    if not any(r.get("id")==OUT.name for r in state["retained_research_experiments"]):
        state["retained_research_experiments"].append(dict(id=OUT.name,checkpoints=[str((OUT/r["id"]/"endpoint.pt").relative_to(ROOT)) for r in exp.runs()],
            reason="保留全部3种子结果及局部收益/退步，不挑选最优种子冒充总体升级。"))
    passed=[a for a,c in data["comparisons"].items() if c["passes"]]
    state["next_iteration"]=dict(status="awaiting_next_direction_after_completed_comparison",requires_new_real_annotations=False,
        completed_experiment=OUT.name,passed_candidates=passed,training_started=False,
        retained_cross_renderer_candidate="multi_renderer" if a_signal else None,
        direction=direction)
    exp.write(state_path,state)
    doc=ROOT/"docs/scratch_detection.md";text=doc.read_text(encoding="utf-8")
    heading="## 2026-10-25：调研方案的九次匹配实验"
    if heading not in text:
        lines=["",heading,"",f"完成常规续训、多绘制合成、局部距离损失各3次训练，每次4轮、2284更新，总20556更新。原生512 RGB，3,449,569参数不变；无新增真实标注，先检测再固定Telea3。",
            "",f"完整结果与预检查：`{(OUT/'index.html').relative_to(ROOT).as_posix()}`；协议、分析、复核均保存在同目录。"]
        for arm,c in data["comparisons"].items():
            m=c["mean_differences"]
            lines += ["",f"{NAMES[arm]}：新绘制召回相对同预算控制{m['withheld_recall']*100:+.2f}个百分点，精确率{m['withheld_precision']*100:+.2f}个百分点；细弱召回{m['faint_recall']*100:+.2f}个百分点，邻近标注外选中像素{m['near_band_fraction']*100:+.2f}%；预定门槛{'全部通过' if c['passes'] else '未全部通过'}。"]
        lines += ["","所有9个端点保留。阈值仅由12开发来源选择，全部冻结后评价54历史来源；新绘制方式不等于新来源盲测，不能宣称真实准确率。旧训练长线是混合笔画图，实施时按实际笔画组成分层，修正了研究计划将其描述成单类的假设。",""]
        lines += [verdict,"",direction,""]
        doc.write_text(text+"\n".join(lines),encoding="utf-8")
    exp.write(OUT/"completion.json",dict(status="completed_verified",completed_utc=exp.now(),report=str(OUT/"index.html"),
        analysis_sha256=exp.sha(OUT/"analysis.json"),verification_sha256=exp.sha(OUT/"verification.json"),report_sha256=exp.sha(OUT/"index.html"),
        all9_checkpoints_retained=True,product_default_changed=False,browser_render_tested=False,
        current_entrypoints=dict(training="scripts/training/compare_scratch_research_candidates.py all",verification="scripts/evaluation/finish_scratch_candidate_outputs.py finalize",report="scripts/evaluation/finish_scratch_candidate_outputs.py report"),
        serialization_note="The frozen evaluator is unchanged; the finish wrapper converts numpy scalar decisions only when writing JSON. See serialization_fix.json."))
    exp.write(OUT/"status.json",dict(status="completed_verified",confirmation_opened=True,completed_utc=exp.now()))
    print("REPORT",OUT/"index.html",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("started","report"));args=parser.parse_args()
    {"started":mark_started,"report":report}[args.stage]()
