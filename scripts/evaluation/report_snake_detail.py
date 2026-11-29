"""Verified native-resolution structure comparison with fixed photo panels."""
from pathlib import Path
from html import escape
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.evaluation import evaluate_snake_detail as ev
exp=ev.exp;OUT=exp.OUT
NAMES={"control":"原模型常规续训","conv":"普通卷积分支","snake":"DSConv 分支"}
SUITES={"regression":"旧合成","additive":"加性探针","withheld":"R2 绘制","gaps":"断口探针"}


def overlay(image,mask,color):
    value=image.copy();value[mask]=np.rint(.45*image[mask]+.55*np.asarray(color)).astype(np.uint8);return value


def panels(p):
    sid=p["evaluation"]["confirmation"][0]["source_id"];records=[];full_records=[];font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",15)
    for row in exp.read(OUT/"evaluation_inputs.json"):
        if row["source_id"]!=sid or row["control"]:continue
        image,truth,ignore=ev.e.load_input(row);clean=exp.rgb(row["clean_path"])
        boxes=[(x,y,x+256,y+256) for y in (0,256) for x in (0,256)]
        box=max(boxes,key=lambda b:int(truth[b[1]:b[3],b[0]:b[2]].sum()));x,y,xx,yy=box
        labels=overlay(overlay(image,truth,(40,220,110)),ignore,(250,180,30))
        values=[("参考底图",clean),("待修图",image),("标签：绿／忽略：黄",labels)];repairs=[]
        for arm in ev.ARMS:
            folder=ev.result_path(arm,1,row["dataset"]);mask=exp.gray(folder/"masks"/f'{row["id"]}.png')>0
            values.append((NAMES[arm],overlay(image,mask,(255,65,100))))
            repairs.append(exp.rgb(folder/"repairs"/f'{row["id"]}.png'))
        board=Image.new("RGB",(1536,580),"#17212c");draw=ImageDraw.Draw(board)
        for col,(title,value) in enumerate(values):
            board.paste(Image.fromarray(value[y:yy,x:xx]),(256*col,34));draw.text((256*col+5,8),title,font=font,fill="white")
        for col,value in enumerate(repairs,3):
            board.paste(Image.fromarray(value[y:yy,x:xx]),(256*col,324));draw.text((256*col+5,298),"预测掩膜 → Telea",font=font,fill="white")
        draw.text((8,310),f'{SUITES[row["dataset"]]} / {row["group"]}\n固定来源与第 1 次训练\n原生 256 像素裁块，无缩放\n粉红为自动检测区域',font=font,fill="#dce6f1",spacing=8)
        path=OUT/"examples"/f'{row["dataset"]}_{row["group"]}.png';path.parent.mkdir(exist_ok=True);board.save(path)
        records.append(dict(dataset=row["dataset"],group=row["group"],box=box,path=str(path),sha256=exp.sha(path)))
        if row["dataset"]=="gaps":
            label=overlay(labels,np.any(ev.gap_eval.geometry(row)["gaps"],axis=0),(60,180,255))
            full=Image.new("RGB",(2048,1090),"#17212c");d=ImageDraw.Draw(full)
            for col,(title,value) in enumerate([("合成输入",image)]+values[3:]):
                full.paste(Image.fromarray(value),(512*col,34));d.text((512*col+8,8),title,font=font,fill="white")
            for col,(title,value) in enumerate([("绿：注入／蓝：未注入断口",label)]+[(NAMES[arm]+" → Telea",value) for arm,value in zip(ev.ARMS,repairs)]):
                full.paste(Image.fromarray(value),(512*col,578));d.text((512*col+8,552),title,font=font,fill="white")
            path=OUT/"examples"/f'full_{row["group"]}.png';full.save(path);full_records.append(dict(group=row["group"],path=str(path),sha256=exp.sha(path)))
    assert len(records)==32 and len(full_records)==4
    exp.write(OUT/"examples.json",dict(fixed_crops=records,full_gap_views=full_records));return records,full_records


def report():
    p=exp.check();a=exp.read(OUT/"analysis.json");v=exp.read(OUT/"verification.json");decision=exp.read(OUT/"decision_notes.json");pre=exp.read(OUT/"preflight.json")
    assert v["status"]=="passed" and v["analysis_sha256"]==exp.sha(OUT/"analysis.json")
    pictures,gap_pictures=panels(p)
    activity=exp.read(OUT/"adapter_activity.json")
    snake_activity=[r for r in activity["records"] if r["arm"]=="snake"]
    residual_range=[min(r["stats"]["relative_feature_rms"] for r in snake_activity),max(r["stats"]["relative_feature_rms"] for r in snake_activity)]
    offset_range=[min(r["stats"]["mean_absolute_offset_step_pixels"] for r in snake_activity),max(r["stats"]["mean_absolute_offset_step_pixels"] for r in snake_activity)]
    configs=''.join(f'<a href="{r["id"]}_research_detector.json">{NAMES[r["arm"]]} · {r["id"][-1]} 配置</a>' for r in p["runs"])
    def cells(values):return ''.join(f'<td>{s}</td>' for s in values)
    detection=[]
    for title,key in (("细弱划痕召回","faint_recall"),("短碎划痕召回","fragment_recall"),("旧合成精确率","old_precision"),
        ("R2 样式召回","r2_recall"),("R2 样式精确率","r2_precision"),("加性探针召回","additive_recall"),("加性探针精确率","additive_precision"),
        ("断口探针召回","gap_recall"),("断口探针精确率","gap_precision")):
        detection.append('<tr>'+cells([title]+[f'{a["means"][arm][key]*100:.2f}%' for arm in ev.ARMS])+f'<td>{a["comparisons"]["snake_vs_conv"]["delta"][key]*100:+.2f} pp</td></tr>')
    repairs=[]
    for ds in ev.DATASETS:
        for key,title in (("whole_mse","整图"),("normal_mse","非注入区")):
            repairs.append('<tr>'+cells([SUITES[ds]+" · "+title]+[f'{a["repair_means"][arm][ds][key]:.5f}' for arm in ev.ARMS])+f'<td>{a["comparisons"]["snake_vs_conv"]["repair_relative"][ds][key]*100:+.2f}%</td></tr>')
    repairs.append('<tr>'+cells(["54 张未注入控制图"]+[f'{a["means"][arm]["control_whole_mse"]:.5f}' for arm in ev.ARMS])+f'<td>{a["comparisons"]["snake_vs_conv"]["control_mse_relative"]*100:+.2f}%</td></tr>')
    bridge_rows=[]
    for arm in ev.ARMS:
        for s in range(1,4):
            g=a["gap_summary"][f"{arm}_s{s}"]
            bridge_rows.append('<tr>'+cells([NAMES[arm]+f" · {s}",f'{g["bridged"]}/{g["eligible_tracks"]}',f'{g["both_anchor_rate"]*100:.2f}%',f'{g["gap_fill_fraction"]*100:.2f}%'])+'</tr>')
    repeats=[]
    for s in range(1,4):
        for arm in ("conv","snake"):
            r=a["per_run"][f"{arm}_s{s}"]
            repeats.append('<tr>'+cells([NAMES[arm]+f" · {s}",f'{a["thresholds"][f"{arm}_s{s}"]:.2f}',f'{r["faint_recall"]*100:.3f}%',f'{r["r2_recall"]*100:.3f}%'])+'</tr>')
    gates=[]
    labels=dict(eligible="开发集工作点",fragments="短碎召回",old_classes="旧类别召回",old_precision="旧合成精确率",r2_precision="R2 精确率",additive_precision="加性精确率",repair="四组修复误差",uninjected_controls="未注入控制图",gap_recall="断口召回",bridges="完整错误桥接",gap_fill="断口选中比例")
    for key,c in a["comparisons"].items():
        name={"conv_vs_control":"普通卷积 / 原模型","snake_vs_control":"DSConv / 原模型","snake_vs_conv":"DSConv / 普通卷积"}[key]
        failures=[labels[k] for k,ok in c["guardrails"].items() if not ok]
        gates.append('<tr>'+cells([name,"通过" if all(c["signal"].values()) else "未通过","通过" if not failures else "未通过："+"、".join(failures),"通过" if c["passes"] else "未通过"])+'</tr>')
    resources=[]
    for arm in ("baseline","conv","snake"):
        r=pre["resources"][arm];extra=r["parameters"]-p["model_parameters"]["baseline"]
        resources.append('<tr>'+cells([NAMES.get(arm,"原模型"),f'{r["parameters"]:,}',f'{extra:+,}',f'{1000*r["inference_seconds_per_native512"]:.2f} ms'])+'</tr>')
    fixed=[]
    for ds in ev.DATASETS:
        fixed.append('<tr>'+cells([SUITES[ds]]+[f'{a["fixed039_detection_only"][arm][ds]["recall"]*100:.2f}% / {a["fixed039_detection_only"][arm][ds]["precision"]*100:.2f}%' for arm in ev.ARMS])+'</tr>')
    cards=''.join(f'<figure data-suite="{r["dataset"]}"><figcaption>{SUITES[r["dataset"]]} / {escape(r["group"])}</figcaption><a href="examples/{Path(r["path"]).name}" target="_blank"><img loading="lazy" src="examples/{Path(r["path"]).name}" alt="固定原像素检测与Telea对照"></a></figure>' for r in pictures)
    gap_cards=''.join(f'<figure><figcaption>完整断口图 / {r["group"]}</figcaption><a href="examples/{Path(r["path"]).name}" target="_blank"><img loading="lazy" src="examples/{Path(r["path"]).name}" alt="完整512断口视图"></a></figure>' for r in gap_pictures)
    head='<thead><tr><th>指标</th><th>原模型续训</th><th>普通卷积分支</th><th>DSConv 分支</th><th>DSConv 相对普通卷积</th></tr></thead>'
    page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DSConv 细节分支对照</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f7fa;color:#182535;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1500px;margin:auto;padding:40px 28px}}h1{{font-size:34px;line-height:1.3}}h2{{font-size:24px;margin-top:38px}}.lead{{font-size:21px}}.note{{background:#eaf0f6;padding:16px 20px;border-radius:10px}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0}}.card{{padding:20px;background:white;border:1px solid #dce3eb;border-radius:12px}}.number{{font-size:29px;font-weight:700}}table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}td,th{{padding:12px 14px;border-bottom:1px solid #dce3eb;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#eaf0f6}}.table-wrap{{overflow:auto}}a{{color:#165f9d}}.links{{display:flex;flex-wrap:wrap;gap:10px 20px}}figure{{margin:22px 0;padding:12px;background:white;border:1px solid #dce3eb;border-radius:10px}}figcaption{{font-weight:600;margin-bottom:10px}}img{{display:block;width:100%;height:auto}}button{{padding:9px 16px;margin:5px;background:white;border:1px solid #bbcbd9;border-radius:8px;cursor:pointer}}button.active{{background:#1b4e73;color:white}}.hidden{{display:none}}small{{color:#566b7d}}@media(max-width:800px){{main{{padding:24px 14px}}h1{{font-size:28px}}.grid{{grid-template-columns:repeat(2,1fr)}}td,th{{padding:8px}}}}</style></head><body><main>
<div>PhotoRevival · 2026-10-25 · 结构对照</div><h1>适应细长曲线的卷积，能否改善划痕检测？</h1><p class="lead">{escape(decision["conclusion"])}</p>
<p class="note">已完成六次新训练和 10,692 个预测案例的重新推理、掩膜及 Telea 修复复核。沿用 571 个训练、12 个开发和 54 个历史评价来源，无新增真实标注。四组评价均已在前轮使用，因此属于历史回归测试，不是新的独立来源盲测。</p>
<div class="grid"><div class="card"><div class="number">6</div><div>两种结构，各三次训练</div></div><div class="card"><div class="number">13,704</div><div>有效训练更新</div></div><div class="card"><div class="number">+3,860</div><div>DSConv 新增参数，约 0.11%</div></div><div class="card"><div class="number">0</div><div>新增真实标注</div></div></div>
<h2>检测结果</h2><p>每组对三次训练取平均。召回先按来源汇总，精确率先汇总像素计数。阈值仅使用开发集原规则选择；pp 表示百分点。</p><div class="table-wrap"><table>{head}<tbody>{''.join(detection)}</tbody></table></div>
<h2>预测掩膜交给 Telea 后的结果</h2><p>Telea 半径固定为 3。MSE 以 0–255 RGB 计，越低越好；非注入区排除注入真值与已有忽略区，不等同于人工确认完好的真实背景。修复使用各模型选定阈值的自动掩膜。</p><div class="table-wrap"><table>{head}<tbody>{''.join(repairs)}</tbody></table></div>
<h2>预先固定的判定</h2><p>{escape(decision["decision"])}</p><p>主要目标：DSConv 细弱召回比原模型增加至少 1 个百分点，同时比普通卷积分支增加至少 0.5 个百分点；相对两者都需至少 2/3 次方向为正。短碎、旧类别、三类精确率、修复误差与断口指标共同限制退步。</p><table><thead><tr><th>比较</th><th>主要收益</th><th>保护条件</th><th>综合判定</th></tr></thead><tbody>{''.join(gates)}</tbody></table>
<h2>断口是否被错误连通</h2><p>216 个固定输入，断口宽 12 或 24 像素，每图两条轨迹。完整桥接指局部预测连通两端可见锚点；两端检出率帮助识别因漏检而没有桥接的情形。断口选中比例还反映不完整侵入。</p><table><thead><tr><th>模型与训练</th><th>桥接 / 合格轨迹</th><th>两端检出</th><th>断口选中</th></tr></thead><tbody>{''.join(bridge_rows)}</tbody></table>
<h2>参数与计算代价</h2><table><thead><tr><th>结构</th><th>总参数</th><th>增加</th><th>原生512推理</th></tr></thead><tbody>{''.join(resources)}</tbody></table><p>速度是训练前同一输入、预热后 12 次的单次预检查均值，未包含文件读取或 Telea，也不是严格的性能基准。训练在本机 GPU 上进行。</p>
<h2>结构与公平性</h2><p>保留已有 SegFormer-B0、原生 RGB 细节路径与解码器，在全分辨率细节特征后增加残差分支。普通卷积使用两层 3×3；DSConv 使用横竖各 7 个采样点，中心固定，垂直方向位移从中心累积。两组输出投影初始化为零，因此训练前与原模型输出完全一致。</p>
<p>两个分支新增参数分别为 3,768 和 3,860，相差 92。全部沿用同一起点、2,284 个 R0 输入、4 轮预算、原 BCE/Dice、控制图与忽略区、优化器和学习率；没有叠加 clDice 或更换合成外观。既有原模型续训对照复用冻结端点，全部样本顺序与输入核对。本对照测试完整分支设计；两种分支的感受野形状也不同，不能把差异单独归因于可变采样。</p>
<p>这是 <a href="https://arxiv.org/abs/2307.08388">DSConv</a> 的局部适配，参考<a href="https://github.com/YaoleiQi/DSCNet">作者实现</a>，不是完整 DSCNet：仅预测有效垂直位移，采用共享偏移预测、GroupNorm/GELU 和残差接入。独立双线性采样、零位移卷积等价、解析梯度与原生512前后向检查通过。CUDA 采样反向可能存在非确定性；三次共享数据与初始化，不是三个独立数据集。固定的短期续训不能证明该结构在其他预算下的上限。</p>
<details><summary>补充检查：新增分支是否实际发挥作用</summary><p>在第 1 次训练端点的五个固定训练样本上，DSConv 每步偏移绝对值的均值为 {offset_range[0]:.2f}–{offset_range[1]:.2f} 像素，新增特征的均方根幅度相当于原细节特征的 {residual_range[0]*100:.2f}%–{residual_range[1]*100:.2f}%。将该已训练分支的输出临时置零，会改变部分预测，说明它不是未生效的空分支。这只是训练样本上的机制检查，不是独立训练的消融对照，也不参与主要效果判定。<a href="adapter_activity.json">查看完整记录</a>。</p></details>
<details><summary>逐次结果与统一阈值补充</summary><table><thead><tr><th>训练</th><th>阈值</th><th>细弱召回</th><th>R2 召回</th></tr></thead><tbody>{''.join(repeats)}</tbody></table><p>以下统一阈值 0.39，只报告“召回 / 精确率”，不作修复结论。</p><table><thead><tr><th>评价集</th><th>原模型</th><th>普通卷积</th><th>DSConv</th></tr></thead><tbody>{''.join(fixed)}</tbody></table></details>
<h2>固定照片对照</h2><p>历史清单第一个来源，全部 32 个非控制情形，第 1 次训练。选择注入像素最多的 256 像素象限，同分取左上，不按新模型表现挑图。点击可查看原始尺寸。</p><div id="filters"><button data-filter="all" class="active">全部 32 组</button><button data-filter="regression">旧合成</button><button data-filter="additive">加性探针</button><button data-filter="withheld">R2</button><button data-filter="gaps">断口</button></div>{cards}<details><summary>展开 4 张完整断口图</summary>{gap_cards}</details>
<h2>保留与下一步</h2><p>{escape(decision["next_direction"])}</p><p>六个新权重、配置及完整结果已保留，产品默认未修改。这些合成结果不能直接当成真实照片准确率。</p><div class="links">{configs}<a href="analysis.json">完整指标与配对区间</a><a href="verification.json">核验记录</a><a href="protocol.json">冻结方案</a><a href="preflight.json">结构接入检查</a><a href="decision_notes.json">判定说明</a><a href="execution_notes.json">执行与归因范围</a><a href="../segformer_cldice_comparison_20261025/index.html">上一轮 clDice 对照</a></div><p><small>保存全部掩膜、指标和完整分数摘要；固定来源另存完整浮点分数与修复图。全部案例从保存权重重新推理，逐张核对分数摘要、掩膜和修复指标。</small></p></main><script>document.querySelectorAll('#filters button').forEach(b=>b.addEventListener('click',()=>{{document.querySelectorAll('#filters button').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('figure[data-suite]').forEach(f=>f.classList.toggle('hidden',b.dataset.filter!=='all'&&f.dataset.suite!==b.dataset.filter));}}));</script></body></html>'''
    (OUT/"index.html").write_text(page,encoding="utf8")
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.links=[]
        def handle_starttag(self,tag,attrs):self.links.extend(v for k,v in attrs if k in ("src","href") and v)
    links=Links();links.feed(page);count=0
    for link in links.links:
        u=urlsplit(link)
        if u.scheme or not u.path:continue
        assert (OUT/unquote(u.path)).resolve().exists(),link;count+=1
    exp.write(OUT/"report_link_check.json",dict(status="passed",local_links=count,browser_render_tested=False))
    state=exp.read(ROOT/"docs/scratch_detector_iteration.json");history=state.setdefault("iteration_history",[])
    for key in ("last_completed_iteration","last_completed_experiment"):
        previous=state.get(key)
        if previous and previous.get("id")!=OUT.name and not any(r.get("id")==previous.get("id") for r in history):history.append(previous)
    completed=dict(id=OUT.name,status="completed_verified",report=str(OUT/"index.html"),analysis=str(OUT/"analysis.json"),verification=str(OUT/"verification.json"),
        updates=13704,new_real_annotations=0,decision=decision["decision"],snake_passes=a["snake_passes"],previous_main_candidate_preserved=True)
    state["last_completed_iteration"]=completed;state["last_completed_experiment"]=completed
    state["next_iteration"]=dict(status="completed_snake_detail_comparison",completed_experiment=OUT.name,requires_new_real_annotations=False,direction=decision["next_direction"])
    candidate=dict(id=OUT.name,status=decision["retention_status"],use_as_next_main_training_start=False,checkpoints=[str(OUT/r["id"]/"endpoint.pt") for r in p["runs"]],
        report=str(OUT/"index.html"),results=str(OUT/"analysis.json"),thresholds=a["thresholds"],reason=decision["conclusion"],new_real_annotations=0)
    state["retained_additional_candidates"]=[r for r in state.get("retained_additional_candidates",[]) if r["id"]!=OUT.name]+[candidate];state["updated"]="2026-10-25"
    exp.write(ROOT/"docs/scratch_detector_iteration.json",state)
    exp.write(OUT/"completion.json",dict(status="complete_verified",completed_utc=exp.now(),new_runs=6,updates=13704,verified_checkpoint_pipeline_replays=10692,
        report=str(OUT/"index.html"),report_sha256=exp.sha(OUT/"index.html"),analysis_sha256=exp.sha(OUT/"analysis.json"),verification_sha256=exp.sha(OUT/"verification.json"),
        decision_sha256=exp.sha(OUT/"decision_notes.json"),report_script_sha256=exp.sha(__file__),parameters=p["model_parameters"],new_real_annotations=0,product_default_changed=False))
    exp.write(OUT/"status.json",dict(status="complete_verified",completed_utc=exp.now()));print("REPORT COMPLETE",OUT/"index.html",count,"links",flush=True)


if __name__=="__main__":report()
