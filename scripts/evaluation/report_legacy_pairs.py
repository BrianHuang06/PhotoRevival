"""Audit the frozen existing-pair experiment and build its local viewer."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'artifacts/evaluations/legacy_pair_repair_20260915'
MODES = ('current', 'single_hard')
LABELS = {'input':'不修复', 'current':'当前方案', 'single_hard':'单图难例方案'}
SEEDS = (42, 123)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def rgb(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def rel(path):
    return Path(path).relative_to(OUT).as_posix()


def preview():
    p = read(OUT/'protocol.json')
    rows = read(OUT/'records.json')
    lookup = {(r['sample_id'],r['mode'],r['seed']):r for r in rows}
    (OUT/'comparisons').mkdir(exist_ok=True)
    made = []
    for s in p['samples']:
        for seed in SEEDS:
            f = OUT/'comparisons'/f'{s["sample_id"]}_seed{seed}.jpg'
            if f.exists() or not all((s['sample_id'],m,seed) in lookup for m in MODES):
                continue
            panels = [rgb(s['crop_input_path']), rgb(s['clean_path'])]
            panels += [rgb(lookup[s['sample_id'],m,seed]['roi_path']) for m in MODES]
            canvas = Image.new('RGB', (1060,1140), '#f2f1eb')
            draw = ImageDraw.Draw(canvas)
            for i,(panel,title) in enumerate(zip(panels,('Degraded input','Paired reference','Current mask repair','Single-image hard-negative repair'))):
                x,y = (i%2)*530,(i//2)*565
                canvas.paste(ImageOps.contain(panel,(512,512)),(x+9,y+34))
                draw.text((x+10,y+10),title,fill='black')
            draw.text((10,1120),f'{s["sample_id"]} / {s["split"]} / seed {seed}',fill='black')
            canvas.save(f,quality=96)
            made.append(f.name)
    print(json.dumps(dict(completed=len(rows),new_previews=made)),flush=True)


def aggregate(values):
    pixels = sum(v['pixels'] for v in values)
    mse = sum(v['sse'] for v in values)/(3*pixels)
    return dict(pooled_mse=mse, pooled_psnr_db=10*math.log10(255**2/mse) if mse else 99.,
        mean_source_mse=sum(v['mse'] for v in values)/len(values),
        mean_ssim=sum(v['ssim'] for v in values)/len(values),
        pooled_gray_mse=sum(v['gray_mse']*v['pixels'] for v in values)/pixels,
        mean_changed_pixels=sum(v['changed_pixels'] for v in values)/len(values),
        mean_new_near_white_pixels=sum(v['new_near_white_pixels'] for v in values)/len(values))


def audit_inputs(exp,p):
    import cv2
    import numpy as np
    import joblib
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    classifiers = {m:joblib.load(p['classifiers'][m]['model']['path']) for m in MODES}
    diagnostic = []
    for s in p['samples']:
        d = Path(s['source_path']).parent
        for original_key,saved_key in [('degraded_path','source_path'),('clean_path','clean_full_path')]:
            im = ImageOps.exif_transpose(rgb(exp.RELEASE/s['source_record'][original_key]))
            if max(im.size)>1024:
                im = im.resize(tuple(max(1,round(v*1024/max(im.size))) for v in im.size),Image.Resampling.LANCZOS)
            np.testing.assert_array_equal(im,rgb(s[saved_key]))
        source = rgb(s['source_path'])
        masks = None
        for condition,source_path in [('degraded',s['source_path']),('target_control',s['clean_full_path'])]:
            gray = np.asarray(rgb(source_path).convert('L'))
            with np.load(d/f'{condition}_detection.npz') as z:
                pp,q = z['p'],z['q']
                raw = np.maximum(pp,q)>=.4
                x,labels,_ = exp.parent.context.parent.previous.features(gray,pp,q,raw)
                extended,edges = exp.parent.context.context_features(gray,labels,x)
                for name,array in [('x',x),('labels',labels),('extended',extended),('edges',edges)]:
                    np.testing.assert_array_equal(array,z[name])
                scored = {}
                for m,clf in classifiers.items():
                    scored[m] = exp.parent.probabilities(clf,extended)
                    np.testing.assert_array_equal(scored[m],z[m])
            mm = {'raw':raw,**{m:np.r_[False,v>=p['classifiers'][m]['safe']][labels] for m,v in scored.items()}}
            for m,mask in mm.items():
                assert not np.any(mask&~raw)
                np.testing.assert_array_equal(mask,np.asarray(Image.open(d/f'{condition}_{m}_mask.png'))>0)
                assert float(mask.mean())==s['detection'][condition]['coverage'][m]
            diagnostic.append(dict(sample_id=s['sample_id'],split=s['split'],condition=condition,
                coverage={m:float(v.mean()) for m,v in mm.items()},candidate_pixels={m:int(v.sum()) for m,v in mm.items()}))
            if condition=='degraded':
                masks = mm
        assert list(exp.auto_box(masks['raw']))==s['crop_box']
        crop = source.crop(s['crop_box'])
        np.testing.assert_array_equal(crop,rgb(s['crop_input_path']))
        np.testing.assert_array_equal(rgb(s['clean_full_path']).crop(s['crop_box']),rgb(s['clean_path']))
        work,fit = Pipeline._prepare_working_image(crop,1024)
        np.testing.assert_array_equal(work,rgb(s['working_input_path']))
        assert list(fit)==s['fitted_size']
        radius = math.ceil(4*max(source.size)/512)
        assert radius==s['radius']
        for m in MODES:
            full = Image.fromarray(masks[m].astype(np.uint8)*255)
            wb = full.crop(s['crop_box'])
            gen = Pipeline._mask_to_working(full.filter(ImageFilter.MaxFilter(2*radius+1)).crop(s['crop_box']),fit,work.size)
            np.testing.assert_array_equal(wb,Image.open(s['masks'][m]['writeback_path']))
            np.testing.assert_array_equal(gen,Image.open(s['masks'][m]['generation_path']))
            assert int((np.asarray(wb)>0).sum())==s['masks'][m]['writeback_pixels']
            latent = cv2.resize((np.asarray(gen)>0).astype(np.uint8),(work.width//8,work.height//8),interpolation=cv2.INTER_NEAREST)
            assert int(latent.sum())==s['masks'][m]['latent_pixels']
    return diagnostic


def report():
    import numpy as np
    import restore_legacy_pairs as exp
    from threadpoolctl import threadpool_limits
    p = exp.verify()
    state = read(OUT/'status.json')
    rows = read(OUT/'records.json')
    assert state['status']=='complete' and len(rows)==48
    lookup = {(r['sample_id'],r['mode'],r['seed']):r for r in rows}
    assert len(lookup)==48 and rows[:4]==read(OUT/'records_initial.json')
    amendment = read(OUT/'continuation.json')
    assert amendment['script_sha256']==exp.sha(ROOT/'scripts/evaluation/continue_legacy_pairs.py')
    assert amendment['original_records_sha256']==exp.sha(OUT/'records_initial.json')
    assert amendment['prompt_sha256']==exp.sha(p['prompt_reference'])
    assert amendment['protocol_sha256']==exp.sha(OUT/'protocol.json')
    for row in rows[4:43]:
        assert row['continuation_sha256']==exp.sha(OUT/'continuation.json')
    final_amendment = read(OUT/'continuation_final.json')
    assert final_amendment['script_sha256']==exp.sha(ROOT/'scripts/evaluation/finish_legacy_pairs.py')
    assert final_amendment['original_records_sha256']==exp.sha(OUT/'records_after43.json')
    assert final_amendment['prompt_sha256']==exp.sha(p['prompt_reference'])
    assert final_amendment['protocol_sha256']==exp.sha(OUT/'protocol.json')
    assert rows[:43]==read(OUT/'records_after43.json')
    for row in rows[43:]:
        assert row['continuation_sha256']==exp.sha(OUT/'continuation_final.json')
    equivalence = read(OUT/'continuation_equivalence.json')
    assert equivalence['status']=='passed' and equivalence['raw_pixels_exactly_equal']
    assert equivalence['original_raw_sha256']==rows[0]['raw_sha256']
    with threadpool_limits(limits=4):
        diagnostic = audit_inputs(exp,p)
    rng,cache = {},{}
    for s in p['samples']:
        source,crop = rgb(s['source_path']),rgb(s['crop_input_path'])
        target,clean = rgb(s['clean_full_path']),rgb(s['clean_path'])
        for seed in SEEDS:
            for mode in MODES:
                r = lookup[s['sample_id'],mode,seed]
                assert r['status']=='ok' and r['protocol_sha256']==exp.sha(OUT/'protocol.json')
                for name in ('raw','roi','final'):
                    if r.get(name+'_path'):
                        assert exp.sha(r[name+'_path'])==r[name+'_sha256']
                roi,final = rgb(r['roi_path']),rgb(r['final_path'])
                mask = Image.open(s['masks'][mode]['writeback_path']).convert('L')
                wb = np.asarray(mask)>0
                fm = Image.new('L',source.size)
                fm.paste(mask,s['crop_box'][:2])
                assert exp.metric(roi,crop,clean,wb)==r['roi_scores']
                assert exp.metric(final,source,target,np.asarray(fm)>0)==r['full_scores']
                assert exp.metric(crop,crop,clean,np.zeros_like(wb))==r['roi_input_scores']
                assert exp.metric(source,source,target,np.zeros_like(np.asarray(fm),bool))==r['full_input_scores']
                expected = source.copy()
                expected.paste(roi,s['crop_box'][:2])
                np.testing.assert_array_equal(final,expected)
                if not r['passthrough']:
                    assert len(r['denoising_steps'])==22 and r['decode_tiles'] and all(v['finite'] for v in r['denoising_steps']+r['decode_tiles'])
                    projected = rgb(r['raw_path']).crop((0,0,*s['fitted_size'])).resize(crop.size,Image.Resampling.LANCZOS)
                    np.testing.assert_array_equal(roi,Image.composite(projected,crop,mask))
                else:
                    np.testing.assert_array_equal(roi,crop)
                key = exp.sha(s['working_input_path'])+exp.sha(s['masks'][mode]['generation_path'])+str(seed)
                assert key==r['generation_key']
                if r['reused_from']:
                    assert key in cache and cache[key]['raw_sha256']==r['raw_sha256']
                    assert r['reused_from']=={k:cache[key][k] for k in ('sample_id','mode','seed')}
                elif not r['passthrough']:
                    assert key not in cache
                    cache[key] = r
                rng.setdefault(seed,r['initial_rng_sha256'])
                assert rng[seed]==r['initial_rng_sha256']
    assert len(cache)==state['diffusion_calls']
    groups,paired = {},{}
    for split in ('validation','test'):
        ss = [s for s in p['samples'] if s['split']==split]
        groups[split],paired[split] = {},{}
        for region in ('full','roi'):
            scores = {}
            for mode in ('input',*MODES):
                scores[mode] = [lookup[s['sample_id'],'current' if mode=='input' else mode,seed][region+('_input_scores' if mode=='input' else '_scores')] for s in ss for seed in SEEDS]
            groups[split][region] = {m:aggregate(v) for m,v in scores.items()}
            paired[split][region] = {}
            for a,b in [('current','input'),('single_hard','input'),('single_hard','current')]:
                changes = [{ 'sample_id':s['sample_id'],
                    'mse_delta':sum(scores[a][2*i+j]['mse']-scores[b][2*i+j]['mse'] for j in (0,1))/2,
                    'ssim_delta':sum(scores[a][2*i+j]['ssim']-scores[b][2*i+j]['ssim'] for j in (0,1))/2} for i,s in enumerate(ss)]
                paired[split][region][a+'_minus_'+b] = dict(per_source=changes,
                    sources_improved=sum(v['mse_delta']<0 for v in changes),sources_worsened=sum(v['mse_delta']>0 for v in changes),
                    sources_unchanged=sum(v['mse_delta']==0 for v in changes),mean_mse_delta=sum(v['mse_delta'] for v in changes)/6)
    summary = dict(photos=12,split_sources={'validation':6,'test':6},results=48,seeds=list(SEEDS),
        groups=groups,paired_source_mean_differences=paired,detector_diagnostics=diagnostic,
        experiment_diffusion_calls=len(cache),extra_equivalence_calls=1,successful_diffusion_calls=len(cache)+1,
        interrupted_diffusion_calls=1,actual_diffusion_call_attempts=len(cache)+2,
        peak_gpu_allocated_GiB=max(r['peak_cuda_allocated_GiB'] for r in rows),
        peak_gpu_reserved_GiB=max(r['peak_cuda_reserved_GiB'] for r in rows),
        resources_initial=read(OUT/'resources_initial.json'),resources_continuation=read(OUT/'resources_continuation.json'),resources_final=read(OUT/'resources_final.json'),
        inference_condition_seconds=sum(r['elapsed_seconds'] for r in rows),limitations=p['limitations'])
    write(OUT/'summary.json',summary)
    preview()
    render(p,rows,summary)
    write(OUT/'audit.json',dict(status='passed',results_verified=48,feature_score_caches_reconstructed=24,
        full_detector_masks_verified=72,working_generation_masks_verified=24,
        source_pair_normalization_common_window_verified=True,full_and_roi_metrics_recomputed=True,
        original_first_four_records_unchanged=True,first43_results_preserved_during_final_resume=True,verified_loader_raw_pixels_exactly_equal=True,
        exact_hard_composites_and_zero_outside_writeback_changes=True,seed_start_states_and_cache_keys_verified=True,
        protocol_and_dependency_hashes_verified=True,finite_steps_and_decode_verified=True,
        no_manual_masks_or_windows=True,index_sha256=exp.sha(OUT/'index.html'),report_script_sha256=exp.sha(Path(__file__))))
    print(json.dumps({'groups':groups,'paired':paired},indent=2),flush=True)


def render(p,rows,stats):
    lookup = {(r['sample_id'],r['mode'],r['seed']):r for r in rows}
    observations = read(OUT/'observations.json') if (OUT/'observations.json').exists() else {'notes':{}}
    payload = []
    for s in p['samples']:
        d = Path(s['source_path']).parent
        item = dict(id=s['sample_id'],split=s['split'],box=s['crop_box'],
            input={'full':rel(s['source_path']),'roi':rel(s['crop_input_path'])},
            target={'full':rel(s['clean_full_path']),'roi':rel(s['clean_path'])},
            window=rel(d/'automatic_window.png'),
            overlays={m:rel(d/f'{m}_overlay.png') for m in MODES},
            writeback={m:rel(s['masks'][m]['writeback_path']) for m in MODES},
            targetMasks={m:rel(d/f'target_control_{m}_mask.png') for m in MODES},
            targetCoverage=s['detection']['target_control']['coverage'],results={})
        for seed in SEEDS:
            item['results'][str(seed)] = {m:dict(full=rel(lookup[s['sample_id'],m,seed]['final_path']),
                roi=rel(lookup[s['sample_id'],m,seed]['roi_path']),
                full_scores=lookup[s['sample_id'],m,seed]['full_scores'],roi_scores=lookup[s['sample_id'],m,seed]['roi_scores']) for m in MODES}
        item['inputScores'] = {r:lookup[s['sample_id'],'current',42][r+'_input_scores'] for r in ('full','roi')}
        item['observations'] = {str(seed):observations['notes'].get(f'{s["sample_id"]}_seed{seed}','尚未记录视觉观察。') for seed in SEEDS}
        payload.append(item)
    table = []
    findings = ['# 现有合成配对修复实验','',
        '全部剩余 validation 6 对、test 6 对，固定两种自动掩码、两个种子，共 48 个结果。train 63 对本轮未使用。没有新增退化，没有训练或下载。',
        '', 'RGB MSE 越低越接近现有配对目标；表中 MSE 按像素汇总，SSIM 按照片与种子平均。两个种子先按来源平均后统计改善张数，不能当作更多独立照片。','',
        '| 数据 | 区域 | 不修复 MSE | 当前 MSE | 单图难例 MSE | 当前 SSIM | 单图难例 SSIM |',
        '|---|---|---:|---:|---:|---:|---:|']
    for split,label in [('validation','验证集'),('test','测试集')]:
        for region,rlabel in [('full','整图'),('roi','共同窗口')]:
            g = stats['groups'][split][region]
            values = [f'{g[m]["pooled_mse"]:.2f}' for m in ('input',*MODES)]
            values += [f'{g[m]["mean_ssim"]:.4f}' for m in MODES]
            table.append('<tr><td>'+label+'（6张）</td><td>'+rlabel+'</td>'+''.join('<td>'+v+'</td>' for v in values)+'</tr>')
            findings.append('| '+' | '.join([label,rlabel,*values])+' |')
    findings += ['', '## 按来源比较（每张先平均两个种子）','']
    for split,label in [('validation','验证集'),('test','测试集')]:
        for key,title in [('current_minus_input','当前对不修复'),('single_hard_minus_input','单图难例对不修复'),('single_hard_minus_current','单图难例对当前')]:
            v = stats['paired_source_mean_differences'][split]['full'][key]
            findings.append(f'- {label}，{title}：MSE 改善 {v["sources_improved"]}/6，变差 {v["sources_worsened"]}/6，不变 {v["sources_unchanged"]}/6。')
    findings += ['', '## 视觉发现','',
        'lrp_img32 两个种子下，两种方案都抹掉参考图真实存在的长珠链；其中种子 123 还出现新的领口白色尖角。尽管总体 MSE 下降，正常细节保存仍失败。',
        'lrp_img50 出现眼部、手指改写及背景灰色碎块；lrp_img85 的帽子褶皱变成粗灰条；lrp_img86 的脸部多根竖向白线仍残留。部分白斑可以清理，但全局噪声仍明显。',
        '单图难例在 lrp_img49 保留更多耳边卷发，却没有解决上述主要问题。完整 24 份按种子观察见 observations.json，不据此声称真实质量稳定提高。',
        'lrp_img28 的扣旁小环、lrp_img41 的怀表链和纽扣也遭到误删；后者底部出现新的青绿色斑块。检测到白色细线并不代表该结构应该被修复。',
        '', '## 评价边界','',
        '每张照片只自动选择一处最多 512×512 的共同窗口，在 1024 分辨率生成，再只通过各自原掩码写回。整图指标评价的是这种局部修复后的整张图，不代表全图扫描修复。',
        '这批输入含全局噪声、色调变化及局部退化；目标图也可能留有原始瑕疵。没有可靠划痕真值，因此不报告划痕准确率或正常像素误检率。目标图候选仅作诊断。',
        '历史 LoRA/旧工具及基础模型预训练重叠未完全排除。两个集合各只有六个来源，且目标图经过人工颜色审核，不能视为独立盲测。当前试验不加载 LoRA。',
        '', '## 资源与核查','',
        f'{stats["experiment_diffusion_calls"]} 次正式成功扩散生成，另 1 次加载方式等价性复验；43 组后有一次生成因可用内存保护中断，其未完成输出不计入成功结果。掩码、窗口、参数保持不变；首次续跑跳过文字模型加载，使用已逐张量验证的提示词缓存，首张原始生成图逐像素复现。最后一次续跑沿用相同加载方式，保留前 43 组结果，仅补齐五组。保留内存保护，未修改分页文件。',
        '详细资源见 summary.json，重建核查见 audit.json，逐图观察见 observations.json。']
    (OUT/'findings.md').write_text('\n'.join(findings)+'\n',encoding='utf-8')
    doc = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>现有合成配对 · 修复复验</title>
<style>body{margin:0;background:#f4f2ec;color:#242b28;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1500px;margin:auto;padding:30px}h1{font-size:30px;margin:0}p{max-width:1100px}.tag{color:#456650}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;background:white;padding:14px;position:sticky;top:0;z-index:2;border-radius:10px}select,button{font:inherit;padding:6px;border:1px solid #bac4bb;background:white;border-radius:5px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:16px 0}.card{background:white;padding:12px;border-radius:10px;min-width:0}.card img{width:100%;object-fit:contain;background:#ddd;display:block}.card h3{margin:0 0 8px;font-size:17px}.metric{font-size:13px;min-height:42px;white-space:pre-line}a{color:#235b46}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{padding:8px 12px;border-bottom:1px solid #ddd;text-align:right}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}details{margin:18px 0;padding:14px;background:#e9ece5;border-radius:8px}.diagnostics{display:flex;gap:12px;flex-wrap:wrap}.diagnostics figure{margin:0;max-width:300px}.diagnostics img{width:100%}@media(max-width:1000px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:550px){main{padding:14px}.grid{grid-template-columns:1fr}}</style>
<main><div class="tag">75 对保留数据中的验证 / 测试对照 · 自动检测 · 不修复参照</div><h1>现有合成照片，修复后离目标更近了吗？</h1>
<p>12 对现成破损图与目标图，两种掩码、两个固定种子，完成 48 组结果。本轮不训练 LoRA、不新造退化。每张只自动修复一个共同窗口；“整图”显示把该窗口结果写回后的照片。</p>
<p><b>看差异，也看代价。</b> MSE 越低、SSIM 越高表示更接近现有配对目标。目标并非无瑕疵金标准；这批数据没有可信的划痕掩码，不能据此计算划痕准确率或正常结构误检率。</p>
<div class="scroll"><table><thead><tr><th>数据</th><th>区域</th><th>不修复 MSE</th><th>当前 MSE</th><th>单图难例 MSE</th><th>当前 SSIM</th><th>单图难例 SSIM</th></tr></thead><tbody>__TABLE__</tbody></table></div>
<p>两集各 6 个来源，表中像素误差汇总；同一张的两个种子不是两个独立样本。<a href="findings.md">完整结论与限制</a> · <a href="summary.json">按来源指标</a> · <a href="audit.json">核查记录</a> · <a href="protocol.json">固定实验协议</a></p>
<div class="controls"><label>数据 <select id="split"><option value="validation">验证集 · 6 对</option><option value="test">测试集 · 6 对</option></select></label><button id="prev">上一张</button><select id="sample"></select><button id="next">下一张</button><label>种子 <select id="seed"><option>42</option><option>123</option></select></label><label>视图 <select id="view"><option value="roi">共同修复窗口</option><option value="full">整张照片</option><option value="mask">自动候选区域</option></select></label></div>
<p id="sampleInfo"></p><div class="grid">__CARDS__</div><p><b>本图观察：</b><span id="observation"></span>（助手定性检查，不是人工划痕真值。）</p>
<details><summary>检查目标图上的检测响应与自动窗口</summary><p>黑白图中白色是算法候选区域。目标图的响应用于观察保存细节的风险；目标可能自带旧划痕，白色面积不能当作误检率。此处结果没有参与修复掩码或窗口的选择。</p><p id="controlInfo"></p><div class="diagnostics"><figure><img id="window"><figcaption>仅依据破损图自动选出的窗口</figcaption></figure><figure><img id="targetCurrent"><figcaption>目标图 · 当前方案候选</figcaption></figure><figure><img id="targetSingle"><figcaption>目标图 · 单图难例候选</figcaption></figure></div></details>
<p>显示原始文件，浏览器可缩放；点击每栏链接查看原尺寸。所有推理使用算法掩码，没有助手手工标注。局部修复无法覆盖全图噪声与色调偏差。</p></main>
<script>const data=__DATA__;const $=id=>document.getElementById(id);let subset=[];
function draw(){const s=subset[Number($('sample').value)],seed=$('seed').value,v=$('view').value,r=v==='full'?'full':'roi';
 const sources={input:s.input[r],target:s.target[r],current:v==='mask'?s.overlays.current:s.results[seed].current[r],single_hard:v==='mask'?s.overlays.single_hard:s.results[seed].single_hard[r]};
 for(const k of ['input','target','current','single_hard']){$('img_'+k).src=sources[k];$('link_'+k).href=sources[k];}
 const text=o=>'MSE '+o.mse.toFixed(2)+' · PSNR '+o.psnr_db.toFixed(2)+' dB · SSIM '+o.ssim.toFixed(4);
 $('metric_input').textContent=text(s.inputScores[r]);$('metric_target').textContent='配对参考目标；不代表完美无瑕疵。';
 for(const m of ['current','single_hard']){$('metric_'+m).textContent=v==='mask'?'红色为最终允许写回的区域':text(s.results[seed][m][r+'_scores'])+'\n相对不修复 MSE 变化 '+(s.results[seed][m][r+'_scores'].mse-s.inputScores[r].mse).toFixed(2);}
 $('sampleInfo').textContent=s.id+' · '+(s.split==='validation'?'验证集':'测试集')+' · 自动窗口 ['+s.box.join(', ')+'] · 种子 '+seed;$('observation').textContent=s.observations[seed];
 $('window').src=s.window;$('targetCurrent').src=s.targetMasks.current;$('targetSingle').src=s.targetMasks.single_hard;
 $('controlInfo').textContent='目标图候选占比：当前 '+(s.targetCoverage.current*100).toFixed(2)+'%；单图难例 '+(s.targetCoverage.single_hard*100).toFixed(2)+'%。';}
 function selectSplit(){subset=data.filter(s=>s.split===$('split').value);$('sample').innerHTML=subset.map((s,i)=>'<option value="'+i+'">'+s.id+'</option>').join('');$('sample').value='0';draw();}
 $('split').onchange=selectSplit;for(const id of ['sample','seed','view'])$(id).onchange=draw;
 $('prev').onclick=()=>{$('sample').value=String((Number($('sample').value)+subset.length-1)%subset.length);draw();};$('next').onclick=()=>{$('sample').value=String((Number($('sample').value)+1)%subset.length);draw();};selectSplit();</script></html>'''
    cards = ''.join(f'<section class="card"><h3>{title}</h3><img id="img_{k}" alt="{title}"><p class="metric" id="metric_{k}"></p><a id="link_{k}" target="_blank" rel="noopener">查看原尺寸</a></section>' for k,title in [('input','破损输入 · 不修复'),('target','配对目标图'),('current','当前方案'),('single_hard','单图难例方案')])
    doc = doc.replace('__TABLE__',''.join(table)).replace('__CARDS__',cards).replace('__DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
    (OUT/'index.html').write_text(doc,encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('preview','report'))
    globals()[parser.parse_args().action]()
