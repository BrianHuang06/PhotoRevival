"""Decode the cutoff sensitivity review, carrying a visual grade only after equality or review."""
from collections import Counter
from paired_lines_protocol import OUT,read,write,sha


def compare():
    primary={r['id']:r for r in read(OUT/'visual_results.json') if r['group'] in ('fresh','fresh_crack')}
    key=read(OUT/'strict_visual_key.json');assert set(key)==set(primary)
    checks={}
    for p in sorted(OUT.glob('strict_review_*.json')):
        q=read(p);assert not checks.keys()&q.keys();checks.update(q)
    rows=[];used=set()
    for cid,r in primary.items():
        d=OUT/'outputs'/cid;old=r['fusion'];cal=r['candidate']
        exact=read(d/'candidate.json')['hash']==read(d/'candidate_fixed.json')['hash']
        if exact:
            strict=cal.copy();note='两种候选阈值的原尺寸修复逐像素相同。'
        else:
            q=checks[cid];used.add(cid);note=q['note']
            if q.get('same'):strict=cal.copy()
            else:
                ix=key[cid].index('candidate_fixed');strict=q['ab'][ix]
                assert len(strict)==2 and (strict[0] is None)==(cal[0] is None)
        damage=0 if old[0] is None else strict[0]-old[0];harm=old[1]-strict[1]
        tag='改善' if min(damage,harm)>=0 and max(damage,harm)>0 else '退步' if max(damage,harm)<=0 and min(damage,harm)<0 else '持平' if damage==harm==0 else '取舍'
        rows.append(dict(id=cid,group=r['group'],old=old,calibrated=cal,fixed=strict,identical=exact,decision=tag,note=note))
    assert used==set(checks)
    write(OUT/'strict_visual_results.json',rows)
    return rows


def section():
    from report_paired_lines import fmt,percent,signinterval
    rows=compare();s=read(OUT/'strict_summary.json');n=read(OUT/'strict_done.json');cuts=read(OUT/'cutoffs.json')
    lines=['','## 沿用旧版数值阈值的完整修复','',
           f"旧版与新版统一使用 {cuts['fusion']:.9f}。所有 {n['cases']} 个输入均完成，所有最终输出均核对输入哈希、原尺寸、掩膜和掩膜外像素。新端点与前述预算匹配实验相同。额外复现了一张旧版完整修复图。下表按同一批照片配对计算，差为新版减旧版。",'',
           '| 组别 | 旧版破损 MSE | 同阈值新版 MSE | 差 [95% 区间] | 旧版正常 MAE | 同阈值新版 MAE |','|---|---:|---:|---:|---:|---:|']
    for k in ('原素材250','未校准19来源','亮色','暗色','扩展96','原样24','历史细线6'):
        z=s[k];ci=z['vs_fusion'].get('visible')
        lines.append('| '+' | '.join([k,fmt(z['fusion']['visible']),fmt(z['candidate']['visible']),signinterval(ci) if ci else '—',fmt(z['fusion']['normal'],6),fmt(z['candidate']['normal'],6)])+' |')
    z=s['原素材250'];sub=s['原素材含细线']
    lines+=['',f"原 250 例的可见破损漏检率由 {percent(z['fusion']['miss'])} 到 {percent(z['candidate']['miss'])}，可信正常像素误检率由 {percent(z['fusion']['fpr'])} 到 {percent(z['candidate']['fpr'])}。正常区实际强误修率由 {percent(z['fusion']['harm'])} 到 {percent(z['candidate']['harm'])}。原 123 例中的细线像素修复 MSE 为 {fmt(sub['fusion']['thin'])} 和 {fmt(sub['candidate']['thin'])}。",'',
        '沿用第一轮已锁定的旧版实拍评分。对新版两种阈值，整图输出相同则直接复用视觉评分。对其余照片再次检查原图、两种匿名输出、预定位置与差异最明显的局部。两个匿名输出判为同级则沿用上轮候选得分，有明确差别则分别记分。这是同一评分者复核，存在已看过照片的影响。','',
        '| 新照片 | 固定阈值后比旧版改善 | 持平 | 退步 | 取舍 | 两种候选输出整图相同 |','|---|---:|---:|---:|---:|---:|']
    for g in ('fresh','fresh_crack'):
        rr=[r for r in rows if r['group']==g];c=Counter(r['decision'] for r in rr)
        lines.append('| '+' | '.join([g,*[str(c[k]) for k in ('改善','持平','退步','取舍')],str(sum(r['identical'] for r in rr))])+' |')
    return lines
