"""Independent source aggregation checks for the bounded threshold diagnostic."""
import collections, json, math
from scripts.diagnostics import native_point_workpoints as e

def main():
    p=e.frozen();a=e.read(e.OUT/'analysis.json')
    rows=[json.loads(s) for s in (e.OUT/'records.jsonl').read_text().splitlines()]
    assert len(rows)==13140
    keys={(r['arm'],r['threshold'],r['id']) for r in rows};assert len(keys)==len(rows)
    comparisons=0
    for arm in e.ARMS:
        for t in e.THRESHOLDS:
            for subset in e.old.SUBSETS:
                sums=collections.defaultdict(lambda:collections.Counter())
                for r in rows:
                    if r['arm']!=arm or r['threshold']!=t or not e.old.belongs(r,subset):continue
                    s=sums[r['source_id']];s.update(r['counts'])
                    for region,v in r['regions'].items():
                        for k,n in v.items():s[region+'/'+k]+=n
                calc={}
                for source,s in sums.items():
                    def ratio(n,d):return n/d if d else None
                    v={'precision':ratio(s['tp'],s['tp']+s['fp']),'recall':ratio(s['tp'],s['tp']+s['fn'])}
                    for region in e.old.metrics.REGIONS:
                        n=s[region+'/pixels']
                        v[region+'_selection']=ratio(s[region+'/selected'],n)
                        v[region+'_mse']=ratio(s[region+'/sse'],3*n)
                        v[region+'_input_mse']=ratio(s[region+'/input_sse'],3*n)
                    calc[source]=v
                    assert v==a[arm][str(t)][subset]['per_source'][source]
                    comparisons+=len(v)
                for k in next(iter(calc.values())):
                    vv=[v[k] for v in calc.values() if v[k] is not None]
                    mean=math.fsum(vv)/len(vv) if vv else None
                    reported=a[arm][str(t)][subset]['macro'][k]
                    assert (mean is None and reported is None) or math.isclose(mean,reported,abs_tol=1e-10)
                    comparisons+=1
    prior=e.read(e.old.OUT/'analysis.json')
    for arm in e.ARMS:
        assert a[arm]['0.39']==prior[arm]
    record=dict(status='passed',logical_rows=len(rows),unique_keys=len(keys),source_and_macro_fields_checked=comparisons,
        old_baseline_aggregate_exact=True,scope='Independent scalar aggregation; input/model replay checked by main evaluator. No claim of new independent test sources.')
    if (e.OUT/'aggregate_verification.json').exists():
        assert e.read(e.OUT/'aggregate_verification.json')==record
    else:
        e.write(e.OUT/'aggregate_verification.json',record)
    e.write(e.OUT/'delivery_verification.json',dict(status='passed',
        completion_sha256=e.sha(e.OUT/'completion.json'),
        aggregate_verification_sha256=e.sha(e.OUT/'aggregate_verification.json'),
        note='Initial verifier completed all checks but attempted an exclusive write to existing completion.json. Original completion preserved; verification is recorded separately.'))
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
