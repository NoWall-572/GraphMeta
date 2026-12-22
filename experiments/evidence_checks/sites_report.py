"""Evaluate exact edited sites separately from node type, detector sensitivity and real causation."""
from protocol import *
from collections import Counter,defaultdict
from statistics import median
import math
from itertools import groupby

def summarize(z):
    single=[r for r in z if r['single']]
    alarms=[r for r in single if r['alarm']]
    def cleared(r):return not r['minus_alarms'][r['sites'][0]]
    def placebo(r):return any(not a and i not in r['sites'] for i,a in enumerate(r['minus_alarms']))
    return dict(any_changed=compare(z),one_change=compare(single),
        multiple_without_removal=sum(not r['single'] and not r['removed_source'] for r in z),
        with_removed_source=sum(bool(r['removed_source']) for r in z),
        identity_unique=len({r['task'] for r in z}),identity_alarms=len({r['task'] for r in z if r['reference_alarm']}),
        identity_alarms_repeated=sum(r['reference_alarm'] for r in z),
        logit_raised=sum(r['logit']>r['reference_logit'] for r in z),
        detected_single=len(alarms),
        rollback_cleared=sum(not r['reference_alarm'] for r in alarms),
        rollback_tasks=len({r['task'] for r in alarms if not r['reference_alarm']}),
        target_deletion_cleared=sum(cleared(r) for r in alarms),
        any_other_deletion_cleared=sum(placebo(r) for r in alarms),
        both_and_only=sum(cleared(r) and not placebo(r) and not r['reference_alarm'] for r in alarms),
        deletion_candidates=sum(len(r['types']) for r in z),
        singleton_inputs=sum(len(r['types']) for r in z if len(r['types'])==2))

def main():
    raw=rows(OUT/'sites.jsonl')
    controls=tab(OUT/'controls.csv')
    assert len(unique(raw,lambda r:(r['version'],r['path'])))==207
    index=unique(controls,lambda r:(r['version'],r['task'],r['condition']))
    assert len(index)==411
    rank=unique(rows(D/'v25/screened/node_ranks.jsonl'),lambda r:r['path'])
    result,per_op,per_task={},{},[]
    for v,n in [('v25',189),('v26',18)]:
        test=[r for r in raw if r['version']==v]
        preds=unique([r for r in rows(D/v/'predictions.jsonl') if r['split']=='test'],lambda r:r['path'])
        assert len(test)==n and {r['path'] for r in test}=={k for k,r in preds.items() if r['synthetic_anomaly']}
        c=[r for r in controls if r['version']==v]
        assert len(c)==len(preds)
        for p in preds.values():
            control=index[v,p['task_id'],p['mr_type']]
            assert int(control['label'])==p['label'] and float(control['probability'])==p['probability']
        for r in test:
            control=index[v,r['task'],'anomaly_'+r['operator']]
            assert (float(control['identity_prob'])>=T)==r['reference_alarm']
            assert abs(1/(1+math.exp(-r['reference_logit']))-float(control['identity_prob']))<1e-5
            assert abs(1/(1+math.exp(-r['logit']))-float(control['probability']))<1e-5
            assert (float(control['probability'])>=T)==r['alarm']
            assert r['minus_alarms']==[1/(1+math.exp(-a))>=T for a in r['minus_logit']]
            assert r['sites'] and sorted(set(r['sites']))==r['sites']
            assert all(0<=i<len(r['types']) for i in r['sites'])
            assert r['single']==(len(r['sites'])==1 and not r['removed_source'])
            assert abs(sum(r['attention'])-1)<1e-5
            assert all(math.isfinite(x) for k in ('attention','minus_logit','novel') for x in r[k])
            assert int(control['novel'])==sum(t>0 for t in r['novel'])
            if v=='v25':
                saved=rank[r['path']]
                assert r['attention']==saved['attention'] and r['types']==saved['types']
        res=summarize(test)
        if v=='v25':
            res['type_and_site_disagree']=sum((rank[r['path']]['ranks']['graphmeta_ssde_attention']==1)!=(order(r['attention'])[0] in r['sites']) for r in test)
        res['novel_completions']=sum(r['kind']=='completed' and int(r['novel'])>0 for r in c)
        res['novel_benign']=sum(r['kind']=='benign' and int(r['novel'])>0 for r in c)
        res['novel_exact_set']=sum([i for i,a in enumerate(r['novel']) if a>0]==r['sites'] for r in test)
        res['score_over_max_benign']=0
        for task,g in groupby(sorted(c,key=lambda r:r['task']),key=lambda r:r['task']):
            taskrows=list(g)
            assert len(set(s['identity_prob'] for s in taskrows))==1
            neg=[r for r in taskrows if r['kind']=='benign']
            pos=[r for r in taskrows if r['kind']=='injection']
            assert len(neg)==3 and len(pos)==9
            top=max(float(r['probability']) for r in neg)
            wins=sum(float(r['probability'])>top for r in pos)
            res['score_over_max_benign']+=wins
            per_task.append(dict(version=v,task=task,identity_prob=taskrows[0]['identity_prob'],
              max_benign=top,above_max_benign=wins,injections=len(pos),
              benign_alerts=sum(int(r['prediction']) for r in neg),injection_alerts=sum(int(r['prediction']) for r in pos)))
        result[v]=res
        per_op[v]={k:compare(list(q)) for k,q in groupby(sorted(test,key=lambda r:r['operator']),key=lambda r:r['operator'])}
    dump('site_summary.json',result)
    dump('by_operator.json',per_op)
    table('matched_controls.csv',per_task)
    for k,r in result.items():print(k,{a:x for a,x in r.items() if not isinstance(x,dict)})
if __name__=='__main__':main()
