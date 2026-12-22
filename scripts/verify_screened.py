"""Check stored screened diagnostics against the manifest and primary decisions.
Only the Python standard library is needed. No training, checkpoints or network.
"""
import argparse
import hashlib
import math
import struct
from pathlib import Path
from collections import Counter,defaultdict
from verify_literature import check, lines, load, measured, cutoff

METHODS=('structure_only','sequence_text_only','graphmeta_tabular')
SSDE='graphmeta_ssde'
RANKER='graphmeta_ssde_attention'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(x,y):
    return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-11)


def confusion(truth,pred):
    c=Counter(zip(truth,pred))
    return dict(tp=c[1,1],tn=c[0,0],fp=c[0,1],fn=c[1,0])


def matchmetrics(rows,ref):
    got=measured(rows)
    for k,value in got.items():
        if k=='support' and k not in ref:
            continue
        check(close(value,ref[k]),(k,value,ref[k]))


def validate_ssde(rows):
    # train_eval compares float32 probabilities against each candidate.
    scores=sorted({r['score'] for r in rows})
    ts=sorted(set([0.,1.]+scores+[(a+b)/2 for a,b in zip(scores,scores[1:])]))
    p=sum(r['label'] for r in rows)
    n=len(rows)-p
    candidates=[]
    for t in ts:
        t32=struct.unpack('f',struct.pack('f',t))[0]
        tp=sum(r['label'] for r in rows if r['score']>=t32)
        fp=sum(1 for r in rows if not r['label'] and r['score']>=t32)
        ba=(tp/p+(n-fp)/n)/2
        candidates.append((tp/p,ba,2*tp/(tp+p+fp),-t))
    mx=max(z[1] for z in candidates)
    best=max(z for z in candidates if z[1]>=mx-.006)
    return -best[3],best[1]


def validate_fits(out,manifest):
    a=load(out/'ablations.json')
    buckets=defaultdict(dict)
    for r in lines(out/'ablation_scores.jsonl'):
        p=r['path']
        ref=manifest[p]
        check(r['split']==ref['split'] and r['label']==ref['label'] and math.isfinite(r['score']),p)
        k=r['scenario'],r['variant'],r['split']
        check(p not in buckets[k],p)
        buckets[k][p]=r
    scenarios=('with_benign','without_benign')
    variants=('full','no_visual','no_dtw','no_cross_match','no_raw_shortcut')
    check(len(a['runs'])==10 and {(u['scenario'],u['variant']) for u in a['runs']}==
          {(s,z) for s in scenarios for z in variants},'configuration list')
    for run in a['runs']:
        s,m=run['scenario'],run['variant']
        groups=defaultdict(list)
        for split in ('val','test'):
            paths={p for p,v in manifest.items() if v['split']==split and
                   (s=='with_benign' or not v['synthetic_benign'])}
            block=buckets[s,m,split]
            check(paths==block.keys() and len(paths)==run['sizes'][split],(s,m,split))
            rws=list(block.values())
            check(all(int(r['score']>=run['threshold'])==r['prediction'] for r in rws),m)
            if split=='val':
                threshold,ba=validate_ssde(rws)
                check(close(ba,run['validation_ba']) and close(threshold,run['threshold']),
                      (s,m,'cutoff',threshold,run['threshold'],ba))
                check(len(run['training_log'])==8 and
                      abs(max(h['val_bal_acc'] for h in run['training_log'])-ba)<.000051,m)
            else:
                matchmetrics(rws,run['test'])
                for r in rws:
                    ref=manifest[r['path']]
                    groups['injected' if ref['synthetic_anomaly'] else
                           'benign' if ref['synthetic_benign'] else 'recorded'].append(r)
        for key,expected in run['sources'].items():
            rows=groups[key]
            check(confusion([r['label'] for r in rows],[r['prediction'] for r in rows])==expected,(key,m))
    check(len(buckets)==20 and sum(map(len,buckets.values()))==7370,'ablation rows')
    print('PASS 10 fits, 7370 decisions, model cutoffs and test metrics')


def validate_families(out,manifest):
    report=load(out/'heldout.json')['families']
    buckets=defaultdict(dict)
    for r in lines(out/'heldout_scores.jsonl'):
        p=r['path']
        ref=manifest[p]
        check(r['split']==ref['split'] and r['label']==ref['label'] and math.isfinite(r['score']),p)
        key=r['family'],r['method'],r['split']
        check(p not in buckets[key],p)
        buckets[key][p]=r
    check(set(report)=={x['anomaly_family'] for x in manifest.values() if x['synthetic_anomaly']},'families')
    for fam,meta in report.items():
        tr={p for p,r in manifest.items() if r['split']=='train' and r['anomaly_family']!=fam}
        val={p for p,r in manifest.items() if r['split']=='val' and r['anomaly_family']!=fam}
        test={p for p,r in manifest.items() if r['split']=='test' and
              (r['anomaly_family']==fam or (r['label']==0 and not r['synthetic_benign']))}
        check(len(tr)==meta['train'] and len(val)==meta['val'] and
              len(test)==128+meta['heldout_positives'],fam)
        for m in METHODS:
            v=buckets[fam,m,'val']
            z=buckets[fam,m,'test']
            check(v.keys()==val and z.keys()==test,(fam,m))
            threshold=cutoff(v.values())
            check(close(threshold,meta['methods'][m]['threshold']),(fam,m,threshold))
            check(all(int(r['score']>=threshold)==r['prediction'] for r in [*v.values(),*z.values()]),m)
            matchmetrics(z.values(),meta['methods'][m])
    check(len(buckets)==48 and sum(map(len,buckets.values()))==13098,'family rows')
    print('PASS 24 held-out fits, 13098 decisions, cutoffs and metrics')


def validate_groups(out,manifest,stored):
    tests=set(k for k,r in manifest.items() if r['split']=='test')
    groups=defaultdict(list)
    rows=list(lines(out/'subset_predictions.jsonl'))
    check(len(rows)==383 and {r['path'] for r in rows}==tests,'subset coverage')
    for r in rows:
        p=r['path']
        ref=manifest[p]
        check(r['label']==ref['label'] and r['task_id']==ref['task_id'] and
              r['base_mr']==(ref['base_mr_type'] or ref['mr_type']) and
              r[SSDE]==stored[p]['prediction'],p)
        for m in METHODS[1:]:
            check(int(r[m+'_score']>=r[m+'_threshold'])==r[m],p)
        n=r['nodes']
        groups['short' if n<=14 else 'medium' if n==15 else 'long'].append(r)
        mr=r['base_mr'].split('_')[0]
        groups['mr7_8' if mr in ('mr7','mr8') else mr].append(r)
    by=load(out/'subsets.json')['by_group']
    check(groups.keys()==by.keys() and len(by)==11,'subset keys')
    for key,part in groups.items():
        y=[r['label'] for r in part]
        p,n=sum(y),len(y)-sum(y)
        check(by[key]['positive']==p and by[key]['negative']==n,key)
        for m in (*METHODS[1:],SSDE):
            c=confusion(y,[r[m] for r in part])
            expected=by[key]['methods'][m]
            check(all(expected[k]==val for k,val in c.items()),m)
            recall=c['tp']/p if p else None
            spec=c['tn']/n if n else None
            check(expected['recall']==recall and expected['specificity']==spec and
                  expected['balanced_accuracy']==((recall+spec)/2 if p and n else None),key)
    return rows

def intervals(out,rows):
    a=load(out/'bootstrap.json')
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['task_id']].append(i)
    draws=load(out/'bootstrap_draws.json')
    def estimate(ids):
        p=sum(rows[i]['label'] for i in ids)
        n=len(ids)-p
        tp=sum(rows[i]['label']*rows[i][SSDE] for i in ids)
        tn=sum((1-rows[i]['label'])*(1-rows[i][SSDE]) for i in ids)
        return (tp/p+tn/n)/2
    check(close(estimate(range(len(rows))),a['estimate']),'point estimate')
    for unit in ('pair','issue'):
        blocks=[[i] for i in range(len(rows))] if unit=='pair' else [groups[k] for k in sorted(groups)]
        vals=[]
        check(len(draws[unit])==500,unit)
        for sample in draws[unit]:
            check(len(sample)==len(blocks) and min(sample)>=0 and max(sample)<len(blocks),unit)
            vals.append(estimate([i for ix in sample for i in blocks[ix]]))
        vals.sort()
        def percentile(q):
            z=q*(len(vals)-1)
            lo=int(z)
            return vals[lo]+(z-lo)*(vals[lo+1]-vals[lo])
        d=a['intervals'][unit]
        check(close(sum(vals)/len(vals),d['mean']) and close(percentile(.025),d['lower']) and
              close(percentile(.975),d['upper']),unit)


def rankcheck(out,manifest):
    data=list(lines(out/'node_ranks.jsonl'))
    expected={k for k,r in manifest.items() if r['synthetic_anomaly'] and r['split']=='test'}
    check(len(data)==189 and {r['path'] for r in data}==expected,'locator coverage')
    a=load(out/'localization.json')['methods']
    for r in data:
        check(r['anomaly_type']==manifest[r['path']]['anomaly_type'] and
              r['ranks'].keys()==a.keys(),'rank methods')
        check(len(r['attention'])==len(r['types']) and abs(sum(r['attention'])-1)<1e-5,'pool weight')
        relevant=[i for i,x in enumerate(r['types']) if x in r['expected']]
        best=max(r['attention'][i] for i in relevant)
        check(1+sum(x>best for x in r['attention'])<=r['ranks'][RANKER]<=
              sum(x>=best for x in r['attention']),'attention hit')
    for method,metrics in a.items():
        ranks=[r['ranks'][method] for r in data]
        check(all(1<=rank<=len(r['types']) for r,rank in zip(data,ranks)),method)
        check(metrics['support']==len(ranks) and close(metrics['mrr'],sum(1/x for x in ranks)/len(ranks)),method)
        for k in (1,3,5):
            check(close(sum(x<=k for x in ranks)/len(ranks),metrics['top'+str(k)]),method)


def main(v,out,diagnostics_only=False):
    stored={r['path']:r for r in lines(v/'predictions.jsonl')}
    manifest={r['path']:r for r in lines(v/'graphs/graph_manifest.jsonl')}
    check(len(stored)==2762 and stored.keys()==manifest.keys(),'input coverage')
    check(all(all(a[k]==stored[p][k] for k in ('task_id','label','split','mr_type','synthetic_anomaly','synthetic_benign'))
              for p,a in manifest.items()),'frozen comparison')
    for name in ['bootstrap','heldout','localization','subsets']+([] if diagnostics_only else ['ablations','timing']):
        meta=load(out/(name+'.json'))
        check(meta['split_sha256']==sha(v/'splits.json') and
              meta['manifest_sha256']==sha(v/'graphs/graph_manifest.jsonl'),name)
        if name!='ablations':
            check(meta['checkpoint_sha256']=='b9d134a10541a9cb39b414631512f532b5b6038f731cb12e29dcdae6fdffd825',name)
    rows=validate_groups(out,manifest,stored)
    intervals(out,rows)
    rankcheck(out,manifest)
    print('PASS 383 primary rows, 11 subgroups, 1000 draws and 189 event rankings')
    validate_families(out,manifest)
    if not diagnostics_only:
        validate_fits(out,manifest)
        record=load(out/'timing.json')
        check(record['n']==2762 and record['decision_changes']==0 and
              close(record['score_seconds']*1000/2762,record['ms_per_pair']),'timing metadata')
        print('PASS timing metadata, 2762 primary decisions reported unchanged')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--diagnostics-only',action='store_true')
    args=parser.parse_args()
    v=args.root if (args.root/'splits.json').exists() else args.root/'data/version_transfer/v25'
    main(v,args.results or v/'screened',args.diagnostics_only)
