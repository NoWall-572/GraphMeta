"""Screened graph-pair diagnostics. No raw logs, LLM calls, or historical examples.
Use the frozen primary checkpoint for scoring. Use the original label/split dictionaries.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import platform
import sys
import time

import torch
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import run_icse_improvement_experiments as core
from evaluate_baselines import _feature_builders, _matrix, _compute_metrics, _select_threshold
from graphmeta.io.graph_dataset import load_graph_pairs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT/'experiments/version_transfer/offline.yaml')
METHODS = ['structure_only','sequence_text_only','graphmeta_tabular']
RANKERS = ['random','marker_heuristic','tabular_difference','graphmeta_ssde_attention']
CHECKPOINT = 'b9d134a10541a9cb39b414631512f532b5b6038f731cb12e29dcdae6fdffd825'
BATCH = 4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def readlines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def write(path, data):
    s = json.dumps(data,indent=2,allow_nan=False)+'\n'
    path.write_bytes(s.encode())


def save_rows(path, rows):
    with path.open('w',encoding='utf8',newline='\n') as fp:
        for r in rows:
            fp.write(json.dumps(r,allow_nan=False)+'\n')


def counters(y, pred):
    bins=Counter(zip(y,pred))
    tp,tn,fp,fn=[int(bins[k]) for k in [(1,1),(0,0),(0,1),(1,0)]]
    p,n=tp+fn,tn+fp
    ba=(tp/p+tn/n)/2 if p and n else None
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,balanced_accuracy=ba,
                specificity=tn/n if n else None, recall=tp/p if p else None)


def fit(X, y, train, val, test):
    # Same training and threshold grid as evaluate_baselines.py, with a cached feature matrix.
    model=make_pipeline(StandardScaler(),LogisticRegression(
        class_weight='balanced',max_iter=2000,solver='liblinear',random_state=42))
    model.fit(X[train],y[train])
    val_scores=model.decision_function(X[val]).astype(float).tolist()
    threshold=_select_threshold(val_scores,y[val].tolist())
    test_scores=model.decision_function(X[test]).astype(float).tolist()
    return threshold,val_scores,test_scores


def rank(records, injected, checkpoint):
    # Reuse the same expected-type mapping and tie ordering as the original evaluator.
    local=[records[i] for i in injected]
    scores,_=core._load_ssde_fol_attention(local,CONFIG,checkpoint,batch_size=BATCH)
    ans=core._localization_eval(local,list(range(len(local))),{'graphmeta_ssde_attention':scores})
    rng=np.random.default_rng(42)
    rows=[]
    for idx,r in enumerate(local):
        types=[core._node_type_name(v) for v in r.fol.node_type.tolist()]
        expected=sorted(core.EXPECTED_LOCALIZATION_TYPES[r.anomaly_type])
        row=dict(path=r.path,types=types,expected=expected,anomaly_type=r.anomaly_type,ranks={})
        if set(types)&set(expected):
            for m in RANKERS:
                raw=(scores[idx] if m==RANKERS[-1] else core._localization_rank_scores(r,m,rng))
                assert len(raw)==len(types) and np.isfinite(raw).all()
                order=np.argsort(-raw).tolist()
                row['ranks'][m]=next(j for j,i in enumerate(order,1) if types[i] in expected)
            row['attention']=np.asarray(scores[idx]).reshape(-1).tolist()
        rows.append(row)
    out={m:ans['overall'][m] for m in RANKERS}
    for m in RANKERS:
        ranks=[r['ranks'][m] for r in rows if m in r['ranks']]
        assert out[m]['support']==len(ranks)
        for k in [1,3,5]:
            assert np.isclose(out[m]['top'+str(k)],np.mean(np.array(ranks)<=k))
    return out,rows


def bootstrap(rows):
    # Retain the original 500 pair draws. Also resample whole issues because each reference is shared.
    # Use the same point estimate (micro BA) in both cases. No threshold refitting.
    y=np.array([r['label'] for r in rows])
    p=np.array([r['prediction'] for r in rows])
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['task_id']].append(i)
    report={}
    draws={}
    for unit,blocks in [('pair',[[i] for i in range(len(rows))]),('issue',[groups[k] for k in sorted(groups)])]:
        rng=np.random.default_rng(42)
        values=[]
        draws[unit]=[]
        for _ in range(500):
            sample=rng.choice(len(blocks),size=len(blocks),replace=True).tolist()
            ids=[i for b in sample for i in blocks[b]]
            ba=counters(y[ids],p[ids])['balanced_accuracy']
            assert ba is not None
            values.append(ba)
            draws[unit].append(sample)
        lo,hi=np.percentile(values,[2.5,97.5])
        report[unit]=dict(draws=len(values),units=len(blocks),mean=float(np.mean(values)),
                          lower=float(lo),upper=float(hi))
    return report,draws


def run(v, out, checkpoint, timing):
    torch.set_num_threads(1)
    np.random.seed(42)
    torch.manual_seed(42)
    out.mkdir(parents=True,exist_ok=True)
    assert sha(v/'splits.json')=='8713eab5f6f0abba7131d5a47afc6a663586fc2bdeb69cef7e4fc58a54cade57'
    assert sha(v/'graphs/graph_manifest.jsonl')=='3eb949d8428a65320fe1b168f95eb7d7a1e81f717262a519f714872ed274210c'
    rows=readlines(v/'predictions.jsonl')
    saved={r['path']:r for r in rows}
    assert len(rows)==len(saved)==2762
    start=time.perf_counter()
    recs=load_graph_pairs(v/'graphs')
    elapsed=time.perf_counter()-start
    train,val,test=core._scenario_indices(recs,v/'splits.json')
    assert [len(train),len(val),len(test)]==[1959,420,383]
    assert len(recs)==len({r.path for r in recs})==2762
    for split,idset in zip(('train','val','test'),(train,val,test)):
        for i in idset:
            a=saved[recs[i].path]
            assert a['split']==split and all(a[k]==getattr(recs[i],k) for k in (
                'task_id','label','mr_type','synthetic_anomaly','synthetic_benign','anomaly_family','anomaly_type'))
    stamp=dict(checkpoint_sha256=sha(checkpoint),split_sha256=sha(v/'splits.json'),
               manifest_sha256=sha(v/'graphs/graph_manifest.jsonl'),seed=42,batch_size=BATCH,
               torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,
               python=platform.python_version(),torch_cpu_threads=torch.get_num_threads())
    assert stamp['checkpoint_sha256']==CHECKPOINT
    if timing:
        scores,t,sec=core._load_ssde_scores(recs,CONFIG,checkpoint,batch_size=BATCH)
        assert len(scores)==2762 and t==load(v/'results.json')['best_threshold']
        diff=max(abs(saved[r.path]['probability']-s) for r,s in zip(recs,scores))
        mismatches=sum(saved[r.path]['prediction']!=int(s>=t) for r,s in zip(recs,scores))
        payload=dict(stamp,load_seconds=elapsed,score_seconds=sec,ms_per_pair=1000*sec/len(scores),
                     n=len(scores),threshold=t,max_absolute_score_change=diff,decision_changes=mismatches)
        print('Timing',payload,flush=True)
        write(out/'timing.json',payload)
        assert mismatches==0
        return
    tests=[saved[recs[i].path] for i in test]
    ci,draws=bootstrap(tests)
    # Preserve draws for a stand-alone audit without a numpy installation.
    write(out/'bootstrap.json',dict(stamp,estimate=load(v/'results.json')['test']['balanced_accuracy'],intervals=ci))
    write(out/'bootstrap_draws.json',draws)
    print('Bootstrap',ci,flush=True)
    injected=[i for i in test if recs[i].synthetic_anomaly]
    assert len(injected)==189
    loc,ranks=rank(recs,injected,checkpoint)
    write(out/'localization.json',dict(stamp,methods=loc,n_injected=len(injected)))
    save_rows(out/'node_ranks.jsonl',ranks)
    print('Localization',loc,flush=True)
    y=np.array([r.label for r in recs])
    builders=_feature_builders()
    controls=load(v/'baselines.json')['scenarios'][0]['methods']
    counts=[core._node_count(recs[i]) for i in test]
    print('lengths',dict(Counter(counts)),flush=True)
    test_rows=[dict(path=a['path'],task_id=a['task_id'],label=a['label'],nodes=c,
                    base_mr=core._base_mr(recs[i]),graphmeta_ssde=a['prediction'])
               for i,c,a in zip(test,counts,tests)]
    family={}
    decisions=[]
    for m in METHODS:
        X=_matrix(recs,range(len(recs)),builders[m])
        if m!='structure_only':
            t,_,scores=fit(X,y,train,val,test)
            met=_compute_metrics(scores,y[test].tolist(),t)
            assert all(np.isclose(met[k],controls[m]['test'][k],rtol=1e-6) for k in
                       ['balanced_accuracy','roc_auc','average_precision','tp','tn','fp','fn'])
            for r,s in zip(test_rows,scores):
                r[m]=int(s>=t)
                r[m+'_score']=s
                r[m+'_threshold']=t
        for fam in core.ANOMALY_FAMILIES:
            tr=[i for i in train if recs[i].anomaly_family!=fam]
            va=[i for i in val if recs[i].anomaly_family!=fam]
            positives=[i for i in injected if recs[i].anomaly_family==fam]
            te=[i for i in test if core._is_real_normal(recs[i])]+positives
            assert len(te)==128+len(positives) and len(positives)>0
            t,vs,ts=fit(X,y,tr,va,te)
            payload=family.setdefault(fam,dict(train=len(tr),val=len(va),heldout_positives=len(positives),
                                              real_normal_negatives=128,methods={}))
            payload['methods'][m]=_compute_metrics(ts,y[te].tolist(),t)
            for split,ids,scores in [('val',va,vs),('test',te,ts)]:
                decisions.extend(dict(family=fam,method=m,split=split,path=recs[i].path,label=int(y[i]),
                                      score=s,prediction=int(s>=t)) for i,s in zip(ids,scores))
        print('Completed',m,flush=True)
    write(out/'heldout.json',dict(stamp,families=family))
    save_rows(out/'heldout_scores.jsonl',decisions)
    assert sum(x['heldout_positives'] for x in family.values())==189
    groups=defaultdict(list)
    for r in test_rows:
        size=r['nodes']
        groups['short' if size<=14 else 'medium' if size==15 else 'long'].append(r)
        mr=r['base_mr'].split('_')[0]
        groups['mr7_8' if mr in ('mr7','mr8') else mr].append(r)
    breakdown={}
    for k,cases in groups.items():
        labels=[r['label'] for r in cases]
        breakdown[k]=dict(positive=sum(labels),negative=len(cases)-sum(labels),
                          methods={m:counters(labels,[a[m] for a in cases]) for m in
                                   ('sequence_text_only','graphmeta_tabular','graphmeta_ssde')})
    assert sum(g['positive']+g['negative'] for g in breakdown.values())==766
    write(out/'subsets.json',dict(stamp,by_group=breakdown))
    save_rows(out/'subset_predictions.jsonl',test_rows)
    print('Finished',len(decisions),'family scores',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v25',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,help='Defaults to ssde.pt in --v25')
    parser.add_argument('--timing',action='store_true')
    args=parser.parse_args()
    run(args.v25,args.out,args.checkpoint or args.v25/'ssde.pt',args.timing)
