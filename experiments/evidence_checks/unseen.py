"""Re-score trusted, held-out graph batches from other LLM versions on CPU.
No API calls. No training. Target labels, versions and edits must come from an audited run.
"""
from protocol import *
import argparse,math,os
from collections import Counter
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]

def group(r):
    assert type(r['synthetic_anomaly']) is bool and type(r['synthetic_benign']) is bool
    assert r['label'] in (0,1)
    assert not (r['synthetic_anomaly'] and r['synthetic_benign'])
    if r['synthetic_anomaly']:
        assert r['label']==1 and r['mr_type'].startswith('anomaly_')
        return 'injection'
    if r['synthetic_benign']:
        assert r['label']==0 and r['mr_type'].startswith('benign_')
        return 'benign'
    assert not r['mr_type'].startswith(('anomaly_','benign_','mr0_'))
    return 'observed'

def validate(tgt,baseline):
    a=unique(tgt,lambda z:(z['task_id'],z['mr_type']))
    assert a and set(a)<=set(baseline), 'Expected matched, held-out tasks and conditions'
    versions={r['model'] for r in tgt}
    assert len(versions)==1 and not versions & {'','mimo-v2.5-pro',None,'unknown'}
    refs={}
    for k,r in a.items():
        p=baseline[k]
        assert r['split']==p['split']=='test' and r['platform']==p['platform']=='metagpt'
        assert r['source_trace_id'] and r['followup_trace_id'] and not r['source_missing']
        assert r['source_trace_id']!=r['followup_trace_id']
        assert refs.setdefault(k[0],r['source_trace_id'])==r['source_trace_id']
        assert group(r)==group(p)
        if group(r)!='observed':
            assert r['base_trace_id']==r['source_trace_id'] and r['label']==p['label']
    assert len(set(refs.values()))==len(refs)
    unique(tgt,lambda z:z['path'])
    unique(tgt,lambda z:z['followup_trace_id'])
    return versions.pop()

def metrics(rs):
    tp,fn,tn,fp=[sum(r['label']==y and r['alarm']==p for r in rs) for y,p in [(1,1),(1,0),(0,0),(0,1)]]
    return dict(pairs=len(rs),issues=len({r['task'] for r in rs}),tp=tp,fn=fn,tn=tn,fp=fp,
                positive_issues=len({r['task'] for r in rs if r['label']}),
                recall=tp/(tp+fn) if tp+fn else None,specificity=tn/(tn+fp) if tn+fp else None,
                status_flips=sum(r['label']!=r['old_label'] for r in rs),
                decision_flips=sum(r['alarm']!=r['old_alarm'] for r in rs),
                score_shift_max=max((abs(r['probability']-r['old_prob']) for r in rs),default=None))

def run(batches):
    import torch
    from train_eval import SSDE,_batch_tuple,_collate
    torch.set_num_threads(1)
    f=D/'v25/ssde.pt'
    assert sha(f)==CK
    state=torch.load(f,map_location='cpu',weights_only=True)
    cfg=dict(state['config'])
    assert cfg.pop('feature_mask')=='none' and state['threshold']==T
    model=SSDE(**cfg).eval()
    model.load_state_dict(state['state_dict'],strict=True)
    base=unique([r for r in rows(D/'v25/predictions.jsonl') if r['split']=='test'],lambda r:(r['task_id'],r['mr_type']))
    assert len(base)==383 and all(r['threshold']==T and (r['probability']>=T)==r['prediction'] for r in base.values())
    summary={}
    for batch in batches:
        graph_dir=batch/'graphs'
        entries=rows(graph_dir/'graph_manifest.jsonl')
        version=validate(entries,base)
        assert version not in summary
        results=[]
        cached=unique(rows(batch/'predictions.jsonl'),lambda r:r['path']) if (batch/'predictions.jsonl').exists() else None
        if cached is not None:assert set(cached)=={r['path'] for r in entries}
        for m in entries:
            path=graph_dir/m['path']
            assert path.resolve().is_relative_to(graph_dir.resolve())
            # PyG files contain pickled objects. Use only the trusted local collection.
            obj=torch.load(path,weights_only=False,map_location='cpu')
            for k in ['task_id','label','split','mr_type','model','source_trace_id','followup_trace_id','platform',
                      'synthetic_benign','synthetic_anomaly']:
                assert obj[k]==m[k],k
            with torch.inference_mode():
                a,b,_=_collate([(obj['src'],obj['fol'],0)])
                prob=model(_batch_tuple(a),_batch_tuple(b)).score.sigmoid().item()
            assert math.isfinite(prob)
            if cached is not None:
                r=cached[m['path']]
                assert abs(prob-r['probability'])<1e-5 and r['threshold']==T and (prob>=T)==r['prediction'] and r['label']==m['label']
            p=base[m['task_id'],m['mr_type']]
            results.append(dict(task=m['task_id'],condition=m['mr_type'],stratum=group(m),label=m['label'],alarm=int(prob>=T),
               probability=prob,old_label=p['label'],old_alarm=p['prediction'],old_prob=p['probability'],graph_sha256=sha(path)))
        strata={k:metrics([r for r in results if r['stratum']==k]) for k in ['observed','injection','benign']}
        summary[version]=dict(strata=strata,matched=results,manifest_sha256=sha(graph_dir/'graph_manifest.jsonl'))
        print(version,strata)
    return dict(checkpoint=CK,threshold=T,targets=summary)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batches',nargs='+',type=Path,help='Trusted local folders with graphs/graph_manifest.jsonl and graph tensors')
    parser.add_argument('--out',type=Path,default=OUT/'transfer_replay.json')
    args=parser.parse_args()
    result=run(args.batches)
    args.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
