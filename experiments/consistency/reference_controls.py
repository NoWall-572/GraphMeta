"""Compare the paired input with the follow-up alone and check two endpoint rules."""
from train import ROOT,D,OUT,load,rows,tab,torch,save,sha,metrics
from graphmeta.io.graph_dataset import GraphPairRecord,load_graph_pairs
from torch_geometric.data import Data
import evaluate_baselines as b
import train_eval as train
from graphmeta.models.ssde import SSDE
import argparse,numpy as np
from pathlib import Path
from collections import Counter
BASE=OUT.parent
def result(y,p):
    z=metrics([dict(label=l,alarm=q) for l,q in zip(y,p,strict=True)])
    z['f1']=2*z['tp']/max(1,2*z['tp']+z['fp']+z['fn'])
    return z
def describe(cases,methods):
    report={}
    for k in methods:
        sub=[r for r in cases if k in r['out']]
        if not sub:continue
        report[k]=result([r['label'] for r in sub],[r['out'][k] for r in sub])
    return report
def pipeline(out,linear=False):
    torch.set_num_threads(1)
    v=D/'v25'
    files={n:h for h,n in [s.split('  ',1) for s in (D/'SHA256SUMS').read_text().splitlines()]}
    manifest=rows(v/'graphs/graph_manifest.jsonl')
    for row in manifest:
        p=v/'graphs'/row['path']
        assert p.resolve().is_relative_to((v/'graphs').resolve()) and sha(p)==files['v25/graphs/'+row['path']]
    rec=load_graph_pairs(v/'graphs')
    splits=b._split_indices_from_file(rec,v/'splits.json')
    assert list(map(len,splits))==[1959,420,383] and len(rec)==2762
    sources={r.task_id:r.src for r in rec}
    a={t['path']:t for t in tab(D/'audit/pair_audit.csv')}
    audit={t['raw_line']:t for t in tab(D/'audit/trace_audit.csv')}
    ledger={r['attempt']:r for r in load(BASE/'ledger.json') if r['slot']=='primary'}
    G=torch.load(BASE/'cross_graphs.pt',weights_only=True,map_location='cpu')
    cases=[]; graphs=[]; base={r['path']:r for r in rows(v/'predictions.jsonl')}
    def add(r,split,cat):
        cases.append(dict(id=r.path,task=r.task_id,split=split,category=cat,label=r.label,out={},scores={}))
        graphs.append(r)
        return cases[-1]
    for j,part in enumerate(['train','val','test']):
        for i in splits[j]:
            r=rec[i]
            t=a[r.path]
            assert t['split']==part and int(t['label'])==r.label
            z=add(r,part,t['category'])
            z['overlap']=bool(int(t['shared_split_flag']))
            if t['category'] in ('runtime','completed'):
                e=audit[t['followup_line']]
                assert e['trace_id']==r.followup_trace_id and e['split']==part
                z['out'].update(exit=int(e['returncode']!='0'),files=int(e['design_pair']=='0'))
            if part=='test':z['out']['frozen']=int(base[r.path]['prediction'])
    for t in load(BASE/'cross.json'):
        r=ledger[t['attempt']]
        assert t['label']==int(r['status']!='completed') and t['task']==r['task']
        x=Data(**G[f"{t['model']}/{t['i']}/run"])
        z=add(GraphPairRecord(sources[t['task']],x,t['label'],t['mr'],task_id=t['task'],path=t['attempt']),'local',t['model'])
        z['out'].update(exit=int(r['code']!=0),files=int(not r['artifacts']),aligned=int(t['alarm']))
    assert len(ledger)==len(cases)-2762==24
    # The same train rows, regularization, scaler and validation threshold rule as Table 4.
    limits={}
    def put(key,scores,cut):
        limits[key]=float(cut)
        for z,vv in zip(cases,scores,strict=True):
            if z['split']=='train':continue
            z['scores'][key]=float(vv)
            z['out'][key]=int(vv>=cut)
    tt=[i for i,z in enumerate(cases) if z['split']=='train']
    vv=[i for i,z in enumerate(cases) if z['split']=='val']
    ee=list(range(len(tt)+len(vv),len(cases)))
    archive=load(v/'baselines.json')['scenarios'][0]['methods']
    for mode,name,baseline in [('text','text','sequence_text_only'),('all','tabular','graphmeta_tabular')]:
        for how in ['paired','follow']:
            key=name+'_'+how
            fn=b._feature_builders()[baseline] if how=='paired' else lambda r:b._pool_graph(r.fol,mode=mode)
            st,sv,se,cut=b._fit_scores(graphs,tt,vv,ee,fn)
            put(key,st+sv+se,cut)
            if how=='paired':
                z=archive[baseline]['test']
                assert abs(z['threshold']-cut)<1e-5,(key,cut,z['threshold'])
                got=describe([r for r in cases if r['split']=='test'],[key])[key]
                for q in ('tp','tn','fp','fn'):assert z[q]==got[q]
    if not linear:
        for how in ['paired','follow']:
            w=torch.load(out/(how+'.pt'),map_location='cpu',weights_only=True)
            cfg=dict(w['config'])
            assert cfg.pop('feature_mask')=='none'
            net=SSDE(**cfg).eval();net.load_state_dict(w['state_dict'])
            scor=[]
            with torch.inference_mode():
                for i in range(0,len(graphs),4):
                    a1,a2,_=train._collate([(r.src if how=='paired' else r.fol,r.fol,r.label) for r in graphs[i:i+4]])
                    scor+=net(train._batch_tuple(a1),train._batch_tuple(a2)).score.sigmoid().view(-1).tolist()
            key='ssde_'+how
            put(key,scor,w['threshold'])
            if (out/(how+'.jsonl')).exists():
                pred={r['path']:r for r in rows(out/(how+'.jsonl'))}
                assert len(pred)==2762
                for z in cases:
                    if z['split'] in ('val','test'):
                        p=pred[z['id']]
                        assert abs(z['scores'][key]-p['probability'])<1e-5 and z['out'][key]==p['prediction']
    summary=summarize(cases,limits)
    for s in ['test','observed','local']:
        print(s,{k:(r['tp'],r['tn'],r['fp'],r['fn'],round(r['ba'],4)) for k,r in summary[s].items()},flush=True)
    if not linear:
        # Keep observed training rule outputs only for checking denominators.
        out.mkdir(exist_ok=True,parents=True)
        for p,z in [('decisions',cases),('summary',summary)]:
            f=out/(p+'.json')
            if f.exists():
                old=load(f)
                if p=='decisions':
                    for a1,a2 in zip(z,old,strict=True):
                        assert a1['out']==a2['out'] and a1['id']==a2['id']
                        assert all(abs(x-a2['scores'][k])<1e-5 for k,x in a1['scores'].items())
                else:assert {k:r for k,r in z.items() if k!='thresholds'}=={k:r for k,r in old.items() if k!='thresholds'}
            else:save(f,z)
def summarize(cases,limits):
    test=[z for z in cases if z['split']=='test']
    seen=[z for z in test if 'files' in z['out']]
    real=[z for z in cases if z['split']!='local' and 'files' in z['out']]
    local=[z for z in cases if z['split']=='local']
    assert (len(real),len(seen),len(test),len(local))==(950,131,383,24)
    methods=list(limits)+['frozen','aligned']
    summary=dict(thresholds=limits,test=describe(test,methods),observed=describe(seen,methods+['exit','files']),
        all_observed=describe(real,['exit','files']),local=describe(local,methods+['aligned','exit','files']),
        edited=describe([r for r in test if 'files' not in r['out']],methods),
        nonoverlap=describe([r for r in test if not r['overlap']],methods),disagreements={})
    for f in ['text','tabular','ssde']:
        a,b=f+'_paired',f+'_follow'
        if a in limits:
            for split,rs in [('test',test),('local',local)]:
                summary['disagreements'][f+'_'+split]=dict(Counter('paired' if z['out'][a]==z['label'] else 'follow'
                    for z in rs if z['out'][a]!=z['out'][b]))
    return summary
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=BASE/'control_fit')
    parser.add_argument('--linear',action='store_true')
    args=parser.parse_args()
    pipeline(args.directory,args.linear)
