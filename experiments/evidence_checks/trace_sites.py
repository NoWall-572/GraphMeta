"""Recover edit provenance and measure sensitivity of the original, frozen SSDE.
Needs the local private master logs. Writes indices and numeric evidence only.
"""
import os
for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[name]='1'
os.environ['HF_HUB_OFFLINE']='1'
from protocol import *
from collections import Counter
from types import SimpleNamespace
from copy import copy
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch
from graphmeta.benchmark.anomalies import _clone_trace,_MUTATORS,generate_synthetic_anomalies
from graphmeta.graph.build import build_graph
from graphmeta.io.trace import normalize_trace_payload
from train_eval import _batch_tuple,_collate,SSDE

private=ROOT/'data/version_transfer'
def events(t):
    # Stable timestamp order is the same as build_graph, including timestamp ties.
    return sorted([*t.messages,*t.actions,*t.states],key=lambda a:a.timestamp)
def mark(ref,kind):
    f=_clone_trace(ref)
    original=events(f)
    slot={id(o):i for i,o in enumerate(original)}
    _MUTATORS[kind](f)
    base=events(ref)
    ids=[slot.get(id(o)) for o in events(f)]
    # Retain references to old Python objects until after the identity join.
    sites=[i for i,(k,o) in enumerate(zip(ids,events(f))) if k is None or o!=base[k]]
    deleted=sorted(set(range(len(original)))-set(ids))
    return f,sites,deleted,ids

class Cached:
    """Reuse the release embeddings of each surviving event. Rebuild all positions and graph edges."""
    config=SimpleNamespace(legacy_state_hash=True)
    def __init__(self,g,idx):
        self.g,self.idx=g,iter(idx)
        self.text_dim,self.vision_dim=g.text_x.shape[1],g.vision_x.shape[1]
    def encode_event(self,kind,payload):
        i=next(self.idx)
        g=self.g
        assert int(g.node_type[i])==['message','action','state'].index(kind)
        return g.text_x[i],g.vision_x[i],float(g.text_mask[i]),float(g.visual_mask[i])
def validate(t,g):
    assert len(events(t))==g.num_nodes
    h=build_graph(t,Cached(g,range(g.num_nodes)))
    for k in ('x','node_type','edge_index','edge_attr','node_time'):
        assert torch.equal(h[k],g[k]),(t.task_id,k,h[k].shape,g[k].shape,float((h[k]-g[k]).abs().max()))
def minus(t,g,i):
    es=events(t)
    assert len(es)>1
    c=copy(t)
    for key in ('messages','actions','states'):
        setattr(c,key,[e for e in getattr(t,key) if e is not es[i]])
    return build_graph(c,Cached(g,[k for k in range(len(es)) if k!=i]))
def get_refs():
    needed={int(r['raw_line']):r['trace_id'] for r in tab(D/'audit/trace_audit.csv')
            if r['split']=='test' and r['mr']=='mr0_identity'}
    z={}
    with (ROOT/'data/traces/metagpt/metagpt_traces.jsonl').open(encoding='utf-8-sig') as f:
        for j,s in enumerate(f,1):
            if j in needed:
                t=normalize_trace_payload(json.loads(s))
                assert t.trace_id==needed[j]
                z[t.trace_id]=t
    assert len(z)==len(needed)==21
    for path in (private/'v26/attempts').glob('*.json'):
        t=normalize_trace_payload(load(path))
        if t.metadata['mr_type']=='mr0_identity':
            assert t.metadata['model']=='mimo-v2.6-pro'
            z[t.trace_id]=t
    assert len(z)==23
    return z
def infer(model,src,graphs):
    logits=[]
    for j in range(0,len(graphs),4):
        a,b,_=_collate([(src,g,0) for g in graphs[j:j+4]])
        r=model(_batch_tuple(a),_batch_tuple(b))
        if j==0:
            att=r.fol_attention[b.batch==0].tolist()
        logits+=r.score.tolist()
    return logits,att
def evidence(model,version,row,ref,attention,hashes):
    name=row['path']
    graph=private/version/'graphs'/name
    assert graph.resolve().is_relative_to((private/version/'graphs').resolve())
    if version=='v25':
        assert sha(graph)==hashes['v25/graphs/'+name]
    # The two supplementary pilot tasks are local, trusted graph files.
    p=torch.load(graph,map_location='cpu',weights_only=False)
    assert (p['task_id'],p['split'],p['label'],p['source_trace_id'])==(row['task_id'],'test',1,ref.trace_id)
    assert p['synthetic_anomaly'] and p['base_trace_id']==ref.trace_id
    kind=p['anomaly_type']
    t,sites,removed,ids=mark(ref,kind)
    expected=generate_synthetic_anomalies([ref],anomaly_types=[kind])[0]
    assert expected.trace_id==p['followup_trace_id'] and events(t)==events(expected)
    x,y=p['src'],p['fol']
    validate(ref,x)
    validate(t,y)
    assert sites
    # The ranking algorithms below see no site labels, edit names or expected types.
    # Normalized position and neighbor time deltas do not enter the novelty baseline.
    fx,fy=[torch.cat([g.x[:,:3],g.x[:,7:]],dim=1) for g in (x,y)]
    novelty=(fy[:,None,:]-fx[None,:,:]).square().sum(-1).min(-1).values.tolist()
    gs=[y,x]+[minus(t,y,i) for i in range(y.num_nodes)]
    scores,att=infer(model,x,gs)
    prob=torch.tensor(scores).sigmoid().tolist()
    assert abs(prob[0]-row['probability'])<1e-5 and int(prob[0]>=T)==row['prediction']
    if version=='v25':
        orig=attention[name]['attention']
        assert len(orig)==len(att) and max(abs(a-b) for a,b in zip(orig,att))<1e-5
        att=orig
    types=[['message','action','state'][int(k)] for k in y.node_type]
    if version=='v25':assert types==attention[name]['types']
    single=len(sites)==1 and not removed
    if single and ids[sites[0]] is None:
        q=gs[2+sites[0]]
        for field in ['x','node_time','edge_index','edge_attr','text_x','vision_x','visual_mask']:
            assert torch.allclose(q[field],x[field],atol=1e-6),field
    return dict(version=version,task=p['task_id'],path=name,operator=kind,types=types,sites=sites,
                removed_source=removed,source_index=ids,single=single,logit=scores[0],reference_logit=scores[1],
                minus_logit=scores[2:],attention=att,novel=novelty,alarm=prob[0]>=T,reference_alarm=prob[1]>=T,
                minus_alarms=[a>=T for a in prob[2:]])
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    ck=D/'v25/ssde.pt'
    assert sha(ck)==CK
    state=torch.load(ck,map_location='cpu',weights_only=True)
    cfg=dict(state['config'])
    assert cfg.pop('feature_mask')=='none' and state['threshold']==T
    model=SSDE(**cfg).eval()
    model.load_state_dict(state['state_dict'],strict=True)
    hashes={k:h for h,k in [s.split('  ',1) for s in (D/'SHA256SUMS').read_text().splitlines()]}
    attention=unique(rows(D/'v25/screened/node_ranks.jsonl'),lambda r:r['path'])
    refs=get_refs()
    all_rows=[]
    for v,n in [('v25',189),('v26',18)]:
        m=unique(rows(private/v/'graphs/graph_manifest.jsonl'),lambda r:r['path'])
        cases=[r for r in rows(D/v/'predictions.jsonl') if r['split']=='test' and r['synthetic_anomaly']]
        assert len(cases)==n
        for i,r in enumerate(cases):
            ref=refs[m[r['path']]['source_trace_id']]
            all_rows.append(evidence(model,v,r,ref,attention,hashes))
            if i%40==0: print('validated',v,i+1,flush=True)
    linefile('sites.jsonl',all_rows)
    for v in ('v25','v26'):
        z=[r for r in all_rows if r['version']==v]
        print(v,len(z),Counter((r['single'],bool(r['removed_source'])) for r in z))
        print(compare([r for r in z if r['single']]))
if __name__=='__main__':main()
