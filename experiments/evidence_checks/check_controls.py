"""Independently check the controls with the original release implementation and CPU weights."""
from protocol import *
import math, os
from collections import defaultdict,Counter
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
code=ROOT/'release/github/graphmeta-public'
if not code.exists():code=ROOT
sys.path[:0]=[str(code/'scripts'),str(code/'src')]
import torch, graphmeta
from train_eval import _batch_tuple,_collate,SSDE
assert Path(graphmeta.__file__).resolve().is_relative_to(code.resolve())
def fingerprint(g):
    # Look only at event payload and type, ignoring time, index and neighborhood.
    return [bytes(row.contiguous().numpy()) for row in torch.cat([g.x[:,:3],g.x[:,7:]],1)]
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assert sha(D/'v25/ssde.pt')==CK
    state=torch.load(D/'v25/ssde.pt',weights_only=True,map_location='cpu')
    opt=dict(state['config'])
    assert opt.pop('feature_mask')=='none' and state['threshold']==T
    model=SSDE(**opt).eval()
    model.load_state_dict(state['state_dict'],strict=True)
    hashes={k:h for h,k in [s.split('  ',1) for s in (D/'SHA256SUMS').read_text().splitlines()]}
    sites=unique(rows(OUT/'sites.jsonl'),lambda r:(r['version'],r['path']))
    checks=[]
    for version in ['v25','v26']:
        refs={}
        for r in rows(D/version/'predictions.jsonl'):
            if r['split']!='test':continue
            key=r['path']
            base=(D if version=='v25' else ROOT/'data/version_transfer')/version/'graphs'
            gf=base/key
            assert gf.resolve().is_relative_to(base.resolve())
            if version=='v25':assert sha(gf)==hashes['v25/graphs/'+key]
            obj=torch.load(gf,map_location='cpu',weights_only=False)
            x,y=obj['src'],obj['fol']
            task=r['task_id']
            assert task==obj['task_id'] and r['label']==obj['label'] and r['threshold']==T
            if task not in refs:
                a,b,_=_collate([(x,x.clone(),0)])
                v=model(_batch_tuple(a),_batch_tuple(b)).score.item()
                assert math.isfinite(v)
                refs[task]=(obj['source_trace_id'],x,v)
            tr,ref,v=refs[task]
            assert obj['source_trace_id']==tr and all(torch.equal(ref[k],x[k]) for k in ref.keys())
            g=set(fingerprint(x))
            changed=[i for i,z in enumerate(fingerprint(y)) if z not in g]
            kind='injection' if r['synthetic_anomaly'] else 'benign' if r['synthetic_benign'] else 'failure' if r['label'] else 'completed'
            if kind=='injection':
                s=sites[version,key]
                assert abs(v-s['reference_logit'])<2e-5 and s['alarm']==r['prediction']
                assert changed==[i for i,t in enumerate(s['novel']) if t>0]
            checks.append(dict(version=version,task=task,condition=r['mr_type'],kind=kind,label=r['label'],prediction=r['prediction'],
                             probability=r['probability'],identity_prob=1/(1+math.exp(-v)),novel=len(changed),nodes=y.num_nodes))
        assert len(refs)==(21 if version=='v25' else 2)
        print(version,'identity alarms',sum(1/(1+math.exp(-v))>=T for _,_,v in refs.values()),'/',len(refs),flush=True)
    table('controls.csv',checks)
    print(Counter((r['version'],r['kind'],bool(r['novel'])) for r in checks))
if __name__=='__main__':main()
