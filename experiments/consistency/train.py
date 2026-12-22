"""Train aligned SSDE add-on heads on the original training issues. No changes to parent weights."""
import os,sys,json,hashlib,csv,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'experiments/evidence_checks')]
import torch
from torch.nn import functional as F
from protocol import D,CK,T,sha,rows,tab,load,unique
from trace_sites import mark,validate,events
from graphmeta.io.trace import normalize_trace_payload
from graphmeta.models.aligned_ssde import align,ConsistencyHead,EventHead,load_aligned
OUT=ROOT/'data/consistency/model'
if not (OUT/'aligned.pt').exists() and (D.parent/'consistency/model/aligned.pt').exists():
    OUT=D.parent/'consistency/model'
OUT.mkdir(exist_ok=True,parents=True)
def save(p,v):p.write_bytes((json.dumps(v,allow_nan=False,indent=2)+'\n').encode())
def dataset():
    splits=load(D/'v25/splits.json')['splits']
    groups={k:set(v['task_ids']) for k,v in splits.items()}
    assert [len(groups[k]) for k in ['train','val','test']]==[107,23,21]
    assert len(set.union(*groups.values()))==sum(map(len,groups.values()))==151
    assert sha(D/'v25/ssde.pt')==CK
    assert sha(D/'v25/predictions.jsonl')=='6bda71d8626342ef7a9768218d48feb968f28eae3186b52d430ae067ce2ba773'
    hashes={k:h for h,k in [s.split('  ',1) for s in (D/'SHA256SUMS').read_text().splitlines()]}
    ref_no={int(r['raw_line']):r for r in tab(D/'audit/trace_audit.csv') if r['mr']=='mr0_identity'}
    refs={}
    archive=ROOT/'data/traces/metagpt/metagpt_traces.jsonl'
    if archive.is_file():
        with archive.open(encoding='utf-8-sig') as fp:
            for i,s in enumerate(fp,1):
                if i in ref_no:
                    r=ref_no[i]; t=normalize_trace_payload(json.loads(s))
                    assert t.trace_id==r['trace_id'] and t.task_id==r['task_id'] and t.task_id in groups[r['split']]
                    refs[t.task_id]=t
        assert len(refs)==151
    ref_ids={r['task_id']:r['trace_id'] for r in ref_no.values()}
    records=rows(D/'v25/predictions.jsonl')
    assert len(records)==len({r['path'] for r in records})==2762
    for part in ['train','val','test']:
        pack=[]
        path_labels=OUT/('sites_'+part+'.json')
        labels={} if refs else load(path_labels)
        for r in records:
            if r['split']!=part:continue
            path=D/'v25/graphs'/r['path']
            assert path.resolve().is_relative_to((D/'v25/graphs').resolve())
            assert sha(path)==hashes['v25/graphs/'+r['path']]
            g=torch.load(path,map_location='cpu',weights_only=False)
            assert all(r[k]==g[k] for k in ['task_id','label','split','anomaly_type','mr_type','synthetic_anomaly','synthetic_benign'])
            assert r['task_id'] in groups[part] and r['threshold']==T
            assert ref_ids[r['task_id']]==g['source_trace_id']
            a=align(g['src'],g['fol'])
            gold=removed=ids=[]
            if r['synthetic_anomaly']:
                assert g['base_trace_id']==g['source_trace_id']
                if refs:
                    t,gold,removed,ids=mark(refs[r['task_id']],r['anomaly_type'])
                    validate(t,g['fol'])
                    labels[r['path']]=[gold,removed,ids]
                else:
                    gold,removed,ids=labels[r['path']]
                assert len(ids)==a.n_follow
                assert sorted(set(range(g['src'].num_nodes))-set(ids))==removed
                assert gold and max(gold)<a.n_follow
            pack.append(dict(row=r,align=a,gold=gold,removed=removed,ids=ids))
        assert len(pack)=={'train':1959,'val':420,'test':383}[part]
        if refs:save(path_labels,labels)
        assert len(labels)==sum(bool(z['gold']) for z in pack)
        print('Verified',part,len(pack),'edited pairs',sum(bool(z['gold']) for z in pack),flush=True)
        yield pack

def matrix(pack):
    y=torch.tensor([z['row']['label'] for z in pack]).float()
    logits=torch.tensor([z['row']['score'] for z in pack]).float()
    d=torch.stack([z['align'].graph for z in pack])
    return y,logits,d

def sites(pack):
    # All supervised events come from known edits. Benign edits are negative controls.
    # Failing observed logs have no event ground truth and contribute no localization loss.
    flat,ys=[],[]
    for z in pack:
        if not (z['gold'] or z['row']['synthetic_benign']):continue
        flat.append(z['align'].event)
        ys.extend(int(i in z['gold']) for i in range(z['align'].n_follow))
    return torch.cat(flat),torch.tensor(ys).float()

def fit(train,val):
    cons=ConsistencyHead(T)
    y,b,x=matrix(train)
    v,bl,dx=matrix(val)
    xx,yy=sites(train)
    xv,yv=sites(val)
    loc=EventHead(xx.shape[1])
    pos=(1-yy).sum()/yy.sum()
    opt=torch.optim.AdamW([*cons.parameters(),*loc.parameters()],lr=.025,weight_decay=.001)
    trace=[]
    best=float('inf')
    for step in range(1,101):
        opt.zero_grad()
        ds=cons(b,x)
        # The limiting identity logit (worst possible backbone score) is identical for
        # every reference. Penalize that upper bound once with the negative identity label.
        worst=cons(torch.tensor(80.),torch.zeros_like(x[0]))
        identity=F.softplus(worst)
        cls=F.binary_cross_entropy_with_logits(ds,y)
        site=F.binary_cross_entropy_with_logits(loc(xx),yy,pos_weight=pos)
        loss=cls+site+.25*identity
        assert loss.isfinite()
        loss.backward()
        opt.step()
        with torch.no_grad():
            val_ce=F.binary_cross_entropy_with_logits(cons(bl,dx),v)
            val_site=F.binary_cross_entropy_with_logits(loc(xv),yv,pos_weight=pos)
            objective=float(val_ce+val_site)
            trace.append(dict(epoch=step,classification=float(cls),site=float(site),identity=float(identity),
                              val_cls=float(val_ce),val_sites=float(val_site),objective=objective))
            if objective<best:
                best=objective
                torch.save(dict(base_sha256=CK,threshold=T,width=xx.size(1),consistency=cons.state_dict(),
                     localizer=loc.state_dict(),epoch=step),OUT/'heads.pt')
    save(OUT/'history.json',trace)
    print('Train site targets',len(yy),int(yy.sum()),'val',len(yv),'best',best,flush=True)
    return dict(training_sites=len(yy),training_targets=int(yy.sum()),validation_sites=len(yv),
                training_injections=sum(bool(z['gold']) for z in train),validation_injections=sum(bool(z['gold']) for z in val))

def metrics(z):
    tp,fn,tn,fp=[sum(r['label']==y and r['alarm']==a for r in z) for y,a in [(1,1),(1,0),(0,0),(0,1)]]
    return dict(n=len(z),tp=tp,tn=tn,fp=fp,fn=fn,ba=((tp/(tp+fn)+tn/(tn+fp))/2 if (tp+fn)*(tn+fp) else None))

@torch.no_grad()
def evaluate(test,stats):
    net=load_aligned(D/'v25/ssde.pt',OUT/'heads.pt')
    preds=[]
    identities={}
    # Replay actual tensors. Verify that cached logits used in fitting come from this encoder.
    for z in test:
        r=z['row']
        g=torch.load(D/'v25/graphs'/r['path'],map_location='cpu',weights_only=False)
        p=net.predict(g['src'],g['fol'])
        assert abs(p['original']-r['probability'])<1e-5
        gold=z['gold']
        rank=next((i for i,j in enumerate(p['ranked_follow'],1) if j in gold),None)
        preds.append(dict(path=r['path'],task=r['task_id'],mr=r['mr_type'],label=r['label'],edited=bool(gold),
                   benign=r['synthetic_benign'],observed=not(gold or r['synthetic_benign']),gold=gold,
                   deleted=z['removed'],source_index=z['ids'],rank=rank,**p))
        if r['task_id'] not in identities:
            a=net.predict(g['src'],g['src'].clone())
            assert not a['alarm'] and a['links']==list(range(g['src'].num_nodes))
            identities[r['task_id']]=dict(base=a['original'],current=a['probability'])
        # Stress every actual follow-up as its own reference.
        assert not net.predict(g['fol'],g['fol'].clone())['alarm']
    assert len(identities)==21
    save(OUT/'identity.json',identities)
    save(OUT/'predictions.json',preds)
    stats.update(epoch=torch.load(OUT/'heads.pt',weights_only=True)['epoch'],threshold=T,model_sha=sha(OUT/'heads.pt'),
        identity_before=sum(r['base']>=T for r in identities.values()),identity_after=sum(r['current']>=T for r in identities.values()),
        identity_max=max(r['current'] for r in identities.values()),followup_self_alarms=0,
        bounded_identity_max=float(net.consistency(torch.tensor(80.),torch.zeros(13)).sigmoid()),
        all=metrics(preds),observed=metrics([r for r in preds if r['observed']]),
        changed=sum(r['alarm']!=(r['original']>=T) for r in preds))
    for key,group in [('edited',[r for r in preds if r['edited']]),
                      ('single',[r for r in preds if len(r['gold'])==1 and not r['deleted']])]:
        stats[key]=dict(n=len(group),top1=sum(r['rank']==1 for r in group),top3=sum(r['rank']<=3 for r in group),
          detected_and_top1=sum(r['alarm'] and r['rank']==1 for r in group),
          mapped=sum(i==(-1 if j is None else j) for r in group for i,j in zip(r['links'],r['source_index'])),
          nodes=sum(len(r['links']) for r in group))
    save(OUT/'summary.json',stats)
    print(stats,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.manual_seed(42)
    stream=dataset()
    train=next(stream);val=next(stream)
    stats=fit(train,val)
    evaluate(next(stream),stats)
