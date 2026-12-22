"""Counterfactual event substitution. Ranking and repair are blind to edit provenance."""
from train import *
from graphmeta.models.event_rollback import rollback_sites, propose, equal
@torch.inference_mode()
def run():
    net=load_aligned(D/'v25/ssde.pt',OUT/'aligned.pt')
    lines={int(r['raw_line']):r for r in tab(D/'audit/trace_audit.csv') if r['mr']=='mr0_identity' and r['split']=='test'}
    refs={}
    with (ROOT/'data/traces/metagpt/metagpt_traces.jsonl').open(encoding='utf-8-sig') as fp:
        for j,l in enumerate(fp,1):
            if j in lines:
                s=normalize_trace_payload(json.loads(l))
                assert lines[j]['trace_id']==s.trace_id
                refs[s.trace_id]=s
    saved=load(OUT/'aligned_predictions.json')
    outcomes=[]
    repairs={}
    for r in saved:
        if not r['edited']:continue
        p=torch.load(D/'v25/graphs'/r['path'],map_location='cpu',weights_only=False)
        x,y=p['src'],p['fol']
        s=refs[p['source_trace_id']]
        t,sites,deleted,ids=mark(s,p['anomaly_type'])
        assert sites==r['gold'] and deleted==r['deleted']
        validate(t,y)
        # Estimate a top-candidate intervention and the next-ranked candidate on every pair.
        arms={}
        for arm,i in zip(['first','second'],r['ranked_follow'][:2]):
            match=r['links'][i]
            fixed=rollback_sites(x,y,s,t,r['links'],[i])
            repairs[r['path'],arm]=fixed.to_dict()
            new=net.predict(x,fixed)
            arms[arm]=dict(node=i,matched=match,hit=i in sites,exact_graph=equal(x,fixed),
                 alarm=new['alarm'],probability=new['probability'],changed=not equal(y,fixed))
        selected=propose(r,known_edit=True)
        fixed=rollback_sites(x,y,s,t,r['links'],selected) if selected else y
        new=net.predict(x,fixed)
        repairs[r['path'],'set']=fixed.to_dict()
        arms['set']=dict(nodes=selected,hit=bool(selected) and set(selected)==set(sites) and not deleted,
               exact_graph=equal(x,fixed),alarm=new['alarm'],probability=new['probability'],changed=not equal(y,fixed))
        outcomes.append(dict(path=r['path'],task=r['task'],single=len(sites)==1 and not deleted,original_alarm=r['alarm'],
                             original_probability=r['probability'],**arms))
    assert len(outcomes)==189
    summary={}
    for name,cases in [('single',[r for r in outcomes if r['single']]),('multiple',[r for r in outcomes if not r['single']])]:
        summary[name]=dict(n=len(cases),alarm=sum(r['original_alarm'] for r in cases))
        for arm in ('first','second','set'):
            summary[name][arm]=dict(hit=sum(r[arm]['hit'] for r in cases),exact_graph=sum(r[arm]['exact_graph'] for r in cases),
                cleared=sum(r['original_alarm'] and not r[arm]['alarm'] for r in cases),
                newly_flagged=sum(not r['original_alarm'] and r[arm]['alarm'] for r in cases),
                changed=sum(r[arm]['changed'] for r in cases))
    assert all(torch.is_tensor(v) for q in repairs.values() for v in q.values())
    torch.save(repairs,OUT/'rollback_graphs.pt')
    save(OUT/'rollbacks.json',outcomes)
    save(OUT/'rollback_summary.json',summary)
    print(summary)
if __name__=='__main__':run()
