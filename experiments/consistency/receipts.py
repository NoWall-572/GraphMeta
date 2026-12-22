"""Local audit and numeric export. No raw prompts, answers, directory names or artifact text."""
import json,hashlib
from pathlib import Path
from itertools import groupby
from collections import Counter
from cross import original,folder,turns,validate,load,sha,save,BASE,MODELS,jobs,OUT,torch,choose
from ranked import check_prefix

def safe_receipt(r,slot):
    w=folder(r)
    t=turns(r)
    assert len(r['usage'])==len(t)
    offset=0
    if slot=='excluded':
        assert r['status']=='infrastructure' and (w/'transport-error').is_file()
        offset=t[0]['turn']-1
        assert offset>=0
    for i,(saved,actual) in enumerate(zip(r['usage'],t),1+offset):
        assert saved=={k:v for k,v in actual.items() if k!='answer'}
        assert saved['turn']==i and saved['model']==r['model'] and saved['wire_hash']==saved['prompt_hash']
        assert saved['stop']=='stop' and saved['input']>0 and saved['output']>0
        assert set(saved)<=set('model digest turn prompt_hash wire_hash input output stop started ended cached intervention raw_hash answer_hash'.split())
    files=[q for q in (w/'workspace').rglob('*') if q.is_file() and 'system_design' in q.parts and q.stat().st_size>0]
    assert Counter((sha(q),q.stat().st_size,q.suffix) for q in files)==Counter((q['sha'],q['size'],q['suffix']) for q in r['files'])
    valid=False
    for f in files:
        if f.suffix=='.json':
            try:valid|=bool(load(f))
            except (ValueError,UnicodeError):pass
    assert r['json_valid']==valid and r['artifacts']==({q.suffix for q in files}>={'.md','.json'})
    assert r['status']=='infrastructure' or (r['status']=='completed')==(r['code']==0 and valid and r['artifacts'])
    log='\n'.join(p.read_text(encoding='utf8',errors='replace') for p in sorted((w/'logs').glob('*.txt')))
    flags=[k for k in ('JSONDecodeError','validation error','ValidationError','RetryError','WritePRD','WriteDesign') if k in log]
    hist=[len(list(g)) for _,g in groupby(t,key=lambda v:v['prompt_hash'])]
    assert (w/'trace.json').is_file()
    if r['status']!='infrastructure':assert not (w/'transport-error').exists()
    z={k:r[k] for k in 'task condition prompt_hash attempt backend model digest mode stage status code artifacts json_valid duration events turns files usage'.split()}
    return dict(**z,slot=slot,missing_response_prefix=offset,diagnostics=flags,groups=hist,trace_hash=sha(w/'trace.json'),
        log_hash=sha(w/'run.log'),reviewed='adjudication' in r,transport_error=(w/'transport-error').exists())

def main():
    plan=jobs()
    ledger=[]; graphs={}; interventions=[]
    for row in load(BASE/'cross.json'):
        b,i=row['model'],row['i']
        job=plan[i]
        r=original(b,i)
        validate(r,job)
        assert r['attempt']==row['attempt']
        initial=load(OUT/b/'original'/job['mr_task_id']/'result.json')
        if r['attempt']!=initial['attempt']:
            assert initial['status']=='infrastructure'
            ledger.append(safe_receipt(initial,'excluded'))
        rec=safe_receipt(r,'primary')
        ledger.append(rec)
        for kind in ('run','calls'):
            f=folder(r)/(kind+'.pt')
            if not f.is_file():
                assert kind=='calls' and b=='qwen' and i%3
                continue
            g=torch.load(f,weights_only=False,map_location='cpu').to_dict()
            assert all(torch.is_tensor(x) and torch.isfinite(x).all() for x in g.values())
            graphs[f'{b}/{i}/{kind}']=g
        if not row['label']:continue
        s=choose(r)
        p=row['predicted_turn']
        assert s==row['failed_stage_first_turn'] and r['status']=='incomplete'
        def branch(mode):
            z=load(OUT/b/mode/job['mr_task_id']/'result.json')
            assert z['mode']==mode and z['prompt_hash']==r['prompt_hash']
            ledger.append(safe_receipt(z,'intervention'))
            return z
        control=branch('replay')
        assert control['status']==r['status'] and control['turns']==r['turns']
        assert all({**a,'cached':True}==v for a,v in zip(r['usage'],control['usage']))
        schema=branch('schema')
        check_prefix(schema,r,s)
        ranked=schema if p==s else branch('ranked')
        check_prefix(ranked,r,p)
        fresh=branch('fresh')
        check_prefix(fresh,r,p)
        arms=dict(replay=control,fresh=fresh,ranked=ranked,diagnostic=schema)
        if s==1 and choose(schema) and choose(schema)>1:
            extra=branch('followon')
            check_prefix(extra,schema,choose(schema))
            arms['followon']=extra
        interventions.append(dict(i=i,model=b,task=row['task'],mr=row['mr'],predicted=p,stage=s,
           group=row['failed_group_match'],arms={k:z['attempt'] for k,z in arms.items()},
           recovered={k:z['status']=='completed' for k,z in arms.items()}))
    assert len({r['attempt'] for r in ledger})==len(ledger)
    all_dirs={f.parent.name for f in OUT.glob('*/workspaces/*/result.json')}
    assert all_dirs=={r['attempt'] for r in ledger}
    summary=summarize(ledger,interventions)
    save(BASE/'ledger.json',ledger)
    save(BASE/'interventions.json',interventions)
    save(BASE/'intervention_summary.json',summary)
    torch.save(graphs,BASE/'cross_graphs.pt')
    print(json.dumps(summary,indent=2))

def summarize(ledger,cases):
    main=[r for r in ledger if r['slot']=='primary']
    by={r['attempt']:r for r in ledger}
    retries=[r for r in main if r['status']=='completed' and max(r['groups'])>1 and 'RetryError' in r['diagnostics']]
    arms={}
    for k in ['replay','fresh','ranked','diagnostic','followon']:
        h=[z['recovered'][k] for z in cases if k in z['arms']]
        arms[k]=[sum(h),len(h)]
    pairs=Counter((int(c['recovered']['fresh']),int(c['recovered']['ranked'])) for c in cases)
    def usage(rs):
        turns=[q for r in rs for q in r['usage'] if not q['cached']]
        return dict(runs=len(rs),calls=len(turns),input=sum(q['input'] for q in turns),output=sum(q['output'] for q in turns))
    return dict(usage=usage(main),all_including_controls=usage(ledger),completed_after_internal_retry=len(retries),
        incomplete=len(cases),exact=sum(z['predicted']==z['stage'] for z in cases),group=sum(z['group'] for z in cases),
        recovery=arms,paired_fresh_then_ranked={str(a)+str(b):v for (a,b),v in sorted(pairs.items())},
        exclusions=sum(r['slot']=='excluded' for r in ledger),reviewed=sum(r['reviewed'] for r in main))
if __name__=='__main__':main()
