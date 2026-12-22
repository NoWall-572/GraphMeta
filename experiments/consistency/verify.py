"""Standalone CPU replay from the paired graph artifacts. No private traces or network required."""
import os,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from train import ROOT,OUT,D,T,CK,align,load_aligned,save,sha,torch,rows,load,metrics
from pathlib import Path
from graphmeta.models.event_rollback import propose,equal
from torch_geometric.data import Data
from PIL import Image,ImageChops
from collections import Counter
BASE=OUT.parent
EPS=1e-5
def close(a,b):return abs(a-b)<EPS

@torch.inference_mode()
def controls(model):
    labels=load(OUT/'sites_test.json')
    paths={r['path']:r for r in rows(D/'v25/predictions.jsonl') if r['split']=='test'}
    assert len(paths)==383 and len(labels)==189
    hashes={k:h for h,k in [s.split('  ',1) for s in (D/'SHA256SUMS').read_text().splitlines()]}
    rollback={r['path']:r for r in load(OUT/'rollbacks.json')}
    assert rollback.keys()==labels.keys()
    graphs=torch.load(OUT/'rollback_graphs.pt',map_location='cpu',weights_only=True)
    assert len(graphs)==len(rollback)*3
    predictions=load(OUT/'aligned_predictions.json')
    assert len(predictions)==len(paths) and {r['path'] for r in predictions}==paths.keys()
    observed=load(OUT/'aligned_summary.json')
    assert observed['sha256']==sha(OUT/'aligned.pt') and observed['threshold']==T
    srcs={}; hit=joint=target=total=0; self_alarm=before=0
    raw_sites=operational=0
    for row in predictions:
        p=row['path']
        original=paths[p]
        path=D/'v25/graphs'/p
        assert path.resolve().is_relative_to((D/'v25/graphs').resolve())
        assert hashes['v25/graphs/'+p]==sha(path)
        g=torch.load(path,map_location='cpu',weights_only=False)
        x,y=g['src'],g['fol']
        a=model.predict(x,y)
        assert row['task']==g['task_id']==original['task_id'] and original['label']==row['label']==g['label']
        assert close(a['probability'],row['probability']) and close(a['original'],original['probability'])
        assert a['alarm']==row['alarm']==bool(original['prediction'])
        for k in ['ranked_follow','removed','links']:assert a[k]==row[k]
        assert torch.allclose(torch.tensor(row['site_scores']),torch.tensor(a['site_scores']),atol=EPS)
        if row['task'] not in srcs:
            srcs[row['task']]=x
            identity=model.predict(x,x.clone())
            assert identity['links']==list(range(x.num_nodes)) and identity['probability']<=observed['upper']+EPS
            before+=int(identity['original']>=T)
            self_alarm+=int(identity['alarm'])
        self_alarm+=int(model.predict(y,y.clone())['alarm'])
        if row['observed'] and not row['label']:
            raw_sites+=int(max(a['site_scores'])>=.5)
            assert not propose(a)
        if p in labels:
            sites,deleted,ids=labels[p]
            assert [row['gold'],row['deleted'],row['source_index']]==labels[p]
            assert row['edited'] and a['ranked_follow'][0] in sites
            hit+=1; joint+=int(a['alarm'])
            target+=sum(u==(-1 if v is None else v) for u,v in zip(a['links'],ids))
            total+=len(ids)
            r=rollback[p]
            assert r['single']==(len(sites)==1 and not deleted) and r['original_alarm']==a['alarm']
            assert r['set']['nodes']==propose(a,known_edit=True)
            operational+=int(bool(propose(a)) and r['set']['exact_graph'])
            for k,i in [('first',0),('second',1)]:
                v=r[k]
                assert v['node']==a['ranked_follow'][i] and v['matched']==a['links'][v['node']]
                assert v['hit']==(v['node'] in sites)
            for arm in ['first','second','set']:
                v=r[arm]
                fixed=Data(**graphs[p,arm])
                assert v['exact_graph']==equal(x,fixed) and v['changed']==(not equal(y,fixed))
                assert close(v['probability'],model.predict(x,fixed)['probability'])
                assert v['alarm']==(v['probability']>=T)
                if v['exact_graph']:assert not v['alarm']
    assert metrics(predictions)==observed['test'] and metrics([r for r in predictions if r['observed']])==observed['observed']
    assert (len(srcs),before,self_alarm,hit,joint,target,total)==(21,20,0,189,187,1737,1756)
    for flag,exact in [(True,(60,60)),(False,(0,110))]:
        assert tuple(sum(r[k]['exact_graph'] for r in rollback.values() if r['single']==flag) for k in ['first','set'])==exact
    assert (raw_sites,operational)==(128,168)
    assert 0<observed['upper']<T
    for v in (-100.,0.,100.,1e8):
        assert float(model.consistency(torch.tensor(v),torch.zeros(13)).sigmoid())<=observed['upper']+EPS
    # Independent storage and different node counts, exact singleton alignment and type exclusion.
    g=x.clone()
    def one(g):
        t=g.subgraph(torch.tensor([0]))
        assert t.num_nodes==1
        return t
    singleton=one(g)
    info=align(singleton,singleton.clone())
    assert info.links==[0] and info.graph.eq(0).all()
    t=singleton.clone();t.node_type=(t.node_type+1)%3
    q=align(singleton,t)
    assert q.removed==[0] and q.links==[-1]
    pix=g.clone();pix.pixel_schema=torch.tensor([True])
    try:model.predict(pix,g)
    except ValueError:pass
    else:raise AssertionError('Unsupported visual schema was accepted')
    print('383 paired predictions, 404 self pairs, 189 edit labels and rollback records passed',flush=True)
    return srcs

def browser():
    root=BASE/'browser'
    results=load(root/'cases.json')
    assert len(results)==len({r['id'] for r in results})==60
    for r in results:
        d=root/r['id']
        ref=d/'baseline.png'
        assert sha(ref)==r['clean']
        a=Image.open(ref).convert('RGB')
        assert r['policy']['action']==('RESTORE' if r['score']>=r['threshold'] else r['original'])
        for k in ['recorded','placebo','policy','forced']:
            p=d/k/'after.png'
            assert sha(p)==r[k]['sha256']
            b=Image.open(p).convert('RGB')
            assert a.size==b.size
            diff=ImageChops.difference(a,b)
            count=sum(diff.convert('L').histogram()[12:])
            assert count==r[k]['residual'] and (count==0)==r[k]['restored']
            assert (diff.getbbox() is None)==r[k]['pixel_exact']
    failed=[r for r in results if r['label'] and not r['recorded']['restored']]
    assert len(failed)==12
    report=load(root/'summary.json')
    for k,v in report['by_arm'].items():
        assert v['recovered']==sum(r[k]['restored'] for r in failed)
        assert v['exact_recovered']==sum(r[k]['pixel_exact'] for r in failed)
        assert v['degraded']==sum(not r[k]['restored'] and not r['label'] for r in results)
        assert v['unnecessary']==sum(r[k]['action']=='RESTORE' and not r['label'] for r in results)
    print('60 clean screenshots and 240 actual branch outcomes passed',flush=True)

def cross(model,srcs):
    G=torch.load(BASE/'cross_graphs.pt',weights_only=True,map_location='cpu')
    def graph(name,i,kind='run'):return Data(**G[f'{name}/{i}/{kind}'])
    data=load(BASE/'cross.json')
    ledger=load(BASE/'ledger.json')
    by={z['attempt']:z for z in ledger}
    assert len(by)==len(ledger)
    assert len(data)==24 and len({r['task'] for r in data})==4
    assert len({r['digest'] for r in data})==2
    checked={}
    for r in data:
        b,i=r['model'],r['i']
        z=by[r['attempt']]
        assert z['digest']==r['digest'] and z['slot']=='primary' and z['status']==r['status']
        assert z['code']==0 and r['label']==int(not(z['artifacts'] and z['json_valid']))
        assert not z['transport_error'] and all(not t['cached'] and not t['intervention'] and t['stop']=='stop' for t in z['usage'])
        assert z['prompt_hash']==r['prompt_hash'] and z['turns']==len(z['usage'])
        assert z['model'] in ('qwen3:4b','granite3.3:2b')
        assert (b,i) not in checked
        checked[b,i]=r
        y=graph(b,i)
        p=model.predict(srcs[r['task']],y)
        assert p['alarm']==r['alarm'] and close(p['probability'],r['probability'])
        if 'within_alarm' in r:
            assert i%3 and checked[b,i-i%3]['label']==0
            q=model.predict(graph(b,i-i%3),y)
            assert q['alarm']==r['within_alarm'] and close(q['probability'],r['within_prob'])
        if 'predicted_turn' in r:
            u=model.predict(graph('qwen',i-i%3,'calls'),graph(b,i,'calls'))
            assert u['ranked_follow'][0]+1==r['predicted_turn']
            assert u['links']==r['links'] and len(u['ranked_follow'])==r['turns']
    for i in range(12):
        assert checked['granite',i]['prompt_hash']==checked['qwen',i]['prompt_hash']
    for b,v in load(BASE/'cross_summary.json').items():
        r=[x for x in data if x['model']==b]
        assert len(r)==12 and metrics(r)==v['shared'] and metrics([{**x,'alarm':x['within_alarm']} for x in r if 'within_alarm' in x])==v['within']
    cases=load(BASE/'interventions.json')
    assert len(cases)==len({(k['model'],k['i']) for k in cases})==sum(x['label'] for x in data)
    for c in cases:
        r=checked[c['model'],c['i']]
        o=by[r['attempt']]
        assert r['label'] and 'RetryError' in o['diagnostics']
        start=len(o['usage'])-o['groups'][-1]+1
        assert c['predicted']==r['predicted_turn'] and c['stage']==start
        assert c['group']==(c['predicted']>=start)
        for k,id in c['arms'].items():
            arm=by[id]
            assert arm['digest']==o['digest'] and arm['prompt_hash']==o['prompt_hash']
            assert c['recovered'][k]==(arm['code']==0 and arm['json_valid'] and arm['artifacts'])
            if k=='replay':
                assert len(arm['usage'])==len(o['usage']) and not c['recovered'][k]
                assert all({**a,'cached':True}==b for a,b in zip(o['usage'],arm['usage']))
                continue
            original=by[c['arms']['diagnostic']] if k=='followon' else o
            s=arm['stage']
            if k!='followon':assert s==(start if k=='diagnostic' else c['predicted'])
            assert all({**a,'cached':True}==b for a,b in zip(original['usage'][:s-1],arm['usage'][:s-1]))
            actual=arm['usage'][s-1]
            assert not actual['cached'] and actual['intervention']==(k!='fresh')
            assert actual['wire_hash']==actual['prompt_hash']==original['usage'][s-1]['prompt_hash']
    from receipts import summarize
    assert summarize(ledger,cases)==load(BASE/'intervention_summary.json')
    print('24 natural workflows, transfer scores, response rankings, receipts and matched interventions passed',flush=True)

def input_controls():
    from reference_controls import summarize
    from train import tab
    dest=BASE/'control_fit'
    z=load(dest/'decisions.json')
    s=load(dest/'summary.json')
    assert len(z)==2786 and len({r['id'] for r in z})==2786
    assert summarize(z,s['thresholds'])==s
    audit={r['path']:r for r in tab(D/'audit/pair_audit.csv')}
    runs={r['raw_line']:r for r in tab(D/'audit/trace_audit.csv')}
    ledger={r['attempt']:r for r in load(BASE/'ledger.json') if r['slot']=='primary'}
    refit={r['path']:r for r in rows(D/'v25/screened/ablation_scores.jsonl')
           if r['scenario']=='with_benign' and r['variant']=='full'}
    assert len(refit)==803
    for r in z:
        k=r['id']
        if r['split']=='local':
            e=ledger[k]
            assert e['task']==r['task'] and e['backend']==r['category']
            assert r['out']['exit']==int(e['code']!=0) and r['out']['files']==int(not e['artifacts'])
            assert r['label']==int(e['status']!='completed')
        else:
            a=audit[k]
            assert a['category']==r['category'] and r['split']==a['split'] and int(a['label'])==r['label']
            assert r['overlap']==bool(int(a['shared_split_flag']))
            if a['category'] in ('runtime','completed'):
                e=runs[a['followup_line']]
                assert r['out']['exit']==int(e['returncode']!='0') and r['out']['files']==int(e['design_pair']=='0')
            else:assert 'exit' not in r['out'] and 'files' not in r['out']
            if k in refit:assert r['out']['ssde_paired']==refit[k]['prediction']
        if r['split']!='train':
            assert set(r['scores'])==s['thresholds'].keys()
            for key,val in r['scores'].items():assert r['out'][key]==int(val>=s['thresholds'][key])
    assert [s['test'][f+'_follow']['fn'] for f in ('text','tabular','ssde')]==[35,35,16]
    assert [s['local'][k]['tp'] for k in ('exit','files','ssde_follow','ssde_paired','aligned')]==[0,8,3,8,8]
    assert [s['all_observed'][k]['fn'] for k in ('exit','files')]==[0,1]
    print('Matched reference controls, 803 refit decisions, 950 archived and 24 local endpoint checks passed')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions')
    torch.set_num_threads(1)
    assert sha(D/'v25/ssde.pt')==CK
    model=load_aligned(D/'v25/ssde.pt',OUT/'aligned.pt')
    srcs=controls(model)
    browser()
    if '--controls-only' not in sys.argv:
        cross(model,srcs)
        input_controls()
