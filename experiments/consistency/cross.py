"""Frozen cross-family and event diagnostics. Keep incomplete artifact contracts separate from runtime failures."""
from train import ROOT,D,T,load,rows,sha,save,load_aligned,metrics,torch,normalize_trace_payload
from graphmeta.graph.build import build_graph
from graphmeta.schema import Trace,TraceMessage
from graphmeta.encoders.multimodal import MultimodalNodeEncoder,NodeEncoderConfig
from local_runs import OUT,MODELS,jobs,digest,run_dir
from handoff import choose
import sys,os,json
BASE=OUT.parent
def original(name,i):
    rec=run_dir(name,jobs()[i]['mr_task_id'])
    p=rec/'reviewed.json' if (rec/'reviewed.json').exists() else rec/'result.json'
    return load(p) if p.exists() else None
def folder(r):return OUT/r['backend']/'workspaces'/r['attempt']
def turns(r):
    a=[load(s) for s in sorted(folder(r).glob('turn-*.json'))]
    assert len(a)==r['turns'] and all(t['answer_hash']==digest(t['answer']) and t['digest']==r['digest'] for t in a)
    return a

def validate(r,j):
    assert r['prompt_hash']==digest(j['prompt']) and r['task']==j['source_task_id'] and r['condition']==j['mr_type']
    assert r['model']==MODELS[r['backend']]
    assert r['status'] in ('completed','incomplete','failed','timeout'),r['status']
    assert r['turns'] and all(not t['cached'] and not t['intervention'] and t['input'] and t['output'] and t['stop']=='stop' for t in r['usage'])
    assert (r['status']=='completed')==(r['code']==0 and r['artifacts'] and r['json_valid'])
    if r['status']=='completed':
        assert {q['suffix'] for q in r['files']}>={'.md','.json'}
def graph(r,enc,turn=False):
    f=folder(r)/('calls.pt' if turn else 'run.pt')
    if f.exists():return torch.load(f,map_location='cpu',weights_only=False)
    if turn:
        # One message per actual model response. No validation result, retry label or role label.
        t=Trace('turns','metagpt',r['task'],messages=[TraceMessage('assistant',x['answer'],float(k)) for k,x in enumerate(turns(r))])
    else:
        t=normalize_trace_payload(load(folder(r)/'trace.json'))
    g=build_graph(t,node_encoder=enc)
    torch.save(g,f)
    return g

@torch.no_grad()
def main(partial):
    torch.set_num_threads(2)
    model=load_aligned(D/'v25/ssde.pt',BASE/'model/aligned.pt')
    enc=MultimodalNodeEncoder(NodeEncoderConfig(mode='auto',cache_dir=str(BASE/'cache'),local_files_only=True,fallback=False,legacy_state_hash=True))
    assert enc._load_text_model() is not None,enc.status
    baseline={r['task_id']:r for r in rows(D/'v25/graphs/graph_manifest.jsonl') if r['split']=='test'}
    hashes={k:h for h,k in [s.split('  ',1) for s in (D/'SHA256SUMS').read_text().splitlines()]}
    sources={}
    outcomes=[]
    for i,j in enumerate(jobs()):
        task=j['source_task_id']
        if task not in sources:
            path=baseline[task]['path']
            f=D/'v25/graphs'/path
            assert sha(f)==hashes['v25/graphs/'+path]
            sources[task]=torch.load(f,map_location='cpu',weights_only=False)['src']
        for name in MODELS:
            r=original(name,i)
            if not r:
                if not partial:raise ValueError((name,i))
                continue
            validate(r,j)
            y=graph(r,enc)
            # Fixed historical reference across models. No substitution for a failed target MR0.
            decision=model.predict(sources[task],y)
            q=dict(i=i,model=name,task=task,mr=j['mr_type'],status=r['status'],code=r['code'],
                label=int(r['status']!='completed'),turns=r['turns'],alarm=decision['alarm'],
                probability=decision['probability'],base=decision['original'],
                observed_reference=baseline[task]['source_trace_id'],input=sum(u['input'] for u in r['usage']),
                output=sum(u['output'] for u in r['usage']),attempt=r['attempt'],prompt_hash=r['prompt_hash'],digest=r['digest'])
            localref=original(name,i-i%3)
            if i%3 and localref and localref['status']=='completed':
                within=model.predict(graph(localref,enc),y)
                q.update(within_alarm=within['alarm'],within_prob=within['probability'])
            # Response-level probe uses a successful, matched task Qwen reference.
            ref=original('qwen',i-i%3)
            if name!='qwen' and ref and ref['status']=='completed':
                trace=model.predict(graph(ref,enc,True),graph(r,enc,True))
                top=trace['ranked_follow'][0]+1
                q.update(predicted_turn=top,turn_scores=trace['site_scores'],links=trace['links'])
                stage=choose(r)
                if stage:
                    q.update(failed_stage_first_turn=stage,first_turn_match=top==stage,
                             failed_group_match=r['usage'][top-1]['prompt_hash']==r['usage'][stage-1]['prompt_hash'])
            outcomes.append(q)
            print(name,i,r['status'],decision['alarm'],q.get('predicted_turn'),q.get('failed_stage_first_turn'),flush=True)
    if not partial:assert len(outcomes)==24
    p='partial' if partial else 'cross'
    save(BASE/(p+'.json'),outcomes)
    if not partial:
        result={}
        for k in MODELS:
            rs=[r for r in outcomes if r['model']==k]
            sub=[{**r,'alarm':r['within_alarm']} for r in rs if 'within_alarm' in r]
            result[k]=dict(shared=metrics(rs),within=metrics(sub),alignment_attempts=len(sub),
               completed=sum(not r['label'] for r in rs),failed_refs=[r['task'] for r in rs if not r['i']%3 and r['label']])
        save(BASE/'cross_summary.json',result)
        print(result)
if __name__=='__main__':main('--partial' in sys.argv)
