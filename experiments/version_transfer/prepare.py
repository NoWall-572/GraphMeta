"""Rebuild the version-transfer cohort in isolation. Never use old synthetic pairs."""
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from graphmeta.io.trace import normalize_trace_payload
from graphmeta.io.trace_pairs import _dedupe_traces, _infer_label
from graphmeta.benchmark.anomalies import ANOMALY_TYPES, generate_synthetic_anomalies
from graphmeta.encoders.multimodal import MultimodalNodeEncoder, NodeEncoderConfig
from graphmeta.graph.build import build_graph
from generate_benign_traces import VARIANTS

OUT = ROOT / 'data/version_transfer'
OLD = OUT / 'v25'
MR = ('mr0_identity','mr1_noise','mr4_role_alias')
V25 = 'mimo-v2.5-pro'
V26 = 'mimo-v2.6-pro'
def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for l in f:
            if l.strip():
                yield json.loads(l)

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')

def write_lines(path, items):
    with path.open('w', encoding='utf8') as fp:
        for r in items:
            fp.write(json.dumps(r,ensure_ascii=False)+'\n')

def rank(value):
    return hashlib.sha256(('42|'+value).encode()).hexdigest()

def inputs():
    return {x['mr_task_id']: x for f in ['source_task_manifest','mr_task_manifest']
            for x in read('data/output/'+f+'.jsonl')}

def design(t):
    return {Path(f['path']).suffix for f in json.loads(t.metadata.get('artifacts_json') or '[]')
            if f['exists'] and 'system_design' in Path(f['path']).parts and int(f['size'])>0} >= {'.json','.md'}

def marker(t):
    return any('Model mimo-v2.5-pro not found in TOKEN_COSTS' in (x.stdout or '') for x in t.states)

def cohort():
    maps = json.loads(Path('data/output/splits/default_split.json').read_text('utf8'))['splits']
    split = {task:k for k,v in maps.items() for task in v['task_ids']}
    assert len(split)==sum(len(v['task_ids']) for v in maps.values())
    raw=defaultdict(list)
    numbers={}
    for lineno,r in enumerate(read('data/traces/metagpt/metagpt_traces.jsonl'),1):
        if r['metadata'].get('status')=='started':continue
        t=normalize_trace_payload(r)
        raw[t.task_id].append(t)
        numbers[id(t)]=lineno
    ts={t.trace_id:t for group in raw.values() for t in _dedupe_traces(group)}
    seen=defaultdict(set)
    for t in ts.values():
        ev=t.metadata.get('events_json')
        if ev and len(ev)>20:
            seen[ev].add(t.task_id)
    prompts=inputs()
    def reason(t):
        m=t.metadata
        if len(seen.get(m.get('events_json'),()))>1:return 'events_shared_between_tasks'
        if not marker(t):return 'no_model_log_evidence'
        original=prompts.get(m['mr_task_id'],{})
        if t.messages[0].content!=original.get('prompt') or original['source_task_id']!=t.task_id:
            return 'unmatched_prompt'
        if json.loads(m.get('extra_args','[]'))!=['--n-round','3','--no-code-review']:
            return 'different_runner'
        if not _infer_label(t) and not design(t):return 'nominal_success_without_complete_design'
        return ''
    clean=defaultdict(dict)
    audit=[]
    for record in read('data/graphs/graph_manifest.jsonl'):
        if record['platform']!='metagpt' or record['synthetic_anomaly'] or record['synthetic_benign']:continue
        a=ts[record['source_trace_id']]
        b=ts[record['followup_trace_id']]
        assert a.task_id==b.task_id==record['task_id']
        assert record['label']==_infer_label(b)
        verdict = reason(a) or reason(b)
        if not verdict:
            check = clean[a.task_id]
            assert b.metadata['mr_type'] not in check
            check[b.metadata['mr_type']]=b
            verdict='reference_only' if a.trace_id==b.trace_id else 'include'
        audit.append(dict(task=a.task_id,split=split[a.task_id],mr=record['mr_type'],source_line=numbers[id(a)],
                          followup_line=numbers[id(b)],status=verdict,original_label=record['label'],
                          source_id=a.trace_id,followup_id=b.trace_id))
    with (OLD/'eligibility.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)
    groups={task:g for task,g in clean.items() if len(g)>1 and MR[0] in g}
    assert all(MR[0] in g for g in clean.values())
    fields=Counter(r['status'] for r in audit)
    print('Screening',fields,len(groups),'tasks',flush=True)
    candidates=sorted((k for k,g in groups.items() if split[k]=='test' and set(MR)<=set(g)),key=rank)
    # Include one task per available repository first, then fill using a fixed hash order.
    selected=[]
    for repo in sorted({k.split('__')[0] for k in candidates}):
        selected.append(next(k for k in candidates if k.split('__')[0]==repo))
    selected=(selected+[k for k in candidates if k not in selected])[:10]
    assert len(selected)==10
    plan=[]
    for i,k in enumerate(selected):
        for mr in MR:
            t=groups[k][mr]
            plan.append(dict(task_id=k,mr_type=mr,mr_task_id=t.metadata['mr_task_id'],v25_trace=t.trace_id,
                             split=split[k],model=V26,phase='pilot' if i<2 else 'extension',
                             prompt_sha256=hashlib.sha256(t.messages[0].content.encode()).hexdigest()))
    target=OUT/'matched_plan.jsonl'
    if target.is_file() and list(read(target))!=plan:
        raise ValueError("Existing plan changed. Preserve it and create a separate experiment.")
    write_lines(target,plan)
    print('Held out',len(candidates),'eligible, pilot',selected[:2],flush=True)
    dump(OLD/'splits.json',{'seed':42,'split_unit':'task_id','splits':{k:{'task_ids':sorted(t for t in groups if split[t]==k)} for k in maps}})
    return groups,split,fields

def augment(reference):
    # Choose a deterministic half of the 18 anomalies and 3/5 benign variants per task.
    # Selection depends on task ID only, so later versions get the exact same edits.
    task=reference.task_id
    kinds=sorted(ANOMALY_TYPES,key=lambda k:rank(task+'|'+k))[:9]
    for t in generate_synthetic_anomalies([reference],anomaly_types=kinds):
        yield t
    for _,make in sorted(VARIANTS,key=lambda pair:rank(task+'|'+pair[0]))[:3]:
        yield make(reference)

def build(groups,split,dest,model):
    graphroot=dest/'graphs'
    graphroot.mkdir(parents=True,exist_ok=True)
    enc=MultimodalNodeEncoder(NodeEncoderConfig(mode='auto',local_files_only=True,fallback=False,legacy_state_hash=True))
    if enc._load_text_model() is None: raise RuntimeError(enc.status)
    index=[]
    for i,(task,conditions) in enumerate(sorted(groups.items())):
        ref=conditions[MR[0]]
        assert design(ref) and not _infer_label(ref)
        lhs=build_graph(ref,node_encoder=enc)
        if i==0:print('Encoders:',enc.status,flush=True)
        pairs=[v for k,v in sorted(conditions.items()) if k!=MR[0]] + list(augment(ref))
        for b in pairs:
            m=b.metadata
            assert b.task_id==task and b.trace_id!=ref.trace_id
            assert b.platform==ref.platform=='metagpt'
            if model==V26:
                assert b.metadata['model']==ref.metadata['model']==model
            p=Path('by_repo')/task.split('__')[0]/'metagpt'/(m['mr_task_id']+'.pt')
            assert (graphroot/p).resolve().is_relative_to(graphroot.resolve())
            r=dict(path=p.as_posix(),task_id=task,platform='metagpt',model=model,split=split[task],
                   label=_infer_label(b),mr_type=m['mr_type'],source_trace_id=ref.trace_id,followup_trace_id=b.trace_id,
                   source_missing=False,synthetic_anomaly=m.get('synthetic_anomaly')=='true',
                   synthetic_benign=m.get('synthetic_benign')=='true',anomaly_type=m.get('anomaly_type'),
                   anomaly_family=m.get('anomaly_family'),base_trace_id=m.get('base_trace_id'),
                   base_mr_type=m.get('base_mr_type'))
            if r['synthetic_anomaly'] or r['synthetic_benign']:
                assert r['base_trace_id']==ref.trace_id
            (graphroot/p).parent.mkdir(exist_ok=True,parents=True)
            rhs=build_graph(b,node_encoder=enc)
            torch.save(dict(src=lhs,fol=rhs,**r),graphroot/p)
            index.append(r)
        if i%10==0:print(i+1,len(groups),len(index),flush=True)
    assert len({r['path'] for r in index})==len(index)
    assert enc.status['text_backend']=='pretrained'
    write_lines(graphroot/'graph_manifest.jsonl',index)
    result={'model':model, 'encoders':enc.status,'pairs':len(index),'tasks':len(groups),'strata':{}}
    for part in sorted(set(split.values())):
        rows=[r for r in index if r['split']==part]
        counts=Counter('synthetic_anomaly' if r['synthetic_anomaly'] else 'synthetic_benign'
                      if r['synthetic_benign'] else 'observed_'+str(r['label']) for r in rows)
        result['strata'][part]=dict(tasks=len({r['task_id'] for r in rows}),**counts)
    return result

if __name__=='__main__':
    torch.set_num_threads(4)
    OLD.mkdir(parents=True,exist_ok=True)
    groups,split,screening=cohort()
    report=build(groups,split,OLD,V25)
    report['screening']=screening
    dump(OLD/'cohort.json',report)
    print(report)


