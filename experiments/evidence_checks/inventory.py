"""Reconcile the candidate labels and available model evidence without recording log text."""
import sys, json, csv, re
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'scripts'),str(root/'src')]
import train_whowhen_attribution_head as h
from whowhen_metrics import agent_match
if not __debug__: raise RuntimeError('Checks require assertions')
out=root/'data/evidence_checks'
out.mkdir(exist_ok=True)
stats={}
for name in ['Hand-Crafted','Algorithm-Generated']:
    X=h._load_examples(root/'third_party/Agents_Failure_Attribution/Who&When',[name])
    cnt=Counter()
    for x in X:
        cnt['examples']+=1
        a=[h._agent_name(item) for item in x.items]
        raw=[h._first_value(item,h.AGENT_KEYS) for item in x.items]
        st=[h._step_number(item,i) for i,item in enumerate(x.items)]
        cnt['nodes']+=len(a)
        cnt['unreachable_agent']+=int(x.gold_agent not in a)
        cnt['unreachable_agent_raw']+=int(x.gold_agent not in raw)
        cnt['unreachable_step']+=int(x.gold_step not in st)
        cnt['joint_not_in_candidates']+=int((x.gold_agent,x.gold_step) not in zip(a,st))
        cnt['raw_joint_not_in_candidates']+=int((x.gold_agent,x.gold_step) not in zip(raw,st))
        q=sum(bool(x.gold_agent and x.gold_agent in t) != agent_match(x.gold_agent,t) for t in a)
        cnt['substring_flips']+=q
        cnt['affected_examples']+=int(q>0)
        cnt['raw_agent_normalization_changes']+=sum(a!=b for a,b in zip(a,raw))
    stats[name]=dict(cnt)
    print(name,dict(cnt),flush=True)
models={}
for platform in ['metagpt','chatdev','autogen','openclaw']:
    ct=Counter()
    for f in (root/'data/traces'/platform).glob('*_traces.jsonl'):
        with f.open(encoding='utf-8-sig') as fp:
            for row in fp:
                z=json.loads(row)
                if z.get('metadata',{}).get('status')=='started':continue
                m=z.get('metadata',{}).get('model') or z.get('model','unknown')
                ct[m if re.fullmatch(r'[\w.\-:/]{1,42}',str(m)) else 'other']+=1
    models[platform]=dict(ct)
    print(platform,ct,flush=True)
(out/'inventory.json').write_text(json.dumps(dict(whowhen=stats,raw_trace_model_fields=models),indent=2),encoding='utf-8')
