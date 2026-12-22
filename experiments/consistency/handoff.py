"""Replay a natural validation failure, then intervene at the first turn of that failing handoff."""
from local_runs import *
def choose(record):
    if record['status'] not in ('failed','incomplete'):return None
    folder=OUT/record['backend']/'workspaces'/record['attempt']
    log='\n'.join(f.read_text(encoding='utf8',errors='replace') for f in sorted((folder/'logs').glob('*.txt')))
    if not ('WriteDesign' in log or 'WritePRD' in log) or not any(q in log for q in ('ValidationError','JSONDecodeError','validation error','RetryError')):return None
    h=[q['prompt_hash'] for q in record['usage']]
    start=len(h)-1
    while start>0 and h[start-1]==h[-1]:start-=1
    if len(h)-start<2:return None
    return start+1

def evaluate(name,i):
    job=jobs()[i]
    if not (OUT/name/'original'/job['mr_task_id']/'result.json').exists():return
    old=capture(name,i)
    stage=choose(old)
    if stage is None:
        print(name,i,'no eligible failing design handoff',old['status'],flush=True)
        return
    control=capture(name,i,'replay',stage)
    print(name,i,'baseline',stage,old['status'],'replay',control['status'],control['turns'],flush=True)
    if control['status']!=old['status'] or len(control['usage'])!=len(old['usage']):return
    assert all(a['answer_hash']==b['answer_hash'] and b['cached'] and a['prompt_hash']==b['prompt_hash'] for a,b in zip(old['usage'],control['usage']))
    intervention=capture(name,i,'schema',stage)
    print(name,i,'intervention',intervention['status'],intervention['turns'],flush=True)
    if len(intervention['usage'])<stage:return
    assert all(q['cached'] and q['answer_hash']==old['usage'][j]['answer_hash'] for j,q in enumerate(intervention['usage'][:stage-1]))
    assert intervention['usage'][stage-1]['prompt_hash']==old['usage'][stage-1]['prompt_hash']
    assert intervention['usage'][stage-1]['intervention']
if __name__=='__main__':
    for i in [int(v) for v in sys.argv[2:]] or range(12):evaluate(sys.argv[1],i)
