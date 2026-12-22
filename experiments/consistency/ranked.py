"""Act at the ranker's chosen response. Never substitute the diagnostic log location."""
import json
from local_runs import OUT, capture

def check_prefix(r,o,stage):
    assert 1<=stage<=min(o['turns'],r['turns'])
    assert r['stage']==stage and r['digest']==o['digest']
    for a,b in zip(o['usage'][:stage-1],r['usage'][:stage-1]):
        assert b['cached'] and a['answer_hash']==b['answer_hash'] and a['prompt_hash']==b['prompt_hash']
    a,b=o['usage'][stage-1],r['usage'][stage-1]
    assert not b['cached'] and a['prompt_hash']==b['prompt_hash']==b['wire_hash']
    assert b['intervention']==(r['mode'] in ('ranked','schema','followon'))
    assert r['status'] in ('completed','incomplete','failed')

if __name__=='__main__':
    for row in json.loads((OUT.parent/'cross.json').read_text()):
        if 'predicted_turn' not in row or not row['label']:continue
        b,i,s=row['model'],row['i'],row['predicted_turn']
        o=capture(b,i)
        assert o['attempt']==row['attempt']
        # Reuse the identical arm when the two selection rules agree.
        m='schema' if s==row['failed_stage_first_turn'] else 'ranked'
        for mode in (m,'fresh'):
            z=capture(b,i,mode,s)
            print(b,i,s,mode,z['status'],z['turns'],flush=True)
            check_prefix(z,o,s)

    # Separate rescue experiment, conditional on a new failure after fixing a PRD.
    from handoff import choose
    for row in json.loads((OUT.parent/'cross.json').read_text()):
        if row.get('failed_stage_first_turn')!=1:continue
        b,i=row['model'],row['i']
        prior=capture(b,i,'schema',1)
        s=choose(prior)
        if s is not None and s>1:
            z=capture(b,i,'followon',s)
            print(b,i,s,'followon',z['status'],z['turns'],flush=True)
            check_prefix(z,prior,s)
