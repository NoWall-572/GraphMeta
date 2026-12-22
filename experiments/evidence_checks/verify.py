"""Check every derived table from released evidence, without refitting or accessing any provider."""
from protocol import *
import itertools,subprocess,os,tempfile,shutil
import paired,sites_report,unseen

def check():
    # Exercise the exact swap implementation against brute force, including ties.
    for weights in ([0,0,0],[1,1,1,1],[1,-2,3,3,0],[1]*11+[-1]):
        brute=[sum(a*b for a,b in zip(weights,s)) for s in itertools.product([-1,1],repeat=len(weights))]
        assert paired.swap_p(weights)==sum(abs(v)>=abs(sum(weights)) for v in brute)/len(brute)
    case=[dict(task='t1',label=0,alarm=0,old_label=0,old_alarm=0,old_prob=.01,probability=.01)]
    assert unseen.metrics(case)['recall'] is None
    assert unseen.metrics([{**case[0],'label':1}])['recall']==0
    source=unique([r for r in rows(D/'v25/predictions.jsonl') if r['split']=='test'],lambda r:(r['task_id'],r['mr_type']))
    sample=rows(D/'v26/graphs/graph_manifest.jsonl')
    assert unseen.validate(sample,source)=='mimo-v2.6-pro'
    for invalid in [sample+sample[:1],[{**sample[0], 'model':'mimo-v2.5-pro'}],[{**sample[0],'split':'train'}],
                    [{**sample[0], 'source_trace_id':sample[0]['followup_trace_id']}]]:
        try:unseen.validate(invalid,source)
        except AssertionError:pass
        else:raise AssertionError('Contaminated input accepted')
    pair=load(OUT/'paired.json')
    m,u=paired.paired()
    assert pair==dict(ablations=m,visual=u,attribution=paired.who(),versions=paired.matched())
    assert [r['full_wins'] for r in m]==[1,1,1,12,1,0,2,14,0,0,1,2]
    assert [r['variant_wins'] for r in m]==[0,1,3,1,0,0,2,2,1,0,1,2]
    assert min(r['holm_p'] for r in m)==0.0703125
    assert [r['both'] for r in pair['attribution']]==[6,11,5,21,11,41]
    assert u[0]['issues_better']==15 and u[0]['full_wins']==29 and u[0]['variant_wins']==2
    assert pair['versions']['observed']['v26_recall'] is None
    replay=load(OUT/'transfer_replay.json')
    assert replay['checkpoint']==CK and replay['threshold']==T
    matched=unique(tab(OUT/'matched_version.csv'),lambda r:(r['task'],r['condition']))
    t=replay['targets']['mimo-v2.6-pro']
    assert t['strata']['observed']['recall'] is None
    assert len(matched)==len(t['matched'])==28
    for r in t['matched']:
        z=matched[r['task'],r['condition']]
        assert abs(float(z['v26_prob'])-r['probability'])<1e-5
        assert int(z['label'])==r['label'] and int(z['v26_pred'])==r['alarm']==int(z['v25_pred'])
    f=load(OUT/'frozen_replay.json')
    assert f['pairs']==2762 and f['changed']==0 and f['max_probability_delta']<1e-5 and f['checkpoint_sha256']==CK
    s=load(OUT/'site_summary.json')
    sites_report.main()
    assert s==load(OUT/'site_summary.json')
    x=s['v25']
    assert [x['one_change'][k]['top1'] for k in ['attention','first','novel','deletion']]==[26,46,60,40]
    assert x['identity_alarms']==20 and x['rollback_cleared']==3 and x['rollback_tasks']==1
    assert x['score_over_max_benign']==189 and x['any_changed']['attention']['top1']==136
    print('PASS paired tests, browser controls, exact joint predictions, site indices, identity controls and matched versions')

if __name__=='__main__':
    import protocol
    # Recompute into a temporary directory, leaving the archived scores and reports intact.
    with tempfile.TemporaryDirectory() as folder:
        target=Path(folder)
        protocol.OUT=target
        sites_report.OUT=target
        for f in ['sites.jsonl','controls.csv']:shutil.copyfile(OUT/f,target/f)
        check()
        for file in target.iterdir():
            if file.suffix=='.json':
                assert load(file)==load(OUT/file.name),file.name
            else:assert file.read_bytes()==(OUT/file.name).read_bytes(),file.name
