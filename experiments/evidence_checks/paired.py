"""Audit paired decisions from the fixed release. Nothing is fitted or tuned."""
from protocol import *
from collections import Counter,defaultdict
from statistics import mean,median
import math
from itertools import product

def quant(vals,q):
    vals=sorted(vals)
    s=q*(len(vals)-1)
    lo=math.floor(s)
    return vals[lo]+(s-lo)*(vals[math.ceil(s)]-vals[lo])

def swap_p(diffs):
    # Exact two-sided paired permutation, swap both classifiers for the whole issue.
    # Integers are proportional to the contribution of each task to the fixed BA.
    score=abs(sum(diffs))
    hist=Counter({0:1})
    for d in diffs:
        z=Counter()
        for s,n in hist.items():
            z[s+d]+=n
            z[s-d]+=n
        hist=z
    return sum(n for k,n in hist.items() if abs(k)>=score)/sum(hist.values())

def ba(y,p):
    return mean(mean(int(p[k]==a) for k in y if y[k]==a) for a in (0,1))

def decision_test(tag,fam,truth,tasks,full,cut,draws=None):
    assert set(truth)==set(tasks)==set(full)==set(cut)
    assert all(set(z.values())<={0,1} for z in (truth,full,cut))
    blocks=sorted(set(tasks.values()))
    by=defaultdict(lambda:[0,0,0,0])
    changes=[]
    for k,y in truth.items():
        g=tasks[k]
        by[g][y]+=1
        change=int(full[k]==y)-int(cut[k]==y)
        by[g][y+2]+=change
        if change:changes.append(dict(setting=tag,variant=fam,task=g,id=k,label=y,full=full[k],variant_decision=cut[k],gain=change))
    def sums(bb):return [sum(by[t][j] for t in bb) for j in range(4)]
    def delta(bb):
        a,b,v,w=sums(bb)
        assert a*b>0
        return (v/a+w/b)/2
    n0,n1,_,_=sums(blocks)
    ds=[by[g][2]*n1+by[g][3]*n0 for g in blocks]
    fullba,cutba=ba(truth,full),ba(truth,cut)
    assert abs(delta(blocks)-fullba+cutba)<1e-12
    lo=hi=None
    if draws is not None:
        vals=[delta([blocks[i] for i in d]) for d in draws]
        lo,hi=quant(vals,.025),quant(vals,.975)
    rr=dict(setting=tag,variant=fam,pairs=len(truth),issues=len(blocks),full_ba=fullba,variant_ba=cutba,
            delta=delta(blocks),full_wins=sum(c['gain']==1 for c in changes),
            variant_wins=sum(c['gain']==-1 for c in changes),issues_better=sum(d>0 for d in ds),
            issues_worse=sum(d<0 for d in ds),issues_same=ds.count(0),swap_p=swap_p(ds),
            paired_lower=lo,paired_upper=hi)
    return rr,changes

def paired():
    base=D/'v25/screened'
    x=rows(base/'ablation_scores.jsonl')
    runs=load(base/'ablations.json')['runs']
    test=unique([r for r in rows(D/'v25/predictions.jsonl') if r['split']=='test'],lambda r:r['path'])
    boot=load(base/'bootstrap_draws.json')['issue']
    assert len(test)==383 and len(boot)==500 and all(len(z)==21 for z in boot)
    results,changed=[],[]
    variants=['no_visual','no_dtw','no_cross_match','no_raw_shortcut']
    for sc,n in [('with_benign',383),('without_benign',320),('browser_after',12)]:
        q={}
        if sc!='browser_after':
            ys={k:r['label'] for k,r in test.items() if n==383 or not r['synthetic_benign']}
            tasks={k:test[k]['task_id'] for k in ys}
            for run in runs:
                if run['scenario']!=sc:continue
                v=run['variant']
                part=unique([r for r in x if r['scenario']==sc and r['variant']==v and r['split']=='test'],lambda r:r['path'])
                assert set(part)==set(ys)
                assert all(ys[k]==r['label'] and r['prediction']==(r['score']>=run['threshold']) for k,r in part.items())
                q[v]={k:r['prediction'] for k,r in part.items()}
                assert abs(ba(ys,q[v])-run['test']['balanced_accuracy'])<1e-10
        else:
            data=load(PUB/'visual_v1/results.json')
            for v in ['full']+variants:
                part=unique([r for r in data[v]['predictions'] if r['split']=='test'],lambda r:r['id'])
                if v=='full':
                    ys={k:r['label'] for k,r in part.items()}
                    tasks={k:k.rsplit('-v',1)[0] for k in ys}
                assert all(ys[k]==r['label'] and r['prediction']==(r['score']>=data[v]['threshold']) for k,r in part.items())
                q[v]={k:r['prediction'] for k,r in part.items()}
        assert len(ys)==n and len(set(tasks.values()))==(3 if n==12 else 21)
        for v in variants:
            r,c=decision_test(sc,v,ys,tasks,q['full'],q[v],boot if n>12 else None)
            results.append(r)
            changed+=c
    assert len(results)==12
    prev=0
    for i,r in enumerate(sorted(results,key=lambda q:q['swap_p'])):
        prev=max(prev,min(1.,(len(results)-i)*r['swap_p']))
        r['holm_p']=prev
    table('module_tests.csv',results)
    table('module_disagreements.csv',changed)
    # Paired rotating folds. Never count five repeated random seeds as different tasks.
    rr=tab(PUB/'visual_local/out/predictions.csv')
    indexed=defaultdict(dict)
    for r in rr:
        if not r['split'].startswith('fold'):continue
        key=r['stage']+'_'+r['method']
        assert r['id'] not in indexed[key] and int(r['pred'])==int(float(r['score'])>=float(r['threshold']))
        indexed[key][r['id']]=r
    visuals=[]
    for stage,other in product(['before','after'],['no_pixels','clip','edges_only']):
        a=indexed[stage+'_local']
        b=indexed[('pixels' if other=='edges_only' else stage)+'_'+other]
        assert set(a)==set(b) and len(a)==60 and all(all(a[k][f]==b[k][f] for f in ['split','label','task']) for k in a)
        ys={k:int(z['label']) for k,z in a.items()}
        tasks={k:z['task'] for k,z in a.items()}
        assert len(set(tasks.values()))==15
        v,c=decision_test(stage+'_local',other,ys,tasks,{k:int(z['pred']) for k,z in a.items()},{k:int(z['pred']) for k,z in b.items()})
        # Folds have overlapping training sets. Keep these descriptive.
        for field in ['swap_p','paired_lower','paired_upper']:del v[field]
        visuals.append(v)
    table('browser_rotation.csv',visuals)
    return results,visuals

def who():
    x=D/'external'
    heur=load(x/'whowhen_graphmeta_report.json')['datasets']
    head=load(x/'whowhen_attribution_head_report.json')['datasets']
    joint,detail=[],[]
    for name,n in [('Hand-Crafted',58),('Algorithm-Generated',126)]:
        labels=None
        for method,obj in [('symptom',heur[name]['graphmeta_symptom']),('role',heur[name]['graphmeta_root_cause']),('head',head[name])]:
            z=unique(obj['predictions'],lambda r:r['file'])
            gold={k:(r['gold_agent'],int(r['gold_step'])) for k,r in z.items()}
            assert len(z)==n and (labels is None or gold==labels)
            labels=gold
            cats=Counter()
            for k,r in z.items():
                agent=bool(str(r['gold_agent']).strip()) and str(r['gold_agent']).strip()==str(r['pred_agent']).strip()
                step=str(r['pred_step']).strip()
                step=step.isascii() and step.isdecimal() and int(step)==gold[k][1]
                cats[agent,step]+=1
                detail.append(dict(dataset=name,method=method,file=k,agent=int(agent),step=int(step),joint=int(agent and step)))
            a,b,c,d=[cats[x] for x in [(True,True),(True,False),(False,True),(False,False)]]
            assert a+b==obj['agent_correct'] and a+c==obj['step_correct']
            joint.append(dict(dataset=name,method=method,n=n,both=a,agent_only=b,step_only=c,neither=d,joint=a/n))
    table('joint.csv',joint)
    table('joint_cases.csv',detail)
    return joint

def matched():
    assert sha(D/'v25/ssde.pt')==load(D/'comparison.json')['checkpoint_sha256']==CK
    a,b=[unique([r for r in rows(D/v/'predictions.jsonl') if r['split']=='test'],lambda r:(r['task_id'],r['mr_type'])) for v in ('v25','v26')]
    assert len(b)==28 and b.keys()<=a.keys() and len(set(k[0] for k in b))==2
    result=[]
    for k in sorted(b):
        x,y=a[k],b[k]
        assert all(x[j]==y[j] for j in ('label','synthetic_benign','synthetic_anomaly','threshold'))
        assert y['threshold']==T and y['model']=='mimo-v2.6-pro'
        for r in (x,y):
            assert 0<=r['probability']<=1 and (r['probability']>=T)==r['prediction']
        group='injection' if x['synthetic_anomaly'] else 'benign' if x['synthetic_benign'] else 'observed'
        assert group!='observed' or k[1] in ('mr1_noise','mr4_role_alias')
        result.append(dict(task=k[0],condition=k[1],stratum=group,label=x['label'],
                     v25_prob=x['probability'],v26_prob=y['probability'],v25_pred=x['prediction'],v26_pred=y['prediction'],
                     abs_delta=abs(y['probability']-x['probability'])))
    table('matched_version.csv',result)
    summary={}
    for group in ('observed','injection','benign'):
        z=[r for r in result if r['stratum']==group]
        rec=dict(n=len(z),issues=len(set(r['task'] for r in z)),positives=sum(r['label'] for r in z),
                 flips=sum(r['v25_pred']!=r['v26_pred'] for r in z),
                 median_abs_delta=median(r['abs_delta'] for r in z),max_abs_delta=max(r['abs_delta'] for r in z))
        for v in ['v25','v26']:
            rec[v+'_errors']=sum(r[v+'_pred']!=r['label'] for r in z)
            rec[v+'_recall']=sum(r[v+'_pred']*r['label'] for r in z)/rec['positives'] if rec['positives'] else None
        summary[group]=rec
    assert [r['n'] for r in summary.values()]==[4,18,6]
    assert summary['observed']['positives']==0
    return summary

if __name__=='__main__':
    m,u=paired()
    joint=who()
    versions=matched()
    dump('paired.json',dict(ablations=m,visual=u,attribution=joint,versions=versions))
    for z in m:print(z['setting'],z['variant'],*(round(z[k],5) for k in ['full_wins','variant_wins','delta','swap_p','holm_p']))
    for z in u:print(z['setting'],z['variant'],z['full_wins'],z['variant_wins'])
    print([(q['method'],q['both']) for q in joint],versions)
