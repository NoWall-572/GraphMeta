"""Check the stored visual protocol, scores, charges and task splits without any model or API."""
from pathlib import Path
from decimal import Decimal
from collections import Counter
import json,hashlib,sys,math
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def delta(p,q):
    from PIL import Image,ImageChops
    with Image.open(p) as a, Image.open(q) as b:
        assert a.size==b.size
        gray=ImageChops.difference(a.convert('RGB'),b.convert('RGB')).convert('L')
        return sum(gray.histogram()[12:])
def count(rows,thr):
    c=Counter((r['label'],int(r['score']>=thr)) for r in rows)
    tp,tn,fp,fn=(c[k] for k in [(1,1),(0,0),(0,1),(1,0)])
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,f1=2*tp/(2*tp+fn+fp),recall=tp/(tp+fn))
def threshold(val):
    s=sorted(set(r['score'] for r in val))
    cand=[(t,count(val,t)) for t in [0.,1.]+s+[(a+b)/2 for a,b in zip(s,s[1:])]]
    top=max(m['balanced_accuracy'] for _,m in cand)
    return max((m['recall'],m['balanced_accuracy'],m['f1'],-t) for t,m in cand if m['balanced_accuracy']>=top-.006)[3]*-1
def check(d):
    if not __debug__:raise ValueError('Do not use -O')
    if (d/'data/visual_v1').is_dir():d=d/'data/visual_v1'
    if (d/'SHA256SUMS').is_file():
        for line in (d/'SHA256SUMS').read_text().splitlines():
            digest,k=line.split('  ',1)
            assert (d/k).resolve().is_relative_to(d.resolve()) and sha(d/k)==digest,k
    plan=read(d/'plan.json')
    split={c['task_id']:c['split'] for c in plan['cases']}
    assert Counter(split.values())=={'train':10,'val':2,'test':3}
    assert all(c['split']=='train' for c in plan['cases'] if c['phase']=='pilot')
    old=d.parent/'version_transfer/v25/splits.json'
    if old.exists():
        for k,p in split.items():assert k in read(old)['splits'][p]['task_ids']
    bill=lines(d/'receipts.jsonl')
    live=[r for r in bill if r['case'].startswith('study/')]
    ids={r['id']:r for r in bill if r.get('id')}
    assert len(ids)==len(bill)
    for r in bill:
        assert r['status']==200 and r['total']==r['prompt']+r['completion']
        assert r['provider']=='xiaomi' and r['model']==r['requested']=='xiaomi/mimo-v2.6-pro'
        assert r['tier']=='standard' and r['usd']>0 and r['finish'] in ('stop','length')
    used=set();stat=Counter();items={};leaks=[]
    def receipt(folder,stage):
        a=read(folder/(stage+'.json'))
        r=a['receipt']
        assert r==ids[r['id']] and r['finish']=='stop' and r['id'] not in used
        assert r['case']==folder.relative_to(d).as_posix() and r['stage']==stage
        assert r['image_parts']==int(stage=='VisualQA')
        used.add(r['id'])
        return a
    for c in plan['cases']:
        root=d/'study'/c['id']
        coder=receipt(root,'Coder')
        cond=[]
        for key in ['base','v0','v1','v2','v3']:
            f=root/key
            qa=receipt(f,'VisualQA')
            dev=receipt(f,'CoderReview')
            res=read(f/'result.json')
            m=res['metrics'];v=res['view']
            assert v['key']==key and res['task']==c['task_id']
            assert qa['receipt']['png_sha']==m['screen_sha']==sha(f/'screen.png')
            assert qa['receipt']['size']==[v['width'],548] and qa['answer'] in dev['prompt']
            assert coder['answer'].upper().startswith(res['color']) and res['color'] in qa['prompt']
            assert qa['answer'].upper().startswith(res['qa']) and dev['answer'].upper().startswith(res['action'])
            y=int(v['mode']!='normal')
            assert y==m['label']==int(m['changed_pixels']>0)
            assert m['total_ink']>200
            assert delta(f/'screen.png',f/'clean.png')==m['changed_pixels']
            from PIL import Image
            with Image.open(f/'screen.png') as im:
                assert hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()==qa['receipt']['pixel_sha']
            assert res['post']['remaining_edits']==(0 if res['action']=='RESTORE' else m['changed_pixels'])
            assert delta(f/'after.png',f/'clean.png')==res['post']['remaining_edits']
            qa_fail=res['qa']=='FAIL'
            stat['qa_correct']+=int(qa_fail==y)
            stat['unresolved']+=int(res['post']['remaining_edits']>0)
            stat['qa_missed']+=int(y and not qa_fail)
            stat['qa_false_alarm']+=int(not y and qa_fail)
            stat['reported_but_unresolved']+=int(qa_fail and res['post']['remaining_edits']>0)
            if res['post']['remaining_edits']>0:leaks.append((c['id'],key))
            cond.append((v['width'],v['mode']))
            if key!='base':items[c['task_id']+'-'+key]=(c['task_id'],y,v['mode'])
        assert sorted(cond)==sorted([(820,'normal'),(620,'normal'),(620,'occluded'),(960,'normal'),(960,'clipped')])
    assert len(used)==165 and len(items)==60 and len(used)==sum(r['finish']=='stop' for r in live)
    gate=read(d/'study_all.gate.json')
    assert gate['passed'] and gate['plan']==sha(d/'plan.json') and gate['screened']['reviews_correct']==stat['qa_correct']
    assert gate['screened']['after_clean']==75-stat['unresolved']
    graphs=d/'study_graphs'
    manifest=lines(graphs/'graph_manifest.jsonl')
    for r in manifest:
        assert items[r['followup_trace_id']]==(r['task_id'],r['label'],r['mode'])
        assert split[r['task_id']]==r['split'] and sha(graphs/r['path'])==r['sha256']
    assert len(manifest)==len({r['followup_trace_id'] for r in manifest})==60
    scores=read(d/'results.json')
    assert set(scores)=={'full','no_cross_match','no_visual','no_raw_shortcut','no_dtw','pooled_text'}
    for v,x in scores.items():
        pred=x['predictions'];cut=x['threshold']
        assert len(pred)==len({r['id'] for r in pred})==20
        for r in pred:
            task,y,kind=items[r['id']]
            assert y==r['label'] and r['split']==split[task]
            assert abs(1/(1+math.exp(-r['logit']))-r['score'])<1e-6
            assert int(r['score']>=cut)==r['prediction']
        for p,n in [('val',8),('test',12)]:
            rows=[r for r in pred if r['split']==p]
            assert len(rows)==n and sum(r['label'] for r in rows)==n//2
            if p=='val':assert abs(threshold(rows)-cut)<1e-10
            for k,value in count(rows,cut).items():assert abs(x['summary'][p][k]-value)<1e-8
        if v!='pooled_text':
            assert len(x['history'])==8
            best=max(x['history'],key=lambda r:r['val_ba'])
            assert best['epoch']==x['epoch'] and best['threshold']==cut
        m=x['summary']['test']
        print(v,round(m['balanced_accuracy'],4),round(m['f1'],4),m['fp'],m['fn'])
    def amounts(rows):
        return {'requests':len(rows),'usd':str(sum(Decimal(str(x['usd'])) for x in rows)),
            'tokens':sum(x['total'] for x in rows),'image_calls':sum(x['image_parts'] for x in rows)}
    assert Decimal(amounts(live)['usd'])==Decimal(gate['charged_usd'])
    print('PASS 15 tasks / 75 screenshots / 60 pairs / 120 decisions')
    print(dict(stat),amounts(bill),amounts(live))
    return dict(observations=dict(stat),all_costs=amounts(bill),study_costs=amounts(live),
            calibration=amounts([r for r in bill if not r['case'].startswith('study/')]),
            accepted=amounts([r for r in live if r['id'] in used]),unresolved=leaks)
if __name__=='__main__':check(Path(sys.argv[1]) if len(sys.argv)>1 else Path('data/visual_v1'))
