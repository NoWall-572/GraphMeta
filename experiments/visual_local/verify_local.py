"""Standard-library audit for visual evidence study. With --write also generate tables."""
import argparse,collections,csv,json,hashlib,itertools,math,statistics,sys
from pathlib import Path
from collections import Counter,defaultdict

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def near(u,v,t=1e-10):assert abs(u-v)<t,(u,v)
def conf(rows):
    cell=Counter(rows)
    tp,tn,fp,fn=[cell[k] for k in ((1,1),(0,0),(0,1),(1,0))]
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,ba=(tp/(tp+fn)+tn/(tn+fp))/2,
                recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn))
def select(scores,labels):
    cut=sorted(set(scores))
    grid=[0.,1.]+cut+[(a+b)/2 for a,b in zip(cut,cut[1:])]
    choices=[(th,conf((y,int(x>=th)) for x,y in zip(scores,labels))) for th in grid]
    best=max(c['ba'] for _,c in choices)
    th,c=max(((th,c) for th,c in choices if c['ba']>=best-.006),
             key=lambda v:(v[1]['recall'],v[1]['ba'],v[1]['f1'],-v[0]))
    return th,c['ba']
def check(root,write=False):
    if not __debug__:raise ValueError('Assertions disabled')
    base=root/'data' if (root/'data/visual_local').is_dir() else root
    d=base/'visual_local/out'; original=base/'visual_v1'
    if (d/'SHA256SUMS').is_file() and not write:
        for raw in (d/'SHA256SUMS').read_text().splitlines():
            digest,k=raw.split('  ',1)
            assert (d/k).resolve().is_relative_to(d.resolve()) and sha(d/k)==digest
    ds=read(d/'design.json')
    assert ds['protocol']==sha(Path(__file__).with_name('protocol.md'))
    assert ds['manifest']==sha(original/'study_graphs/graph_manifest.jsonl')
    old=read(original/'results.json')
    samples=ds['samples']
    meta={x['id']:x for x in samples}
    splits=ds['splits']
    assert len(samples)==len(meta)==60 and len(ds['frames'])==75
    for k,frame in ds['frames'].items():
        t,v=k.split('-')[-2:]
        assert sha(original/'study'/t/v/'screen.png')==frame['screen_sha']
    matched=defaultdict(list)
    for line in (original/'study_graphs/graph_manifest.jsonl').read_text().splitlines():
        e=json.loads(line);r=meta[e['followup_trace_id']]
        assert (r['task'],r['source'],r['label'],r['effect'],r['width'])==(e['task_id'],e['source_trace_id'],e['label'],e['mode'],ds['frames'][r['id']]['width'])
        assert splits['primary'][r['task']]==e['split']
        matched[r['task'],r['width']].append(r)
    assert len(matched)==30
    for group in matched.values():
        assert len(group)==2 and {g['label'] for g in group}=={0,1} and len({g['nonvisual'] for g in group})==1
    assert len(splits)==6 and Counter(splits['primary'].values())=={'train':10,'val':2,'test':3}
    tasks=sorted(splits['primary'],key=lambda k:hashlib.sha256(('visual-v2|'+k).encode()).hexdigest())
    for i in range(5):
        assert splits['fold'+str(i)]=={t:('test' if j//3==i else 'val' if j//3==(i+1)%5 else 'train') for j,t in enumerate(tasks)}
    totals=defaultdict(list);done=set();test_rows=[]
    for path in sorted((d/'runs').glob('*.json')):
        z=read(path)
        split,stage,method,seed=[z[k] for k in ('split','time','model','seed')]
        key=(split,stage,method,seed)
        assert key not in done
        done.add(key)
        def in_split(tag):return [r for r in samples if splits[split][r['task']]==tag]
        for tag in ['val','test']:
            expected=in_split(tag)
            assert [v['id'] for v in z[tag]]==[r['id'] for r in expected]
            assert all(q['pred']==int(q['score']>=z['threshold']) and 0<=q['score']<=1 for q in z[tag])
        y=[r['label'] for r in in_split('val')]
        vs=[row['score'] for row in z['val']]
        thr,ba=select(vs,y)
        near(thr,z['threshold'])
        if seed is not None:
            hist=z['history']
            assert len(hist)==8
            for h in hist:
                assert len(h['validation'])==len(y)
                th,score=select(h['validation'],y)
                near(th,h['threshold']);near(score,h['ba'])
            best=max(range(8),key=lambda i:hist[i]['ba'])
            assert best+1==z['epoch'] and hist[best]['validation']==vs
        if method=='local':
            for j,col in enumerate(zip(*(row['detail'] for row in in_split('train')))):
                near(z['mean'][j],statistics.mean(col),1e-6)
                near(z['scale'][j],max(1e-6,statistics.pstdev(col)),1e-6)
        if stage=='after' and split=='primary' and seed==42 and method in ('clip','no_pixels'):
            prev=old['full' if method=='clip' else 'no_visual']
            near(thr,prev['threshold'])
            assert [r['score'] for r in z['val']+z['test']]==[r['score'] for r in prev['predictions']]
        pred={q['id']:q for q in z['test']}
        lab=lambda k:meta[k]['label']
        m=conf((lab(k),r['pred']) for k,r in pred.items())
        positives=[r['score'] for k,r in pred.items() if lab(k)]
        negatives=[r['score'] for k,r in pred.items() if not lab(k)]
        m['auc']=sum((p>n)+.5*(p==n) for p in positives for n in negatives)/36
        m['wins']=m['ties']=0
        per_task=defaultdict(int)
        for (task,w),pair in matched.items():
            if splits[split][task]!='test':continue
            neg,pos=sorted(pair,key=lambda r:r['label'])
            p,n=pred[pos['id']]['score'],pred[neg['id']]['score']
            m['wins']+=int(p>n);m['ties']+=int(p==n)
            per_task[task]+=pred[pos['id']]['pred']+1-pred[neg['id']]['pred']
            if stage=='before' and method=='no_pixels':assert p==n,(key,pos['id'],p,n)
        if stage=='before' and method=='no_pixels':near(m['ba'],.5);near(m['auc'],.5)
        assert len(per_task)==3 and sum(per_task.values())==m['tp']+m['tn']
        m.update(tag=split,seed=seed,correct_by_issue=dict(per_task),errors=[k for k,r in pred.items() if r['pred']!=lab(k)])
        totals['fixed' if split=='primary' else 'rotated',stage,method].append(m)
        for k,r in pred.items():
            test_rows.append(dict(split=split,stage=stage,method=method,seed=seed,id=k,task=meta[k]['task'],width=meta[k]['width'],effect=meta[k]['effect'],label=lab(k),score=r['score'],threshold=thr,pred=r['pred']))
    assert done=={(s,t,m,k) for s in splits for t in ('before','after') for m in ('no_pixels','clip','local') for k in (range(42,47) if s=='primary' else [42])}|{(s,'pixels',m,None) for s in splits for m in ('edges_only','cosine_only')}
    out={}
    for (part,t,m),rows in sorted(totals.items()):
        nm=part+'/'+t+'/'+m
        entry=dict(runs=rows)
        for metric in ['ba','auc','f1']:
            vals=[r[metric] for r in rows]
            entry[metric]=statistics.mean(vals)
            if len(vals)>1:entry[metric+'_sd']=statistics.stdev(vals)
        for metric in ['tp','tn','fp','fn','wins','ties']:
            entry[metric]=sum(r[metric] for r in rows)
        out[nm]=entry
        print(nm,'BA %.4f AUC %.4f wins %d ties %d'%(entry['ba'],entry['auc'],entry['wins'],entry['ties']))
    if write:
        (d/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        with (d/'predictions.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(test_rows[0]));w.writeheader();w.writerows(test_rows)
    else:
        assert out==read(d/'summary.json')
        with (d/'predictions.csv').open(encoding='utf8',newline='') as f:
            assert list(csv.DictReader(f))==[{k:str(v) if v is not None else '' for k,v in row.items()} for row in test_rows]
    print('PASS: 30 matched contrasts, 75 frame hashes, 72 score sets,',len(test_rows),'test decisions and historical replay.')
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',nargs='?',type=Path,default=Path('.'))
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    check(args.root,args.write)
