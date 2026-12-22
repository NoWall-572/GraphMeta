"""Fixed visual comparison. Run prepare_views.py first. No network or paid calls."""
import argparse,hashlib,json,random,sys,os,copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,WeightedRandomSampler
from sklearn.linear_model import LogisticRegression
from prepare_views import D,S,O,P,get,save,sha,strip
from graphmeta.models.ssde import SSDE
from graphmeta.models.local_ssde import LocalSSDE,training_stats,standardize
from train_eval import _collate,_batch_tuple,_select_threshold
ARMS=('no_pixels','clip','local')
TIMES=('before','after')
SEEDS=(42,43,44,45,46)
def init():
    global design,views
    torch.set_num_threads(1)
    design=get(O/'design.json')
    assert design['protocol']==sha(P/'protocol.md')
    views=torch.load(S/'work/views.pt',map_location='cpu',weights_only=False)
def example(r,t,mode):
    def graph(k):
        data=views[k]; g=data[t]
        if mode=='no_pixels':return strip(g)
        if mode=='local':
            g=g.clone();g.spatial_detail=data['detail']
        return g
    return (graph(r['source']),graph(r['id']),r['label'])
def packed(g):
    values=_batch_tuple(g)
    if hasattr(g,'spatial_detail'):
        return values+(g.spatial_detail,)
    return values
def epoch(model,loader,opt=None):
    model.train(opt is not None)
    logits=[]
    with torch.set_grad_enabled(opt is not None):
        for x,y,label in loader:
            if opt is not None:opt.zero_grad()
            h=model(packed(x),packed(y)).score
            if opt is not None:
                loss=torch.nn.functional.binary_cross_entropy_with_logits(h,label.float())
                loss.backward()
                opt.step()
            logits.extend(h.detach().tolist())
    return logits
def sigmoid(scores):
    return torch.sigmoid(torch.tensor(scores)).tolist()
def decisions(rows,scores,threshold):
    return [dict(id=r['id'],score=sc,pred=int(sc>=threshold)) for r,sc in zip(rows,scores)]
def ba(rows,prob,thr):
    assert len(rows)==len(prob) and sum(r['label'] for r in rows)*2==len(rows)
    return sum(int(sc>=thr)==r['label'] for r,sc in zip(rows,prob))/len(rows)
def calibrate(rows,logits):
    th=_select_threshold(logits,[r['label'] for r in rows])
    return dict(validation=sigmoid(logits),threshold=th,ba=ba(rows,sigmoid(logits),th))
def fit(job):
    split,t,mode,seed=job
    fold=design['splits'][split]
    rows={k:[r for r in design['samples'] if fold[r['task']]==k] for k in ('train','val','test')}
    rng=42 if seed is None else seed
    torch.manual_seed(rng);random.seed(rng);np.random.seed(rng)
    run=dict(split=split,time=t,model=mode,seed=seed)
    features={k:torch.tensor([r['detail'] for r in rs]) for k,rs in rows.items()}
    if mode in ('edges_only','cosine_only'):
        if mode=='edges_only':
            mu,sd=training_stats(features['train'])
            X={k:standardize(v,mu,sd).numpy() for k,v in features.items()}
            clf=LogisticRegression(C=1,solver='liblinear',class_weight='balanced',random_state=42)
            clf.fit(X['train'],[r['label'] for r in rows['train']])
            raw={k:clf.decision_function(x).tolist() for k,x in X.items()}
        else:
            raw={k:[r['clip_distance'] for r in rs] for k,rs in rows.items()}
        pick=calibrate(rows['val'],raw['val'])
        scores=sigmoid(raw['test'])
    else:
        ds={k:[example(r,t,mode) for r in rs] for k,rs in rows.items()}
        n=len(ds['train'])
        sampler=WeightedRandomSampler([2./n]*n,n,replacement=True)
        dl={k:DataLoader(dataset,batch_size=4,sampler=sampler if k=='train' else None,collate_fn=_collate) for k,dataset in ds.items()}
        args=dict(input_dim=ds['train'][0][0].x.size(1),hidden_dim=256,gnn_layers=3,dropout=.1,use_visual=mode!='no_pixels')
        if mode=='local':
            model=LocalSSDE(**args)
            model.set_training_stats(features['train'])
            shared=[p for name,p in model.named_parameters() if name!='detail_weight']
            opt=torch.optim.Adam([{'params':shared},{'params':[model.detail_weight],'lr':.02}],lr=.0001)
        else:
            model=SSDE(**args)
            opt=torch.optim.Adam(model.parameters(),lr=.0001)
        hist=[];best=-1
        for ep in range(1,9):
            epoch(model,dl['train'],opt)
            decision=calibrate(rows['val'],epoch(model,dl['val']))
            hist.append(decision)
            if decision['ba']>best:
                pick=decision
                best=decision['ba']
                run['epoch']=ep
                state=copy.deepcopy(model.state_dict())
        model.load_state_dict(state)
        run['history']=hist
        if mode=='local':
            run['weights']=model.detail_weight.detach().tolist()
            run['mean']=model.detail_mean.tolist()
            run['scale']=model.detail_scale.tolist()
        scores=sigmoid(epoch(model,dl['test']))
        if split=='primary' and seed==42:
            folder=S/'work/weights'; folder.mkdir(exist_ok=True,parents=True)
            torch.save(state,folder/(mode+'_'+t+'.pt'))
    run.update(threshold=pick['threshold'],val=decisions(rows['val'],pick['validation'],pick['threshold']),
               test=decisions(rows['test'],scores,pick['threshold']))
    key='_'.join(map(str,job))
    save(O/'runs'/(key+'.json'),run)
    return key
def jobs():
    for split in ['primary']+['fold'+str(i) for i in range(5)]:
        for t in TIMES:
            for seed in SEEDS if split=='primary' else [42]:
                for m in ARMS:yield split,t,m,seed
        for m in ('edges_only','cosine_only'):yield split,'pixels',m,None
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    todo=[job for job in jobs() if not (args.resume and (O/'runs'/('_'.join(map(str,job))+'.json')).exists())]
    if args.workers==1:
        init()
        for j in todo:print(fit(j),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
            for k in pool.map(fit,todo):print(k,flush=True)
    print('COMPLETE',len(todo))
