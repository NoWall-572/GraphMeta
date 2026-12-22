"""Fixed protocol: task-disjoint SSDE refits on visual reviews; no new API requests."""
import sys,json,copy,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler,DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from graphmeta.io.graph_dataset import load_graph_pairs
from graphmeta.models.ssde import SSDE
sys.path.insert(0,'scripts')
from train_eval import _collate,_PairDataset,_run_epoch,_compute_metrics,_select_threshold
D=Path('data/visual_v1')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def main():
    torch.set_num_threads(1)
    assert read(D/'study_all.gate.json')['passed']
    records=load_graph_pairs(D/'study_graphs')
    meta=[json.loads(l) for l in (D/'study_graphs/graph_manifest.jsonl').read_text().splitlines()]
    lookup={m['followup_trace_id']:m for m in meta}
    assert len(records)==len(lookup)==60
    split={p:[i for i,r in enumerate(records) if lookup[r.followup_trace_id]['split']==p] for p in ['train','val','test']}
    for p,n in zip(split,[40,8,12]):
        assert len(split[p])==n and sum(records[i].label for i in split[p])==n//2
    dev=torch.device('cpu')
    out={}
    for v in ['full','no_visual','no_cross_match','no_dtw','no_raw_shortcut','pooled_text']:
        torch.manual_seed(42);random.seed(42);np.random.seed(42)
        if v=='pooled_text':
            def x(g):return g.text_x.mean(dim=0).numpy()
            X=[]
            for r in records:
                a,b=x(r.src),x(r.fol)
                X.append(np.concatenate((a,b,np.abs(a-b),b-a)))
            X=np.array(X)
            y=np.array([r.label for r in records])
            model=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',solver='liblinear',random_state=42,max_iter=2000))
            model.fit(X[split['train']],y[split['train']])
            scores={p:model.decision_function(X[split[p]]).tolist() for p in ['val','test']}
            thr=_select_threshold(scores['val'],y[split['val']].tolist())
            hist=[];epoch=None
        else:
            ds={p:_PairDataset(records,split[p]) for p in split}
            sampler=WeightedRandomSampler([1./20]*40,40,replacement=True)
            loaders={p:DataLoader(ds[p],batch_size=4,sampler=sampler if p=='train' else None,collate_fn=_collate) for p in ds}
            model=SSDE(input_dim=records[0].src.x.size(1),hidden_dim=256,gnn_layers=3,dropout=.1,
                       use_visual=v!='no_visual',use_dtw=v!='no_dtw',use_cross_match=v!='no_cross_match',use_raw_shortcut=v!='no_raw_shortcut')
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
            hist=[];best=-1
            for k in range(1,9):
                loss,_,_=_run_epoch(model,loaders['train'],optimizer,dev,'bce')
                with torch.no_grad():_,s,y=_run_epoch(model,loaders['val'],None,dev,'bce')
                th=_select_threshold(s,y)
                ba=_compute_metrics(s,y,th)['balanced_accuracy']
                hist.append(dict(epoch=k,loss=loss,val_ba=ba,threshold=th,val_logits=s))
                if ba>best:
                    best,epoch,thr,state=ba,k,th,copy.deepcopy(model.state_dict())
            model.load_state_dict(state)
            (D/'weights').mkdir(exist_ok=True)
            torch.save(state,D/'weights'/(v+'.pt'))
            with torch.no_grad():scores={p:_run_epoch(model,loaders[p],None,dev,'bce')[1] for p in ['val','test']}
        rows=[];summ={}
        for p,logits in scores.items():
            labels=[records[i].label for i in split[p]]
            probs=torch.sigmoid(torch.tensor(logits)).tolist()
            summ[p]=_compute_metrics(logits,labels,thr)
            for i,prob,raw in zip(split[p],probs,logits):
                rec=records[i]
                rows.append(dict(id=rec.followup_trace_id,split=p,label=rec.label,score=prob,logit=raw,prediction=int(prob>=thr)))
        out[v]=dict(epoch=epoch,threshold=thr,history=hist,summary=summ,predictions=rows)
        print(v,epoch,summ['test'],flush=True)
    save(D/'results.json',out)
if __name__=='__main__':main()
