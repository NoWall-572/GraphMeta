"""Preserve the backbone's logits on the training support, subject to the learned identity cap."""
from train import *
from copy import deepcopy
@torch.no_grad()
def run():
    torch.set_num_threads(1)
    first=OUT/'heads.pt'
    net=load_aligned(D/'v25/ssde.pt',first)
    stream=dataset()
    train=next(stream)
    val=next(stream)
    _,b,d=matrix(train)
    h=deepcopy(net.consistency)
    intercept=h.cut-1-F.softplus(h.margin)
    weights=F.softplus(h.raw_weight)
    x=torch.log1p(d/h.scales)
    # For softmin(s,L), s-softmin(s,L)=softplus(s-L). Keep this loss <=0.01
    # logit for every distinct training pair, using the smallest common positive scale.
    tol=.01
    response=x@weights
    assert (response>0).all()
    gain=max(1.,float(((b-math.log(math.expm1(tol))-intercept)/response).max()))
    scaled=weights*gain
    h.raw_weight.copy_(scaled+torch.log(-torch.expm1(-scaled)))
    maxloss=float((b-h(b,d)).max())
    assert maxloss<tol+1e-5
    def validation(head):
        y,b,x=matrix(val)
        score=head(b,x)
        return dict(ba=metrics([dict(label=int(v),alarm=bool(a)) for v,a in zip(y,score.sigmoid()>=T)])['ba'],
                    logloss=F.binary_cross_entropy_with_logits(score,y).item())
    a=validation(net.consistency)
    c=validation(h)
    accepted=c['ba']>=a['ba'] and c['logloss']<=a['logloss']
    print('validation',a,c,'scale',gain,'accepted',accepted,flush=True)
    # No test pair has been loaded when this decision is made.
    bundle=torch.load(first,map_location='cpu',weights_only=True)
    if accepted:bundle['consistency']=h.state_dict()
    final=OUT/'aligned.pt'
    torch.save(bundle,final)
    model=load_aligned(D/'v25/ssde.pt',final)
    test=next(stream)
    preds=[]
    identities={}
    for z in test:
        r=z['row']
        g=torch.load(D/'v25/graphs'/r['path'],weights_only=False,map_location='cpu')
        p=model.predict(g['src'],g['fol'])
        assert abs(p['original']-r['probability'])<1e-5
        if r['task_id'] not in identities:
            ident=model.predict(g['src'],g['src'].clone())
            assert not ident['alarm']
            identities[r['task_id']]=[ident['original'],ident['probability']]
        assert not model.predict(g['fol'],g['fol'].clone())['alarm']
        gold=z['gold']
        rank=next((i for i,j in enumerate(p['ranked_follow'],1) if j in gold),None)
        preds.append(dict(path=r['path'],task=r['task_id'],mr=r['mr_type'],label=r['label'],edited=bool(gold),
            benign=r['synthetic_benign'],observed=not(gold or r['synthetic_benign']),gold=gold,
            deleted=z['removed'],source_index=z['ids'],rank=rank,**p))
    assert len(identities)==21
    observed=[r for r in preds if r['observed']]
    full=[r for r in preds if r['edited']]
    single=[r for r in full if len(r['gold'])==1 and not r['deleted']]
    result=dict(tolerance=tol,gain=gain,max_train_shift=maxloss,initial_validation=a,candidate_validation=c,
        accepted=accepted,sha256=sha(final),threshold=T,identities=identities,
        upper=float(model.consistency(torch.tensor(80.),torch.zeros(13)).sigmoid()),
        test=metrics(preds),observed=metrics(observed),changed=sum(r['alarm']!=(r['original']>=T) for r in preds),
        alarm_and_edit=sum(r['alarm'] and r['rank']==1 for r in full),alarm_and_single=sum(r['alarm'] and r['rank']==1 for r in single))
    save(OUT/'aligned_predictions.json',preds)
    save(OUT/'aligned_summary.json',result)
    print(result['test'],result['observed'],result['changed'],result['alarm_and_single'])
if __name__=='__main__':run()
