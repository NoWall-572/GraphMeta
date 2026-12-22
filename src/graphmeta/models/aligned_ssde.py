"""Trainable consistency envelope and event alignment for a frozen SSDE detector.

The localizer reports edited sites. A ranked event is not an attribution of real-world causation.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F

@dataclass
class Alignment:
    # Link for each follow-up node, -1 denotes a new event. Removed source nodes are separate.
    links: list
    removed: list
    event: torch.Tensor
    graph: torch.Tensor
    n_follow: int

def _rms(a,b):
    return torch.cdist(a.float(),b.float(),compute_mode='donot_use_mm_for_euclid_dist')/math.sqrt(a.size(1))

def _edge_distance(a,b):
    ea,eb=a.edge_index.size(1),b.edge_index.size(1)
    if ea!=eb:return abs(ea-eb)/max(ea,eb,1)
    if not ea:return 0.
    return max(float((a.edge_index!=b.edge_index).float().mean()),
               float((a.edge_attr-b.edge_attr).abs().mean()))

def align(src,fol):
    """Minimum-cost, type-constrained one-to-one alignment with insertion/deletion dummies.
    Graph construction and the assignment run on CPU without gradients.
    """
    n,m=src.num_nodes,fol.num_nodes
    if min(n,m)<1:raise ValueError('Empty graph')
    if src.x.device.type!='cpu' or fol.x.device.type!='cpu':raise ValueError('CPU alignment required')
    # Feature schema v1. Time and index changes are not content edits.
    a,b=src.x[:,7:],fol.x[:,7:]
    raw=_rms(a,b)
    text=_rms(src.text_x,fol.text_x)
    visual=_rms(src.vision_x,fol.vision_x)
    time=(src.node_time[:,None]-fol.node_time[None,:]).abs()
    pos=(torch.arange(n)[:,None]/max(n-1,1)-torch.arange(m)[None,:]/max(m-1,1)).abs()
    cost=(.54*torch.tanh(9*raw)+.34*torch.tanh(7*text)+.08*torch.tanh(7*visual)+.025*time+.015*pos)
    cost[src.node_type[:,None]!=fol.node_type[None,:]]=100
    mat=np.full((n+m,n+m),100.,dtype=np.float64)
    mat[:n,:m]=cost.numpy()
    mat[np.arange(n),m+np.arange(n)]=.405
    mat[n+np.arange(m),np.arange(m)]=.405
    mat[n:,m:]=0
    rr,cc=linear_sum_assignment(mat)
    links=[-1]*m
    for i,j in zip(rr,cc):
        if i<n and j<m:links[j]=int(i)
    missing=sorted(set(range(n))-set(links))
    ids=torch.tensor(links)
    jj=torch.arange(m)
    ii=ids.clamp_min(0)
    added=ids<0
    def element(x):
        return torch.where(added,1.,x[ii,jj])
    delta=torch.stack([element(d) for d in [raw,text,visual,time,pos]],1)
    nearest=raw.masked_fill(src.node_type[:,None]!=fol.node_type[None,:],float('inf')).min(0).values.clamp(max=1)
    extra=(b-a[ii]).abs()
    extra[added]=b[added].abs()
    # No file IDs, event names, operator IDs or mutation metadata enter the predictor.
    feats=torch.cat([delta,nearest[:,None],added.float()[:,None],fol.x[:,:3],extra],1)
    pooled=torch.cat([delta.max(0).values,delta.mean(0),torch.tensor([
        len(missing)/n,float(added.float().mean()),_edge_distance(src,fol)])])
    assert torch.isfinite(feats).all() and torch.isfinite(pooled).all() and pooled.min()>=0
    return Alignment(links,missing,feats,pooled,m)

class ConsistencyHead(nn.Module):
    """Smooth minimum of the frozen logit and an increasing function of graph differences."""
    def __init__(self,threshold):
        super().__init__()
        if not 0<threshold<1:raise ValueError('Bad decision threshold')
        self.register_buffer('cut',torch.tensor(math.log(threshold/(1-threshold))))
        self.register_buffer('scales',torch.tensor([.03,.03,.03,.10,.10]*2+[.12,.12,.10]))
        self.raw_weight=nn.Parameter(torch.full((13,),1.))
        self.margin=nn.Parameter(torch.tensor(0.))
    def forward(self,base,diff):
        # At zero distance the ceiling is strictly below the decision logit for every input.
        # Softplus keeps a positive learned slope and a margin of at least one logit.
        limit=self.cut-1.-F.softplus(self.margin)+torch.log1p(diff/self.scales)@F.softplus(self.raw_weight)
        return -torch.logaddexp(-base,-limit)

class EventHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,48),nn.ReLU(),nn.Linear(48,1))
    def forward(self,features):
        return self.net(features).squeeze(-1)

class AlignedSSDE(nn.Module):
    """Frozen graph encoder, consistency head and supervised event scores, evaluated pairwise."""
    def __init__(self,base,consistency,localizer,threshold):
        super().__init__()
        self.base=base.eval()
        self.consistency=consistency
        self.localizer=localizer
        self.threshold=threshold

    @torch.inference_mode()
    def predict(self,source,follow):
        if self.training or self.base.training:raise RuntimeError('Call eval() before scoring')
        for g in (source,follow):
            if getattr(g,'pixel_schema',None) is not None and bool(g.pixel_schema.any()):
                raise ValueError('These heads require the legacy v25 schema. Use the pixel checkpoint for UI traces.')
        def pack(g):
            return (g.x,g.edge_index,torch.zeros(g.num_nodes,dtype=torch.long),g.edge_attr,g.node_type,
                    g.node_time,g.text_x,g.vision_x,g.visual_mask)
        info=align(source,follow)
        base=self.base(pack(source),pack(follow)).score.reshape(())
        prob=float(self.consistency(base,info.graph).sigmoid())
        scores=self.localizer(info.event).sigmoid().tolist()
        order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
        return dict(probability=prob,alarm=prob>=self.threshold,original=float(base.sigmoid()),links=info.links,
                    removed=info.removed,ranked_follow=order,site_scores=scores)

def load_aligned(encoder_path,heads_path):
    import hashlib
    from .ssde import SSDE
    h=torch.load(heads_path,weights_only=True,map_location='cpu')
    with open(encoder_path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=h['base_sha256']:raise ValueError('Encoder mismatch')
    w=torch.load(encoder_path,weights_only=True,map_location='cpu')
    cfg=dict(w['config'])
    if cfg.pop('feature_mask')!='none' or w['threshold']!=h['threshold']:raise ValueError('Head configuration mismatch')
    base=SSDE(**cfg)
    base.load_state_dict(w['state_dict'])
    cons=ConsistencyHead(w['threshold'])
    cons.load_state_dict(h['consistency'])
    if abs(float(cons.cut)-math.log(w['threshold']/(1-w['threshold'])))>1e-6 or not (cons.scales>0).all():
        raise ValueError('Inconsistent threshold or distance scales')
    loc=EventHead(h['width'])
    loc.load_state_dict(h['localizer'])
    return AlignedSSDE(base,cons,loc,w['threshold']).eval()
