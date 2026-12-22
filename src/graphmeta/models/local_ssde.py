"""Optional local visual evidence for SSDE. No coordinates, DOM, or control renders required."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from graphmeta.models.ssde import SSDE

SCALES=(8,32)
GRID=8
FEATURES=4*len(SCALES)
CHANNELS=3+GRID**2

def describe_frame(path: Path) -> torch.Tensor:
    """One frame per browser graph. Compare native pixels before spatial pooling."""
    with Image.open(path) as im:
        rgb=np.asarray(im.convert('RGB'),dtype=np.int16)
    h,w,_=rgb.shape
    dx=np.zeros((h,w),dtype=np.float32)
    dy=np.zeros_like(dx)
    dx[:,1:]=np.abs(np.diff(rgb,axis=1)).max(axis=2)>=32
    dy[1:,:]=np.abs(np.diff(rgb,axis=0)).max(axis=2)>=32
    desc=[]
    for side in SCALES:
        def tiles(arr):
            y=np.arange(0,h,side); x=np.arange(0,w,side)
            return np.add.reduceat(np.add.reduceat(arr,y,axis=0),x,axis=1)
        u,v=tiles(dx),tiles(dy)
        mass=np.sqrt(u*v)
        cells=np.zeros((GRID,GRID),dtype=np.float32)
        # Bucket tile centres by relative screen position. Each tile contributes once.
        i,j=np.indices(mass.shape)
        py=np.minimum(GRID-1,((2*i+1)*side*GRID)//(2*h))
        px=np.minimum(GRID-1,((2*j+1)*side*GRID)//(2*w))
        np.add.at(cells,(py,px),mass)
        desc.append(np.concatenate(([u.sum(),v.sum(),mass.sum()],cells.flatten())))
    return torch.from_numpy(np.stack(desc)).float().unsqueeze(0)

def comparison(ref,follow):
    """Return [B,8] losses, bounded, finite even on a blank reference."""
    if ref.shape!=follow.shape or ref.ndim!=3 or ref.shape[1:]!=(len(SCALES),CHANNELS):
        raise ValueError('One valid frame descriptor required per side and example')
    a,b=ref[:,:,:3],follow[:,:,:3]
    signed=(a-b)/(a+b).clamp_min(1e-6)
    r=ref[:,:,3:].reshape(-1,len(SCALES),GRID,GRID)
    f=follow[:,:,3:].reshape_as(r)
    near=F.max_pool2d(f,3,stride=1,padding=1)
    unmatched=F.relu(r-near).sum((2,3))/r.sum((2,3)).clamp_min(1e-6)
    return torch.cat((signed,unmatched.unsqueeze(2)),dim=2).flatten(1)

def training_stats(features):
    return features.mean(0),features.std(0,unbiased=False).clamp_min(1e-6)

def standardize(x,mean,scale):
    return ((x-mean)/scale).clamp(-4,4)

class LocalSSDE(SSDE):
    """SSDE with a trainable additive visual logit. The base checkpoint format stays intact."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('detail_mean',torch.zeros(FEATURES))
        self.register_buffer('detail_scale',torch.ones(FEATURES))
        # A zero start exactly matches SSDE and preserves the random stream of its core.
        self.detail_weight=nn.Parameter(torch.zeros(FEATURES))

    @torch.no_grad()
    def set_training_stats(self,training_pairs):
        mu,sd=training_stats(training_pairs)
        self.detail_mean.copy_(mu)
        self.detail_scale.copy_(sd)

    def forward(self,src,fol):
        out=super().forward(src,fol)
        if not self.use_visual:
            return out
        for packed in (src,fol):
            if len(packed)!=11 or not packed[9]:
                raise ValueError("LocalSSDE requires the pixel schema and frame descriptors")
            counts=packed[8].new_zeros(out.score.numel())
            counts.index_add_(0,packed[2],packed[8])
            if not torch.all(counts==1):
                raise ValueError("LocalSSDE expects one image-bearing state per graph")
        delta=comparison(src[10],fol[10])
        features=standardize(delta,self.detail_mean,self.detail_scale)
        out.score=out.score+features@self.detail_weight
        out.local_features=features
        out.pair_features=torch.cat((out.pair_features,features),dim=1)
        return out
