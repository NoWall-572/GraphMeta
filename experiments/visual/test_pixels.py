"""Offline tests. Only test images are generated here, never study inputs."""
from pathlib import Path
import tempfile, sys
from PIL import Image
import torch
from graphmeta.encoders.multimodal import MultimodalNodeEncoder,NodeEncoderConfig
from graphmeta.graph.build import build_graph
from graphmeta.schema import Trace, TraceState
from graphmeta.models.ssde import SSDE
from torch_geometric.data import Batch
sys.path.insert(0,'scripts')
from train_eval import _batch_tuple
def test():
 with tempfile.TemporaryDirectory() as d:
    cfg=NodeEncoderConfig(mode='pretrained',cache_dir=d,fallback=False)
    enc=MultimodalNodeEncoder(cfg)
    pic=Path(d)/'frame.png'
    def graph(path,text='a screenshot of a browser button'):
        return build_graph(Trace('check','autogen','unit',states=[TraceState('view',1.,text,path)]),enc)
    no=graph(None)
    assert not no.visual_mask.any() and not no.vision_x.any()
    pic.write_bytes(b'broken')
    for p in [pic,Path(d)/'missing.png']:
        try:graph(str(p))
        except RuntimeError:pass
        else:raise AssertionError('invalid image accepted')
    cfg.fallback=True
    assert not graph(str(pic)).visual_mask.any()
    cfg.fallback=False
    Image.new('RGB',(80,100),'red').save(pic)
    a=graph(str(pic),'ok')
    Image.new('RGB',(80,100),'blue').save(pic)
    b=graph(str(pic),'ok')
    assert a.visual_mask.sum()==b.visual_mask.sum()==1 and not torch.equal(a.vision_x,b.vision_x)
    assert torch.equal(a.text_x,b.text_x) and torch.equal(a.x,b.x)
    assert torch.equal(b.vision_x,graph(str(pic),'changed').vision_x)
    tup=_batch_tuple(Batch.from_data_list([no,a]))
    assert len(tup)==10
    model=SSDE(input_dim=no.x.size(1),hidden_dim=256,gnn_layers=3,dropout=0.1).eval()
    z=model._unpack(tup)
    h,_,v=model._fuse_modalities(z)
    assert not v[0].any() and v[1].any()
    z.vision_x[0].fill_(9)
    assert torch.equal(h,model._fuse_modalities(z)[0])
    model.use_visual=False
    assert not model._fuse_modalities(z)[2].any()
    print('PASS pixel presence, keyword, corruption, rename-independent content, cache invalidation, masked gate and ablation',enc.status)
if __name__=='__main__':test()
