"""Score a pair of raw browser frames with a locally fitted model. No label or DOM input."""
from pathlib import Path
import argparse,json,sys
import torch
from PIL import Image
from graphmeta.schema import Trace,TraceMessage,TraceAction,TraceState
from graphmeta.graph.build import build_graph
from graphmeta.encoders.multimodal import MultimodalNodeEncoder,NodeEncoderConfig
from graphmeta.models.local_ssde import LocalSSDE,describe_frame
from train_eval import _collate
from fit_views import packed
from prepare_views import S,O,D,get

def make_graph(folder,encoder,timing):
    img=folder/'screen.png'
    with Image.open(img) as im:w,h=im.size
    c=get(folder.parent/'Coder.json')
    messages=[TraceMessage('user',c['prompt'],0.),TraceMessage('coder',c['answer'],1.)]
    if timing=='after':
        messages.append(TraceMessage('visual_qa',get(folder/'VisualQA.json')['answer'],4.))
    trace=Trace('render','autogen','browser',messages=messages,
            actions=[TraceAction('browser_render',{'viewport':w,'height':h},2.)],
            states=[TraceState('browser',3.,'Rendered component',str(img),None)])
    graph=build_graph(trace,node_encoder=encoder)
    if int(graph.visual_mask.sum())!=1:raise ValueError('Missing visual frame')
    graph.spatial_detail=describe_frame(img)
    return graph
def score(source,follow,timing,encoder):
    a=make_graph(source,encoder,timing);b=make_graph(follow,encoder,timing)
    net=LocalSSDE(input_dim=a.x.size(1),hidden_dim=256,gnn_layers=3,dropout=.1)
    path=S/'work/weights'/('local_'+timing+'.pt')
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    net.eval()
    threshold=get(O/'runs'/('primary_'+timing+'_local_42.json'))['threshold']
    ref,fol,_=_collate([(a,b,0)])
    with torch.no_grad():
        result=net(packed(ref),packed(fol))
        value=torch.sigmoid(result.score).item()
        detail=float(result.pair_features[0,-8:]@net.detail_weight)
    return dict(timing=timing,score=value,threshold=threshold,alarm=value>=threshold,local_logit=detail)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('follow',type=Path)
    ap.add_argument('--time',choices=['before','after'],default='before')
    a=ap.parse_args()
    enc=MultimodalNodeEncoder(NodeEncoderConfig(mode='pretrained',cache_dir=str(S/'work/cache'),local_files_only=True,fallback=False))
    print(json.dumps(score(a.source,a.follow,a.time,enc),indent=2))
