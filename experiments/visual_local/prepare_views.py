"""Prepare two decision times without rerunning any agent. Run from the code root."""
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict,Counter
import json,hashlib,itertools,sys
import torch
from graphmeta.graph.build import build_graph
from graphmeta.schema import Trace,TraceMessage,TraceAction,TraceState
from graphmeta.encoders.multimodal import MultimodalNodeEncoder
from graphmeta.models.local_ssde import describe_frame,comparison

D=Path('data/visual_v1')
S=Path('data/visual_local')
O=S/'out'
P=Path(__file__).resolve().parent
def get(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def task_order(task):return hashlib.sha256(('visual-v2|'+task).encode()).hexdigest()
def tensor_digest(a,b):
    h=hashlib.sha256()
    for g in (a,b):
        for k in sorted(g.keys()):
            v=g[k]
            h.update((k+str(v.shape)+str(v.dtype)).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()

class Replay:
    """Node encoder is event-local. Reuse each stored node's UniXcoder/CLIP output only."""
    config=SimpleNamespace(legacy_state_hash=False)
    text_payload=staticmethod(MultimodalNodeEncoder.text_payload)
    text_dim=vision_dim=128
    def __init__(self,existing):self.i=0;self.existing=existing
    def encode_event(self,kind,payload):
        g,i=self.existing,self.i
        self.i+=1
        assert int(g.node_type[i])=={'message':0,'action':1,'state':2}[kind]
        return g.text_x[i].clone(),g.vision_x[i].clone(),float(g.text_mask[i]),float(g.visual_mask[i])

def strip(g):
    g=g.clone()
    g.vision_x.zero_()
    g.visual_mask.zero_()
    return g

def prepare():
    if not __debug__:raise RuntimeError('Checks disabled')
    torch.set_num_threads(1)
    graph_dir=D/'study_graphs'
    manifest=[json.loads(l) for l in (graph_dir/'graph_manifest.jsonl').read_text().splitlines()]
    assert len(manifest)==60
    groups={r['task_id']:r['split'] for r in manifest}
    assert Counter(groups.values())=={'train':10,'val':2,'test':3}
    order=sorted(groups,key=task_order)
    splits={'primary':groups}
    for k in range(5):
        splits['fold'+str(k)]={t:('test' if i//3==k else 'val' if i//3==(k+1)%5 else 'train') for i,t in enumerate(order)}
    data={};inputs={};views={};samples=[]; matched=defaultdict(list)
    def replay(tid,task,g):
        key=tid.split('-')[-1]
        root=D/'study'/task.split('-')[-1]
        if tid in views:
            assert tensor_digest(g,g)==views[tid]['frozen']
            return
        coder=get(root/'Coder.json');f=root/key;qa=get(f/'VisualQA.json')
        png=f/'screen.png'
        assert sha(png)==qa['receipt']['png_sha']
        w,h=qa['receipt']['size']
        # The two labels at a width must have identical pre-review nonimage evidence.
        trace=Trace(tid,'autogen',task,messages=[TraceMessage('user',coder['prompt'],0.),TraceMessage('coder',coder['answer'],1.)],
                    actions=[TraceAction('browser_render',{'viewport':w,'height':h},2.)],
                    states=[TraceState('browser',3.,'Rendered component',str(png),None)])
        before=build_graph(trace,node_encoder=Replay(g))
        trace.messages.append(TraceMessage('visual_qa',qa['answer'],4.))
        after=build_graph(trace,node_encoder=Replay(g))
        assert sorted(g.keys())==sorted(after.keys()) and all(torch.equal(after[k],g[k]) for k in g.keys())
        assert before.num_nodes==4 and after.num_nodes==5
        assert before.visual_mask.tolist()==[0.,0.,0.,1.] and after.visual_mask.tolist()==[0.,0.,0.,1.,0.]
        detail=describe_frame(png)
        views[tid]={'before':before,'after':after,'detail':detail,'width':w,'frozen':tensor_digest(g,g)}
        inputs[tid]={'screen_sha':sha(png),'width':w,'height':h,'review':qa['answer'].split()[0].rstrip('.').upper()}
    for r in sorted(manifest,key=lambda m:m['path']):
        path=graph_dir/r['path']
        assert sha(path)==r['sha256']
        x=torch.load(path,map_location='cpu',weights_only=False)
        tid,sid,task=r['followup_trace_id'],r['source_trace_id'],r['task_id']
        assert (r['label'],task,r['split'])==(x['label'],x['task_id'],groups[task])
        replay(sid,task,x['src']);replay(tid,task,x['fol'])
        ref,fol=views[sid],views[tid]
        z=comparison(ref['detail'],fol['detail'])[0]
        clip=1.-torch.dot(ref['before'].vision_x[3],fol['before'].vision_x[3]).item()
        item=dict(id=tid,source=sid,task=task,label=r['label'],width=fol['width'],effect=r['mode'],
                  nonvisual=tensor_digest(strip(ref['before']),strip(fol['before'])),
                  clip_distance=clip,detail=z.tolist())
        samples.append(item);matched[(task,fol['width'])].append(item)
    for pair in matched.values():
        assert len(pair)==2 and {r['label'] for r in pair}=={0,1}
        assert len({r['nonvisual'] for r in pair})==1
    assert len(inputs)==75 and len(matched)==30
    (S/'work').mkdir(parents=True,exist_ok=True)
    save(O/'design.json',dict(protocol=sha(P/'protocol.md'),manifest=sha(graph_dir/'graph_manifest.jsonl'),
                              splits=splits,frames=inputs,samples=samples))
    torch.save(views,S/'work/views.pt')
    print('PASS',len(views),'five-node replays and four-node rebuilds.',len(matched),'matched pairs with identical non-image inputs.')
if __name__=='__main__':prepare()
