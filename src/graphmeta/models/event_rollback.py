"""Reference-guided counterfactual on an archived pair. No tool actions are invoked."""
from copy import copy
import torch
from graphmeta.graph.build import build_graph

def ordered_events(trace):
    return sorted([*trace.messages,*trace.actions,*trace.states],key=lambda e:e.timestamp)

class _CachedFeatures:
    def __init__(self,order):
        self.config=type('Cfg',(),{'legacy_state_hash':True})
        self.text_dim=order[0][0].text_x.shape[1]
        self.vision_dim=order[0][0].vision_x.shape[1]
        self.order=iter(order)

    def encode_event(self,kind,payload):
        g,i=next(self.order)
        if int(g.node_type[i])!=['message','action','state'].index(kind):
            raise ValueError('Graph/trace type mismatch')
        return g.text_x[i],g.vision_x[i],float(g.text_mask[i]),float(g.visual_mask[i])

def rollback_sites(src,fol,source_trace,follow_trace,links,sites):
    """Return a rebuilt graph after a simultaneous substitution. Sites index the original follow-up."""
    reference,follow=ordered_events(source_trace),ordered_events(follow_trace)
    sites=set(sites)
    if len(follow)!=fol.num_nodes or len(reference)!=src.num_nodes or len(links)!=len(follow):
        raise ValueError('Graph/trace length mismatch')
    if any(i<0 or i>=len(follow) for i in sites) or any(i < -1 or i >= len(reference) for i in links):
        raise ValueError('Invalid event index')
    mapped=[v for v in links if v!=-1]
    if len(mapped)!=len(set(mapped)):raise ValueError('Alignment is not one-to-one')
    origin={id(q):(fol,k) for k,q in enumerate(follow)}
    updates={}
    for i in sites:
        target=follow[i]
        match=links[i]
        replacement=None
        if match!=-1:
            replacement=reference[match]
            if type(target)!=type(replacement):raise ValueError('Incompatible event types')
            origin[id(replacement)]=(src,match)
        updates[id(target)]=replacement
    new=copy(follow_trace)
    for key in ('messages','actions','states'):
        items=[updates.get(id(q),q) for q in getattr(follow_trace,key)]
        setattr(new,key,[v for v in items if v is not None])
    order=[origin[id(q)] for q in ordered_events(new)]
    if not order:raise ValueError('Rollback would erase the trace')
    return build_graph(new,_CachedFeatures(order))

def propose(prediction,cut=.5,*,known_edit=False):
    """For controlled traces only. Abstain on missing source events and empty selections."""
    # Evaluation on a known injection bypasses the detection gate only for conditional localization.
    if (not prediction['alarm'] and not known_edit) or prediction['removed']:return []
    return [i for i,s in enumerate(prediction['site_scores']) if s>=cut]

def equal(x,y):
    return all(torch.equal(x[k],y[k]) for k in ['node_type','x','node_time','edge_index','edge_attr','text_x','vision_x','text_mask','visual_mask'])
