"""Build graphs at the review handoff. Keep UI labels, DOM styles, timestamps and remedies out of graph features."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
from io import BytesIO
import hashlib,sys,json,torch
from PIL import Image
from screens import D,read,save,cases,sha,delta
from graphmeta.encoders.multimodal import MultimodalNodeEncoder,NodeEncoderConfig
from graphmeta.graph.build import build_graph
from graphmeta.schema import Trace,TraceMessage,TraceAction,TraceState
from graphmeta.models.ssde import SSDE
sys.path.insert(0,'scripts')
from train_eval import _batch_tuple,_collate

def main(phase):
    assert __debug__ and phase in ('pilot','all')
    plan=read(D/'plan.json')
    assert read(D/'preflight.json')=={'plan':sha(D/'plan.json'),'bundle':sha(D/'app.js')}
    tasks=[t for t in plan['cases'] if phase=='all' or t['phase']=='pilot']
    requests=[json.loads(s) for s in (D/'receipts.jsonl').read_text().splitlines()]
    ids={s['id']:s for s in requests if s.get('id')}
    assert len(ids)==sum(bool(s.get('id')) for s in requests)
    used=set()
    def get(f,role):
        obj=read(f/(role+'.json'))
        row=obj['receipt']
        assert row==ids[row['id']] and row['id'] not in used
        assert row['stage']==role and row['case']==f.relative_to(D).as_posix()
        assert row['status']==200 and row['model']==row['requested']=='xiaomi/mimo-v2.6-pro'
        assert row['provider']=='xiaomi' and row['tier']=='standard' and row['usd']>0
        assert row['total']==row['prompt']+row['completion'] and row['finish']=='stop'
        assert row['image_parts']==int(role=='VisualQA') and obj['answer']
        used.add(row['id'])
        return obj
    cfg=NodeEncoderConfig(mode='pretrained',local_files_only=True,fallback=False,cache_dir=str(D/'embeddings'))
    enc=MultimodalNodeEncoder(cfg)
    graph_dir=D/'study_graphs'
    graph_dir.mkdir(exist_ok=True)
    idx=[]; stats=Counter(); examples=[]
    for c in tasks:
        root=D/'study'/c['id']
        coder=get(root,'Coder')
        lhs=None
        for v in cases(c):
            f=root/v['key']
            result=read(f/'result.json')
            qa=get(f,'VisualQA')
            rev=get(f,'CoderReview')
            png=f/'screen.png'
            assert result['task']==c['task_id'] and result['view']==v
            assert qa['receipt']['png_sha']==sha(png)==result['metrics']['screen_sha']
            assert result['color'] in qa['prompt'] and coder['answer'].upper().startswith(result['color']) and qa['answer'] in rev['prompt']
            with Image.open(png) as img:
                assert img.size==(v['width'],548)
                assert qa['receipt']['pixel_sha']==hashlib.sha256(img.convert('RGB').tobytes()).hexdigest()
            y=int(v['mode']!='normal')
            changed=delta((f/'clean.png').read_bytes(),png.read_bytes())
            assert int(changed>0)==y==result['metrics']['label'] and changed==result['metrics']['changed_pixels']
            assert (f/'dom.json').is_file() and (f/'after.png').is_file()
            post=delta((f/'clean.png').read_bytes(),(f/'after.png').read_bytes())
            assert post==result['post']['remaining_edits']
            assert rev['answer'].upper().startswith(result['action']) and qa['answer'].upper().startswith(result['qa'])
            assert result['action']=='KEEP' and post==changed or result['action']=='RESTORE' and not post
            tid=c['task_id']+'-'+v['key']
            # Event order is fixed. DOM and action controls are for auditing only.
            trace=Trace(tid,'autogen',c['task_id'],messages=[
                TraceMessage('user',coder['prompt'],0.),TraceMessage('coder',coder['answer'],1.),
                TraceMessage('visual_qa',qa['answer'],4.)],
                actions=[TraceAction('browser_render',{'viewport':v['width'],'height':548},2.)],
                states=[TraceState('browser',3.,'Rendered component',str(png),None)])
            g=build_graph(trace,node_encoder=enc)
            assert g.visual_mask.tolist()==[0.,0.,0.,1.,0.] and g.pixel_schema.item()
            assert torch.allclose(g.vision_x[3].norm(),torch.tensor(1.),atol=1e-5)
            assert not g.vision_x[g.visual_mask==0].any()
            stats['screens']+=1
            stats['reviews_correct']+=int((result['qa']=='FAIL')==bool(y))
            stats['after_clean']+=int(not post)
            if not y:stats['clean']+=1
            if y:stats['faults']+=1
            if v['key']=='base':
                lhs=g;src=tid;continue
            meta=dict(task_id=c['task_id'],split=c['split'],source_trace_id=src,followup_trace_id=tid,
                      mr_type='viewport',platform='autogen',path=tid+'.pt',label=y,mode=v['mode'])
            path=graph_dir/meta['path']
            if not path.exists():torch.save(dict(src=lhs,fol=g,**meta),path)
            else:
                archived=torch.load(path,weights_only=False,map_location='cpu')
                for graph,key in [(lhs,'src'),(g,'fol')]:
                    for attr in graph.keys():assert torch.equal(graph[attr],archived[key][attr])
            idx.append(dict(**meta,sha256=sha(path)))
            examples.append((lhs,g,y))
    assert len(used)==len(tasks)*11 and len(idx)==4*len(tasks)
    assert enc.status['vision_backend']==enc.status['text_backend']=='pretrained'
    torch.manual_seed(42)
    model=SSDE(input_dim=lhs.x.size(1),hidden_dim=256,gnn_layers=3,dropout=.1).eval()
    a,b,y=_collate(examples)
    with torch.no_grad():
        out=model(_batch_tuple(a),_batch_tuple(b))
        assert len(out.score)==len(idx) and torch.isfinite(out.score).all()
    # Include the cost of discarded charged attempts for each task.
    bill=[s for s in requests if s['case'].startswith('study/') and any(s['case'].split('/')[1]==t['id'] for t in tasks)]
    assert all(s.get('usd') is not None or s.get('status',500)>=400 for s in bill)
    cost=sum((Decimal(str(s['usd'])) for s in bill if s.get('usd') is not None),Decimal(0))
    summary=dict(phase=phase,tasks=len(tasks),pairs=len(idx),plan=sha(D/'plan.json'),
                screened=dict(stats),used=len(used),requests=len(bill),charged_usd=str(cost),
                estimate_usd=float(cost*len(plan['cases'])/len(tasks)),passed=True,
                usage={k:sum(b.get(k,0) or 0 for b in bill) for k in ['prompt','completion','total','cached','image_parts']},
                encoders=enc.status)
    if phase=='all':
        (graph_dir/'graph_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in idx),encoding='utf8')
    summary['passed']=phase!='pilot' or (1<=sum(read(D/'study'/t['id']/v['key']/'result.json')['qa']=='PASS' for t in tasks for v in cases(t))<stats['screens'] and stats['reviews_correct']>=8)
    save(D/('study_'+phase+'.gate.json'),summary)
    print(summary)
if __name__=='__main__':main(sys.argv[1])
