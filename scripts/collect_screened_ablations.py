"""Collect screened SSDE fits and predictions. Run after rerun_screened_ablations.py."""
import argparse
import json
import re
from pathlib import Path
from rerun_screened_ablations import digest, read, NAMES, SIZES


def collect(v, fits, out):
    out.mkdir(exist_ok=True,parents=True)
    saved={r['path']:r for r in map(json.loads,(v/'predictions.jsonl').read_text(encoding='utf8').splitlines())}
    runs=[]
    decisions=[]
    for scenario in SIZES:
        for name in NAMES:
            base=fits/(scenario+'_'+name)
            meta=read(base.with_suffix('.done.json'))
            for ext in ('json','jsonl','pt','log'):
                assert meta[ext]==digest(base.with_suffix('.'+ext))
            report=read(base.with_suffix('.json'))
            assert report['exclude_synthetic_benign']==(scenario=='without_benign')
            assert report['model']['ssde_ablation']==name
            assert report['model']['feature_mask']=='none' and report['loss']=='bce'
            train_log=base.with_suffix('.log').read_text(encoding='utf8')
            epochs=[s for s in train_log.splitlines() if s.startswith('Epoch ')]
            assert len(epochs)==8
            snapshots=[]
            for s in epochs:
                metrics={k:float(vv) for k,vv in re.findall(r'([a-z_0-9]+)=(-?\d+\.\d+)',s)}
                snapshots.append(metrics)
            subset=[]
            for line in base.with_suffix('.jsonl').read_text(encoding='utf8').splitlines():
                r=json.loads(line)
                ref=saved[r['path']]
                assert all(r[k]==ref[k] for k in ['task_id','label','split','synthetic_anomaly','synthetic_benign'])
                if r['split']=='train':
                    continue
                record=dict(scenario=scenario,variant=name,path=r['path'],split=r['split'],
                            label=r['label'],score=r['probability'],prediction=r['prediction'])
                decisions.append(record)
                if r['split']=='test':
                    subset.append(record)
            source={}
            for k in ('recorded','injected','benign'):
                def origin(r):
                    a=saved[r['path']]
                    return 'injected' if a['synthetic_anomaly'] else 'benign' if a['synthetic_benign'] else 'recorded'
                part=[r for r in subset if origin(r)==k]
                source[k]={key:sum((r['label'],r['prediction'])==pair for r in part)
                           for key,pair in zip(('tp','tn','fp','fn'),((1,1),(0,0),(0,1),(1,0)))}
            runs.append(dict(scenario=scenario,variant=name,threshold=report['best_threshold'],
                             test=report['test'],validation_ba=report['best_val_balanced_accuracy'],
                             sizes=report['split_sizes'],checkpoint_sha256=meta['pt'],training_log=snapshots,
                             sources=source,trainer_sha256=meta['trainer'],config_sha256=meta['config']))
    report=dict(seed=42,epochs=8,batch_size=4,loss='bce',split_sha256=digest(v/'splits.json'),
                manifest_sha256=digest(v/'graphs/graph_manifest.jsonl'),runs=runs)
    (out/'ablations.json').write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
    with (out/'ablation_scores.jsonl').open('w',encoding='utf8',newline='\n') as f:
        for r in decisions:
            f.write(json.dumps(r,allow_nan=False)+'\n')
    print(len(runs),'fits and',len(decisions),'validation and test scores')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('v25','fits','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    collect(args.v25,args.fits,args.out)
