"""Train the reference control using the original unmodified SSDE optimizer and split."""
import sys,os,json
from pathlib import Path
from dataclasses import replace
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'src'),str(root/'scripts'),str(root/'experiments/evidence_checks')]
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from protocol import D,sha
import train_eval
from graphmeta.io.graph_dataset import load_graph_pairs
def only_follow(directory):
    # No reference tensor reaches the model in any partition. Both slots carry the same follow-up.
    return [replace(r,src=r.fol,source_trace_id=None) for r in load_graph_pairs(directory)]
def run(which,out):
    assert which in ('paired','follow')
    v=D/'v25'
    assert sha(v/'splits.json')=='8713eab5f6f0abba7131d5a47afc6a663586fc2bdeb69cef7e4fc58a54cade57'
    assert sha(v/'graphs/graph_manifest.jsonl')=='3eb949d8428a65320fe1b168f95eb7d7a1e81f717262a519f714872ed274210c'
    out.mkdir(parents=True,exist_ok=True)
    dest=out/which
    if dest.with_suffix('.pt').exists():raise FileExistsError('Choose a fresh directory')
    train_eval.load_graph_pairs=only_follow if which=='follow' else load_graph_pairs
    sys.argv=['train_eval.py','--config',str(root/'experiments/version_transfer/offline.yaml'),
              '--graphs-dir',str(v/'graphs'),'--split-file',str(v/'splits.json'),'--loss','bce','--epochs','8',
              '--ssde-ablation','full','--output-json',str(dest.with_suffix('.json')),
              '--output-model',str(dest.with_suffix('.pt')),'--output-predictions-jsonl',str(dest.with_suffix('.jsonl'))]
    train_eval.main()
    f=dest.with_suffix('.json')
    z=json.loads(f.read_text())
    z.update(graphs_dir='v25/graphs',split_file='v25/splits.json',input_mode=which)
    f.write_text(json.dumps(z,indent=2),encoding='utf8')
if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
