"""Score one trusted pair listed in the v25 manifest. Index order follows the released test list."""
import argparse,json
from train import OUT,D,sha,load_aligned,rows,torch
from graphmeta.models.event_rollback import propose
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=int,default=0,choices=range(383),metavar='0..382')
    args=p.parse_args()
    torch.set_num_threads(1)
    cases=[r for r in rows(D/'v25/predictions.jsonl') if r['split']=='test']
    row=cases[args.index]
    path=D/'v25/graphs'/row['path']
    assert path.resolve().is_relative_to((D/'v25/graphs').resolve())
    assert sha(path)+'  v25/graphs/'+row['path'] in (D/'SHA256SUMS').read_text().splitlines()
    pair=torch.load(path,map_location='cpu',weights_only=False)
    net=load_aligned(D/'v25/ssde.pt',OUT/'aligned.pt')
    a=net.predict(pair['src'],pair['fol'])
    print(json.dumps(dict(task=row['task_id'],threshold=net.threshold,**a,
       self_pair=net.predict(pair['src'],pair['src'].clone())['probability'],
       candidate_sites_for_controlled_replay_only=propose(a) if a['alarm'] else []),indent=2))
if __name__=='__main__':main()
