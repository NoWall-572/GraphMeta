from pathlib import Path
import torch,json,collections as c,sys
p=Path("data/version_transfer/v25/graphs")
types=c.Counter();sz=c.Counter();same=c.Counter()
for l in (p/'graph_manifest.jsonl').read_text().splitlines():
 r=json.loads(l); z=torch.load(p/r['path'],map_location='cpu',weights_only=False)
 assert all(z[k]==v for k,v in r.items())
 a,b=z['src'],z['fol']
 for x in (a,b):assert x.x.size(1)==245 and x.text_x.size(1)==x.vision_x.size(1)==128
 s='injection' if r['synthetic_anomaly'] else 'benign' if r['synthetic_benign'] else 'observed'
 if all(torch.equal(a[k],b[k]) for k in a.keys()):same[s,r['mr_type']]+=1
 sz[s,a.x.size(0),b.x.size(0)]+=1;types[s]+=1
print(types,sz.most_common(15),same)
print('tensor keys',list(z.keys()),a)
Path(sys.argv[1]).write_text(json.dumps(dict(checked=sum(types.values()),by_origin=types,identical_tensors=sum(same.values()),shapes=[list(k)+[v] for k,v in sorted(sz.items())]),indent=2),encoding='utf8')

