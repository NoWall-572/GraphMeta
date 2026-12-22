"""Diagnostic definitions, fixed before scoring. No target fitting or model selection."""
from pathlib import Path
import json, csv, hashlib, sys
if not __debug__: raise RuntimeError("Run without -O")
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/evidence_checks'

PUB=ROOT/'release/huggingface/graphmeta-bench-public/data'
if not PUB.is_dir():
    PUB=ROOT.parent/'graphmeta-bench/data'
D=PUB/'version_transfer'
if (PUB/'evidence_checks').is_dir():OUT=PUB/'evidence_checks'
CK='b9d134a10541a9cb39b414631512f532b5b6038f731cb12e29dcdae6fdffd825'
T=0.12104041501879692
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def tab(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def dump(name,z):
    (OUT/name).write_bytes((json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
def table(name,rs):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
def linefile(name,rs):
    (OUT/name).write_bytes(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rs).encode())
def unique(rs,key):
    ans={key(r):r for r in rs}
    assert len(ans)==len(rs)
    return ans
def order(scores):
    return sorted(range(len(scores)),key=lambda i:(-scores[i],i))
def compare(cases):
    """Top-1 and reciprocal rank. Ties use chronological index. Multi-target hit is any."""
    stats={}
    for name in ['attention','last','first','novel','deletion']:
        ranks=[]
        for r in cases:
            n=len(r['types'])
            a={'attention':r['attention'],'first':list(reversed(range(n))),'last':list(range(n)),
               'novel':r['novel'],'deletion':[r['logit']-x for x in r['minus_logit']]}[name]
            assert len(a)==n
            ranks.append(next(j for j,i in enumerate(order(a),1) if i in r['sites']))
        stats[name]=dict(top1=ranks.count(1),top3=sum(k<=3 for k in ranks),
                         mrr=sum(1/k for k in ranks)/len(ranks))
    stats.update(n=len(cases),tasks=len({r['task'] for r in cases}),
                 chance_hits=sum(len(r['sites'])/len(r['types']) for r in cases))
    return stats
