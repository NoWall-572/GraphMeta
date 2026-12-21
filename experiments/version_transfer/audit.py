"""Check historical provenance and saved labels. No training, graph construction or inference."""
import csv, hashlib,json,datetime as dt,collections as co,itertools as it,sys,re
from pathlib import Path
D=Path("data"); V=D/'version_transfer/v25'
O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True)
def read(f):
 with open(f,encoding='utf-8-sig') as fp:
  for l in fp:
   if l.strip():yield json.loads(l)
def write(file,arr):
 with (O/file).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(arr[0]));w.writeheader();w.writerows(arr)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for p,h in json.load(open(V.parent/'input_hashes.json')).items():assert sha(p)==h
el=list(csv.DictReader(open(V/'eligibility.csv',encoding='utf-8-sig')))
a={int(r['followup_line']):r for r in el if r['status']=='include'}
refs={int(r['source_line']) for r in a.values()}
idx=set(a)|refs
old={r['followup_trace_id']:r for r in read(D/'graphs/graph_manifest.jsonl') if not r['synthetic_anomaly'] and not r['synthetic_benign'] and r['platform']=='metagpt'}
assert len(old)==len(el)==1263
for r in el:
 z=old[r['followup_id']]
 assert z['label']==int(r['original_label']) and z['source_trace_id']==r['source_id']
tasks={r['mr_task_id']:r for file in ['source_task_manifest','mr_task_manifest'] for r in read(D/'output'/(file+'.jsonl'))}
split={t:s for s,part in json.load(open(V/'splits.json'))['splits'].items() for t in part['task_ids']}
tr={}; shared=co.defaultdict(list); times=[]; counts=co.Counter();slots=[]; prompt={}; before=co.Counter()
for i,t in enumerate(read(D/'traces/metagpt/metagpt_traces.jsonl'),1):
 if i not in idx:continue
 m=t['metadata'];ss=t['states'];tid=t['trace_id'];task=t['task_id'];part=split[task]
 st,en=ss[0]['timestamp'],ss[-1]['timestamp']
 slots.append((st,en,i));events=json.loads(m['events_json'])
 o=tasks[m['mr_task_id']]
 assert o['prompt']==t['messages'][0]['content'] and o['source_task_id']==task and o['mr_type']==m['mr_type']
 assert json.loads(m['extra_args'])==['--n-round','3','--no-code-review']
 prompt[tid]=hashlib.sha256(o['prompt'].encode()).hexdigest()
 marker=any('Model mimo-v2.5-pro not found in TOKEN_COSTS' in str(s.get('stdout')) for s in ss)
 assert marker
 first=0;early=[];late=0
 for e in events:
  if not e.get('timestamp') or e['kind']=='truncated':continue
  tm=dt.datetime.fromisoformat(e['timestamp']).replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
  shared[(e['timestamp'],e['message'])].append((i,task,part))
  if tm < int(st*1000)/1000:
   early.append(e['kind']);first=max(first,st-tm);counts[e['function']]+=1
  if tm>en:late+=1
 artifacts=json.loads(m['artifacts_json'] or '[]')
 design={Path(d['path']).suffix for d in artifacts if d.get('exists') and int(d['size'])>0 and 'system_design' in Path(d['path']).parts}>={'.md','.json'}
 code=int(m['returncode'])
 assert (code,m['status']) in [(124,'timeout'),(1,'failed'),(0,'completed')]
 assert code or design
 assert int(code!=0)==(int(a[i]['original_label']) if i in a else 0)
 assert (i in refs)==(m['mr_type']=='mr0_identity')
 assert not any(x.get('screenshot_path') for x in ss)
 tr[tid]=dict(trace_id=tid,task_id=task,split=part,mr=m['mr_type'],raw_line=i,status=m['status'],returncode=code,design_pair=int(design),model_log=int(marker),prompt_sha256=prompt[tid],pre_start_events=len(early),max_lead_ms=round(first*1000,2),post_end_events=late,shared_split_events=0,elapsed_s=round(en-st,3),retry_events=sum(e['kind']=='llm_retry' for e in events))
assert len(tr)==1101 and len(refs)==151 and len(a)==950
lookup={r['raw_line']:r for r in tr.values()}
slots.sort()
assert all(x[1]<=y[0] for x,y in zip(slots,slots[1:]))
cross=[]
for (stamp,message),group in shared.items():
 if len({s for i,t,s in group})>1:
  cross.append([i for i,t,s in group])
  for i,t,s in group:lookup[i]['shared_split_events']+=1
write('trace_audit.csv',list(tr.values()))
obs={r['followup_id']:r for r in a.values()}
pred={r['path']:r for r in read(V/'predictions.jsonl')}
groups=co.Counter();tbl=[];rep=co.Counter()
for r in read(V/'graphs/graph_manifest.jsonl'):
 s=tr[r['source_trace_id']];b=r['followup_trace_id'];t=r['task_id']; part=r['split']
 assert s['task_id']==t and s['mr']=='mr0_identity' and s['trace_id']!=b and s['split']==part==split[t]
 assert (V/'graphs'/r['path']).is_file()
 assert not (r['synthetic_benign'] and r['synthetic_anomaly'])
 f=tr.get(b)
 if f:
  q=obs[b]
  assert f['task_id']==t and f['mr']==r['mr_type'] and f['raw_line']==int(q['followup_line']) and s['raw_line']==int(q['source_line'])
  assert not (r['synthetic_benign'] or r['synthetic_anomaly'])
  target=int(f['returncode']!=0)
  category='runtime' if target else 'completed'
  rep[r['mr_type'],s['prompt_sha256']==f['prompt_sha256']]+=1
 else:
  assert r['base_trace_id']==s['trace_id'] and r['base_mr_type']=='mr0_identity'
  assert r['synthetic_benign'] or r['synthetic_anomaly']
  target=int(r['synthetic_anomaly']);category='injection' if target else 'benign'
  assert r['mr_type'].startswith('anomaly_' if target else 'benign_')
 p=pred.pop(r['path'])
 assert all(p[k]==r[k] for k in ['label','mr_type','task_id','synthetic_anomaly','synthetic_benign','split'])
 assert r['label']==target and int(p['probability']>=p['threshold'])==p['prediction']
 groups[part,category]+=1
 tbl.append(dict(path=r['path'],category=category,split=part,label=target,reference_line=s['raw_line'],followup_line=f['raw_line'] if f else '',early_event_flag=int(bool(s['pre_start_events'] or (f and f['pre_start_events']))),shared_split_flag=int(bool(s['shared_split_events'] or (f and f['shared_split_events'])))))
assert not pred and len(tbl)==2762 and len(obs)==groups['train','completed']+groups['val','completed']+groups['test','completed']+16
write('pair_audit.csv',tbl)
summary=dict(traces=len(tr),pairs=len(tbl),retained_tasks=len(split),runtime_status=co.Counter(x['status'] for x in tr.values()),early_traces=sum(bool(x['pre_start_events']) for x in tr.values()),early_events=sum(counts.values()),max_lead_ms=max(x['max_lead_ms'] for x in tr.values()),late_events=sum(x['post_end_events'] for x in tr.values()),cross_split_event_keys=len(cross),cross_split_traces=sum(bool(x['shared_split_events']) for x in tr.values()),cross_split_pairs=sum(t['shared_split_flag'] for t in tbl),affected_test_pairs=sum(t['shared_split_flag'] and t['split']=='test' for t in tbl),affected_test_observed=sum(t['shared_split_flag'] and t['split']=='test' and t['category'] in ['completed','runtime'] for t in tbl),same_prompt_pairs=co.Counter({mr:n for (mr,k),n in rep.items() if k}),label_mismatches=0)
print(summary,counts,groups,rep)
print('test cases',[x for x in tr.values() if x['returncode'] and x['split']=='test'])
print('early pairs',co.Counter((t['split'],t['category']) for t in tbl if t['early_event_flag']))
print('cross examples',cross[:4])
(O/'audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')

