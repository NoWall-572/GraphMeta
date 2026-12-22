"""Run real three-round MetaGPT workflows against installed loopback models.
Every run has its own workspace. No external generation provider or generated program execution.
"""
import os,sys,json,hashlib,subprocess,time,uuid,urllib.request,asyncio,re
from pathlib import Path
from dataclasses import asdict
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from graphmeta.schema import Trace,TraceMessage,TraceAction,TraceState
from run_metagpt_traces import _terminate_process_tree,_read_log_lines,_build_event_records,_select_log_excerpt,_collect_workspace_artifacts
OUT=ROOT/'data/consistency/local'
FLAGS=['--n-round','3','--no-code-review']
MODELS={'qwen':'qwen3:4b','granite':'granite3.3:2b'}
BASE='http://127.0.0.1:11434'
def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def save(path,z):
    with path.open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2)
def digest(a):
    return hashlib.sha256((a if isinstance(a,bytes) else a.encode())).hexdigest()
def request(path,payload=None):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req=urllib.request.Request(BASE+path,data=None if payload is None else json.dumps(payload).encode(),
        headers={'Content-Type':'application/json'})
    with op.open(req,timeout=450) as response:
        assert response.url==BASE+path
        return json.load(response)
def jobs():
    base=ROOT/'data/version_transfer'
    plan=rows(base/'matched_plan.jsonl')[:12]
    assert list(dict.fromkeys(r['task_id'] for r in plan))==['django__django-11400','grommet__grommet-6239','django__django-11149','django__django-11292']
    test=json.loads((base/'v25/splits.json').read_text(encoding='utf-8-sig'))['splits']['test']['task_ids']
    source={r['mr_task_id']:r for file in ('source_task_manifest','mr_task_manifest')
            for r in rows(ROOT/'data/output'/(file+'.jsonl'))}
    batch=[]
    for item in plan:
        task=source[item['mr_task_id']]
        assert task['source_task_id']==item['task_id'] and item['task_id'] in test
        assert task['mr_type']==item['mr_type'] and digest(task['prompt'])==item['prompt_sha256']
        batch.append(task)
    assert len(batch)==12 and len({x['mr_task_id'] for x in batch})==12
    return batch
def identify(name):
    found=[x for x in request('/api/tags')['models'] if x['name']==name]
    assert len(found)==1 and len(found[0]['digest'])==64
    return found[0]['digest']

def worker(task,backend,folder,mode,stage):
    import ipaddress
    def localonly(event,args):
        if event=='socket.connect' and isinstance(args[1],tuple):
            if not ipaddress.ip_address(args[1][0]).is_loopback:raise RuntimeError('non-loopback route blocked')
    sys.addaudithook(localonly)
    model=MODELS[backend]
    fingerprint=identify(model)
    os.chdir(folder)
    os.environ['METAGPT_PROJECT_ROOT']=str(folder)
    os.environ['NO_PROXY']='localhost,127.0.0.1'
    from metagpt.config2 import Config,config
    from metagpt.configs.llm_config import LLMConfig
    from metagpt.const import METAGPT_ROOT
    assert METAGPT_ROOT.resolve()==folder
    config.llm=LLMConfig(api_type='openai',base_url=BASE+'/v1',api_key='local-only',model=model,temperature=0,max_token=4096)
    config.workspace.path=folder/'workspace'
    config.workspace.path.mkdir(exist_ok=True)
    Config.default=classmethod(lambda cls: config.model_copy(deep=True))
    from metagpt.provider.openai_api import OpenAILLM
    count=0
    cache={}
    if mode!='original':
        prior=(OUT/backend/'schema'/task['mr_task_id']) if mode=='followon' else run_dir(backend,task['mr_task_id'])
        index=json.loads((prior/'result.json').read_text(encoding='utf-8'))
        orig=OUT/backend/'workspaces'/index['attempt']
        cache={i+1:json.loads(p.read_text(encoding='utf-8')) for i,p in enumerate(sorted(orig.glob('turn-*.json')))}
    async def generate(self,messages,stream=False,timeout=None,**kwargs):
        nonlocal count
        count+=1
        x=json.loads(json.dumps(messages,ensure_ascii=False))
        assert self.config.model==model and count<=24
        original_hash=digest(json.dumps(x,sort_keys=True))
        intervention=False
        if mode in ('schema','ranked','followon') and count==stage:
            intervention=True
            # This intervention changes wire format only, never fills any design field.
            assert cache[stage]['prompt_hash']==original_hash
        if mode=='repair' and count==stage:
            intervention=True
            x.append({'role':'user','content':'Check the output contract carefully. Return the complete requested object with the exact required keys, capitalization, field types, delimiters and wrapping tags. Do not omit any field or add commentary. Preserve the task and design requirements.'})
        payload=dict(model=model,messages=x,stream=False,options=dict(seed=42,temperature=0,num_ctx=12288,num_predict=4096))
        if backend=='qwen':payload['think']=False
        if intervention and mode in ('schema','ranked','followon'):
            if 'Program call flow' in str(x) and 'Data structures and interfaces' in str(x):
                from metagpt.actions.design_api_an import NODES
            else:
                from metagpt.actions.write_prd_an import NODES
                assert 'Product Goals' in str(x) and 'User Stories' in str(x)
            keys=[n.key for n in NODES]
            typ={k:{'type':'string'} for k in keys}
            for k in ('File list','Product Goals','User Stories','Competitive Analysis','Requirement Pool'):
                if k in keys:typ[k]={'type':'array','items':{'type':'string'}}
            if 'Requirement Pool' in keys:
                typ['Requirement Pool']['items']={'type':'array','items':{'type':'string'}}
            payload['format']=dict(type='object',properties=typ,required=keys,additionalProperties=False)
        if mode=='replay' or (mode!='original' and count<stage) or (mode=='fresh' and count>stage and count in cache and cache[count]['prompt_hash']==original_hash):
            hit=cache[count]
            assert hit['prompt_hash']==original_hash and hit['digest']==fingerprint
            save(folder/f'turn-{count:03}.json',{**hit,'cached':True})
            return hit['answer']
        start=time.time()
        try:
            r=await asyncio.to_thread(request,'/api/chat',payload)
            assert r['model']==model and r['done'] and r['eval_count']>0 and r.get('prompt_eval_count',0)>0
            wire=r['message']['content']
            content='[CONTENT]\n'+wire+'\n[/CONTENT]' if mode in ('schema','ranked','followon') and intervention else wire
            save(folder/f'turn-{count:03}.json',dict(model=model,digest=fingerprint,turn=count,
                prompt_hash=original_hash,wire_hash=digest(json.dumps(x,sort_keys=True)),input=r['prompt_eval_count'],
                output=r['eval_count'],stop=r.get('done_reason'),started=start,ended=time.time(),
                cached=False,intervention=intervention,raw_hash=digest(wire),answer=content,answer_hash=digest(content)))
            return content
        except Exception as e:
            (folder/'transport-error').write_text(type(e).__name__,encoding='utf8')
            raise
    OpenAILLM.acompletion_text=generate
    from metagpt.software_company import app
    from metagpt.logs import logger
    try:app(args=[*FLAGS,task['prompt']],prog_name='metagpt',standalone_mode=False)
    finally:logger.remove()

def run_dir(backend,ident):
    base=OUT/backend
    orig=base/'original'/ident
    retry=base/'repeat'/ident
    if (retry/'result.json').exists():
        record=json.loads((orig/'result.json').read_text(encoding='utf8'))
        assert record['status']=='infrastructure' and not (orig/'reviewed.json').exists()
        return retry
    return orig

def capture(backend,i,mode='original',stage=0,repeat=False):
    task=jobs()[i]
    ident=task['mr_task_id']
    assert re.fullmatch(r'[\w-]+',ident)
    base=OUT/backend
    dest=base/mode/ident
    if repeat:
        assert mode=='original'
        if (base/'repeat'/ident/'result.json').exists():return capture(backend,i)
        assert capture(backend,i)['status']=='infrastructure'
        dest=base/'repeat'/ident
    elif mode=='original':dest=run_dir(backend,ident)
    if (dest/'result.json').exists():
        prior=json.loads((dest/'result.json').read_text(encoding='utf8'))
        assert prior['prompt_hash']==digest(task['prompt']) and prior['stage']==stage
        if prior['status']=='infrastructure' and prior['code']==0 and prior['artifacts'] and prior['json_valid'] and prior['turns']>0:
            folder=base/'workspaces'/prior['attempt']
            diag=(folder/'run.log').read_text(encoding='utf8',errors='replace')
            errors=[l for l in diag.splitlines() if re.search('GitCommandError|PermissionError|APIConnectionError|ModuleNotFoundError|WinError|ConnectionRefusedError',l)]
            if errors and all('rename_root' in l and 'WARNING' in l and 'Move ' in l for l in errors) and not (folder/'transport-error').exists():
                prior.update(status='completed',adjudication='Only rename_root warnings. Valid JSON and Markdown design, exit code zero. Original record retained.')
                if not (dest/'reviewed.json').exists():save(dest/'reviewed.json',prior)
        return prior
    folder=base/'workspaces'/uuid.uuid4().hex
    folder.mkdir(exist_ok=False,parents=True)
    dest.mkdir(exist_ok=True,parents=True)
    model=MODELS[backend]
    fp=identify(model)
    env={k:v for k,v in os.environ.items() if not re.search(r'API_KEY|API_TOKEN|ACCESS_TOKEN|SECRET|_PROXY|API_BASE',k,re.I)}
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',METAGPT_PROJECT_ROOT=str(folder),NO_PROXY='localhost,127.0.0.1')
    started=time.time()
    with (folder/'run.log').open('wb') as f:
        p=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'worker',backend,str(i),str(folder),mode,str(stage)],
                           cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT)
        try:code=p.wait(timeout=600)
        except subprocess.TimeoutExpired:
            _terminate_process_tree(p)
            p.wait()
            code=124
    ended=time.time()
    lines=[]
    for log in sorted((folder/'logs').glob('*.txt')):
        lines+=_read_log_lines(str(log),since=started,until=ended)
    artifacts=_collect_workspace_artifacts(lines,folder,since=started)
    turns=[json.loads(x.read_text(encoding='utf8')) for x in sorted(folder.glob('turn-*.json'))]
    assert all(z['digest']==fp and z['model']==model for z in turns)
    files=[q for q in (folder/'workspace').rglob('*') if q.is_file() and 'system_design' in q.parts and q.stat().st_size>0]
    good={f.suffix for f in files}>={'.json','.md'}
    valid=False
    for q in files:
        if q.suffix=='.json':
            try:valid|=bool(json.loads(q.read_text(encoding='utf-8-sig')))
            except (ValueError,UnicodeError):pass
    diagnostic=(folder/'run.log').read_text(encoding='utf8',errors='replace')
    fatal='\n'.join(l for l in diagnostic.splitlines() if not ('rename_root' in l and 'WARNING' in l and 'Move ' in l))
    if not turns or (folder/'transport-error').exists() or any(k in fatal for k in
       ['GitCommandError','PermissionError','APIConnectionError','ModuleNotFoundError','WinError','ConnectionRefusedError']):
        status='infrastructure'
    elif code==124:status='timeout'
    elif code:status='failed'
    elif good and valid:status='completed'
    else:status='incomplete'
    if any(z['stop']=='length' for z in turns) and status!='completed':status='truncated'
    events=_build_event_records(lines)
    usage=[{k:v for k,v in z.items() if k!='answer'} for z in turns]
    record=dict(task=task['source_task_id'],condition=task['mr_type'],prompt_hash=digest(task['prompt']),attempt=folder.name,
           backend=backend,model=model,digest=fp,mode=mode,stage=stage,status=status,code=code,artifacts=good,json_valid=valid,
           duration=round(ended-started,3),events=len(events),turns=len(turns),usage=usage,
           files=[{'sha':digest(q.read_bytes()),'suffix':q.suffix,'size':q.stat().st_size} for q in files])
    def serial(z):return json.dumps(z,ensure_ascii=True,indent=2) if z else ''
    meta=dict(mr_type=task['mr_type'],mr_task_id=ident,status=status,returncode=str(code),model=model,run_id=folder.name,
       provider='ollama',extra_args=json.dumps(FLAGS),timeout_seconds='600',started=str(started),ended=str(ended),
       prompt_sha256=record['prompt_hash'],artifacts_json=serial(artifacts),artifact_count=str(len(artifacts)),
       events_json=serial(events),event_count=str(len(events)),log_line_count=str(len(lines)),usage_json=json.dumps(usage))
    trace=Trace(trace_id='metagpt-'+backend+'-'+mode+'-'+ident,platform='metagpt',task_id=task['source_task_id'],
       messages=[TraceMessage('user',task['prompt'],started)],
       actions=[TraceAction('metagpt_cli',{'cmd':' '.join(['metagpt',*FLAGS,task['prompt']])},started)],
       states=[TraceState('state-start',started,'MetaGPT run started'),TraceState('state-events',ended,meta['events_json'] or 'No structured log events parsed.'),
        TraceState('state-artifacts',ended,meta['artifacts_json'] or 'No workspace artifacts captured.'),
        TraceState('state-log-excerpt',ended,'\n'.join(_select_log_excerpt(lines)) or diagnostic),
        TraceState('state-0',ended,diagnostic)],metadata=meta)
    save(folder/'trace.json',asdict(trace))
    save(folder/'result.json',record)
    save(dest/'result.json',record)
    return record

if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(jobs()[int(sys.argv[3])],sys.argv[2],Path(sys.argv[4]),sys.argv[5],int(sys.argv[6]))
    else:
        for i in [int(x) for x in sys.argv[2:]] or range(12):
            r=capture(sys.argv[1],i)
            print(r['backend'],i,r['status'],r['turns'],r['duration'],r['artifacts'],flush=True)
            if r['status']=='infrastructure':raise SystemExit(2)
