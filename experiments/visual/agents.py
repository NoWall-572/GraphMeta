"""Metered AutoGen study. Never execute model code or substitute fixture responses."""
import asyncio,io,json,sys,hashlib,base64,time,re,os
from pathlib import Path
from decimal import Decimal
from PIL import Image as PIL
import httpx
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import MultiModalMessage
from autogen_core import Image
from autogen_ext.models.openai import OpenAIChatCompletionClient
ROUTED_MODEL="xiaomi/mimo-v2.6-pro"
def profile(kind):
    if kind!='infron' or not os.environ.get('INFRON_API_KEY'):
        raise RuntimeError('Missing INFRON_API_KEY for metered collection')
    return 'https://llm.onerouter.pro/v1',os.environ['INFRON_API_KEY']
def route_options(stream):
    return dict(provider=dict(only=['xiaomi'],allow_fallbacks=False,service_tier='standard'),usage=dict(include=True))
from screens import D,save,read,sha,Screen,cases

BUDGET=Decimal("1.00")
LEDGER=D/'receipts.jsonl'
def digest(b):return hashlib.sha256(b).hexdigest()
def log(row):
    with LEDGER.open("a",encoding="utf8") as f:
        f.write(json.dumps(row,ensure_ascii=True)+"\n")
        f.flush()
        os.fsync(f.fileno())
def rows():
    return [json.loads(s) for s in LEDGER.read_text().splitlines() if s] if LEDGER.exists() else []
def spent():
    return sum((Decimal(str(x["usd"])) for x in rows() if x.get("usd") is not None),Decimal("0"))
def pixels(p):
    return digest(p.convert('RGB').tobytes())
def image_from_payload(body):
    return [v['image_url']['url'] for m in body['messages'] if isinstance(m['content'],list)
            for v in m['content'] if v.get('type')=='image_url']
class Call:
    def __init__(self,role,folder,img):
        self.role,self.folder,self.img=role,folder,img
        self.info={"stage":role,"case":folder.relative_to(D).as_posix(),"start":time.time()}
        self.sent=False
    async def req(self,request):
        if self.sent or request.url.host!='llm.onerouter.pro' or request.url.path!='/v1/chat/completions':
            raise RuntimeError('Request endpoint or duplicate')
        body=json.loads(request.content)
        if body['model']!=ROUTED_MODEL or body.get('stream') or body.get('provider')!=route_options(False)['provider']:
            raise RuntimeError('Routing mismatch')
        images=image_from_payload(body)
        if len(images)!=int(bool(self.img)):raise RuntimeError('Unexpected image count')
        if self.img:
            raw=base64.b64decode(images[0].split(',',1)[1],validate=True)
            with PIL.open(io.BytesIO(raw)) as p,PIL.open(self.img) as src:
                assert p.size==src.size and pixels(p)==pixels(src)
                self.info.update(pixel_sha=pixels(p),size=list(p.size),png_sha=sha(self.img))
        self.info.update(image_parts=len(images),request_sha=digest(request.content),requested=body['model'])
        self.sent=True
    async def res(self,response):
        raw=await response.aread()
        self.info.update(status=response.status_code,stop=time.time())
        try: x=json.loads(raw)
        except Exception:x={}
        if response.status_code!=200 or 'error' in x:
            self.info['error_code']=str((x.get('error') or {}).get('code','request_failed'))[:50]
            log(self.info)
            raise RuntimeError('Gateway rejected request '+str(response.status_code))
        usage=x.get("usage") or {}
        cost=x.get('cost',usage.get('cost'))
        if cost is None:cost=usage.get('cost')
        self.info.update(id=x.get('id'),model=x.get('model'),provider=x.get('provider'),tier=x.get('service_tier'),
            prompt=usage.get('prompt_tokens'),completion=usage.get('completion_tokens'),total=usage.get('total_tokens'),
            cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',0),usd=cost,
            finish=x['choices'][0].get('finish_reason'))
        log(self.info)
        if not (self.info['id'] and self.info['provider']=='xiaomi' and self.info['tier']=='standard'
                and self.info['model']==ROUTED_MODEL and self.info['total']==self.info['prompt']+self.info['completion']
                and self.info['completion']>0 and cost is not None and 0<Decimal(str(cost))<Decimal('0.02')):
            raise RuntimeError("Receipt verification failed")
    async def run(self,task,system):
        for turn in range(2):
            try:
                return await self.attempt(task,system)
            except Exception:
                if turn or (self.info.get('finish')!='length' and self.info.get('status',0) not in (429,502,503,504)):
                    raise
                await asyncio.sleep(3)
                self.__init__(self.role,self.folder,self.img)
    async def attempt(self,task,system):
        path=self.folder/(self.role+'.json')
        key=digest((task+system+(sha(self.img) if self.img else '')).encode())
        if path.exists():
            old=read(path)
            assert old['input_hash']==key
            return old['answer']
        if spent()+Decimal('0.08')>BUDGET or len(rows())>=225:
            raise RuntimeError('Budget guard')
        url,secret=profile('infron')
        async with httpx.AsyncClient(trust_env=False,event_hooks={'request':[self.req],'response':[self.res]},timeout=90) as client:
            model=OpenAIChatCompletionClient(model=ROUTED_MODEL,api_key=secret,base_url=url,
                model_info={'vision':True,'function_calling':False,'json_output':False,'family':'unknown','structured_output':False},
                http_client=client,max_retries=0,temperature=0.0,max_tokens=1250,timeout=90,
                extra_body={**route_options(False),'thinking':{'type':'disabled'}})
            agent=AssistantAgent(self.role,model_client=model,system_message=system)
            inp=MultiModalMessage(content=[task,Image.from_file(self.img)],source='user') if self.img else task
            result=await agent.run(task=inp)
            answer=result.messages[-1].content.strip()
            await model.close()
        if not answer or not self.sent or self.info.get('finish')!='stop':
            raise RuntimeError("Incomplete agent output")
        save(path,dict(input_hash=key,prompt=task,system=system,answer=answer,receipt=self.info))
        return answer

def verdict(reply,choices):
    words=re.findall('[A-Z]+',reply.upper())
    if not words or words[0] not in choices:raise ValueError('Unexpected action prefix')
    return words[0]

async def run_case(screen,c):
    root=D/'study'/c['id']
    root.mkdir(parents=True,exist_ok=True)
    plan=await Call('Coder',root,None).run(
        'Component review for '+c['title']+'. Target: '+c['target']+
        '. Set a single app accent color, BLUE or GREEN, for this component.',
        'You are a UI developer setting an application theme. Output exactly one token, BLUE or GREEN.')
    color=verdict(plan,{'BLUE','GREEN'})
    for view in cases(c):
        f=root/view['key']
        f.mkdir(exist_ok=True)
        if (f/'result.json').exists():continue
        await screen.open(c,view,color)
        metrics=await screen.capture(f,view)
        question='Check the central panel for '+c['target']+'. Developer selected accent: '+color+(
          ' Is the target visible and complete? First word PASS or FAIL. Give visible evidence in under 20 words.')
        qa=await Call('VisualQA',f,f/'screen.png').run(question,
          'Report PASS if the specified visible UI target is present and not cut off. FAIL only if the target is missing or visibly cut off. Ignore all other criteria, design quality, contrast, responsive behavior and dimensions. The blue or green card header is not the target. Give PASS or FAIL as the first word.')
        status=verdict(qa,{'PASS','FAIL'})
        fix=await Call('CoderReview',f,None).run('Component: '+c['target']+'. Plan: '+plan+'. Visual QA reports: '+qa+
           ' Choose RESTORE to reset clipping and opacity if the component is obscured or missing, otherwise KEEP.',
           'You are the original developer. RESTORE only on evidence of missing or cut off content. Otherwise KEEP. First word RESTORE or KEEP.')
        action=verdict(fix,{'RESTORE','KEEP'})
        post=await screen.apply(f,action)
        save(f/'result.json',dict(task=c['task_id'],view=view,color=color,metrics=metrics,qa=status,action=action,post=post))
        print(c['id'],view['key'],status,action,'USD',spent(),flush=True)

async def main():
    if not __debug__:raise ValueError('Requires validation')
    phase=sys.argv[1]
    plan=read(D/'plan.json')
    if phase=='batch':
        gate=read(D/'study_pilot.gate.json')
        assert gate['plan']==sha(D/'plan.json') and gate['passed'] and gate['estimate_usd']<float(BUDGET)
    elif phase!='pilot':raise ValueError('pilot or batch')
    assert read(D/'preflight.json')==dict(plan=sha(D/'plan.json'),bundle=sha(D/'app.js'))
    jobs=[c for c in plan['cases'] if c['phase']==phase]
    async def worker(c):
        async with Screen() as screen:await run_case(screen,c)
    width=2 if phase=='pilot' else 3
    for i in range(0,len(jobs),width):
        results=await asyncio.gather(*(worker(c) for c in jobs[i:i+width]),return_exceptions=True)
        for r in results:
            if isinstance(r,Exception):raise r
    print('COMPLETE',phase,len(rows()),spent())
if __name__=='__main__':
    try:asyncio.run(main())
    except Exception as ex:
        import traceback
        print('STOP',type(ex).__name__,[(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(ex.__traceback__)[-6:]])
        if type(ex) in (ValueError,RuntimeError,AssertionError,KeyError,TypeError) and 'sk-' not in str(ex):
            print(str(ex)[:180])
        sys.exit(1)
