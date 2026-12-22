"""Bounded Grommet component renderings, no remote resources. No agent-generated JS."""
import json,hashlib,random,sys,asyncio
from pathlib import Path
from playwright.async_api import async_playwright
from PIL import Image,ImageChops
from io import BytesIO
D=Path('data/visual_v1')
HERE=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def cases(c):
    result=[dict(key='base',width=820,mode='normal')]
    pairs=[(width,mode) for width,defect in [(620,'occluded'),(960,'clipped')] for mode in ('normal',defect)]
    random.Random(42+int(c['id'])).shuffle(pairs)
    return result+[dict(key=f'v{i}',width=w,mode=m) for i,(w,m) in enumerate(pairs)]
def delta(a,b):
    x,y=[Image.open(BytesIO(z)).convert('RGB') for z in (a,b)]
    hist=ImageChops.difference(x,y).convert('L').histogram()
    return sum(hist[12:])
class Screen:
    async def __aenter__(self):
        self.pw=await async_playwright().start()
        self.browser=await self.pw.chromium.launch(headless=True)
        self.page=None
        return self
    async def __aexit__(self,*a):
        await self.browser.close()
        await self.pw.stop()
    async def snap(self):
        return await self.page.screenshot(animations='disabled',caret='hide')
    async def open(self,c,v,color):
        if self.page:await self.page.close()
        page=self.page=await self.browser.new_page(viewport={'width':v['width'],'height':548},device_scale_factor=1,locale="en-US",timezone_id='UTC',reduced_motion='reduce')
        await page.route('**/*',lambda route:route.abort())
        await page.set_content('<!doctype html><style>body{margin:0}*{animation:none!important;transition:none!important}</style><div id="app"></div>')
        await page.evaluate('(s)=>window.setup=s',{'id':c['id'],'color':color})
        await page.add_script_tag(path=str(D/'app.js'))
        self.target=page.locator('#target')
        await self.target.wait_for(state='visible',timeout=4000)
        await page.wait_for_timeout(280)
        self.baseline=await self.snap()
        self.box=await self.target.bounding_box()
        assert self.box['y']>=0 and self.box['y']+self.box['height']<=548
        await self.target.evaluate("e=>e.style.opacity='0'")
        self.blank=await self.snap()
        await self.target.evaluate("e=>e.style.removeProperty('opacity')")
        if v['mode']=='occluded':
            await self.target.evaluate("e=>e.style.opacity='0'")
        elif v['mode']=='clipped':
            # Use the clean target's ink midpoint, not the surrounding white space.
            import numpy as np
            diff=ImageChops.difference(Image.open(BytesIO(self.baseline)).convert('RGB'),Image.open(BytesIO(self.blank)).convert('RGB'))
            mid=float(np.median(np.where(np.array(diff.convert('L'))>=12)[1]))
            right=self.box['x']+self.box['width']-mid
            await self.target.evaluate("(e,r)=>e.style.clipPath='inset(0 '+r+'px 0 0)'",right)
    async def capture(self,f,v):
        raw=await self.snap()
        full=delta(self.baseline,self.blank)
        loss=delta(self.baseline,raw)
        keep=delta(raw,self.blank)
        assert full>200,(full,loss)
        if v['mode']=='normal':assert loss==0
        elif v['mode']=='occluded':assert loss==full
        else:assert loss>full*.12 and keep>50,(loss,full,keep)
        if f:
            (f/'screen.png').write_bytes(raw)
            (f/'clean.png').write_bytes(self.baseline)
            save(f/'dom.json',dict(box=self.box,html=await self.target.evaluate("e=>e.outerHTML"),time=await self.page.evaluate("Date.now()")))
        return dict(changed_pixels=loss,total_ink=full,remaining=keep,browser=self.browser.version,
                    time=await self.page.evaluate("Date.now()"),screen_sha=hashlib.sha256(raw).hexdigest(),label=int(loss>0))
    async def apply(self,f,action):
        if action=='RESTORE':
            await self.target.evaluate("e=>{e.style.removeProperty('opacity');e.style.removeProperty('clip-path')}")
        raw=await self.snap()
        (f/'after.png').write_bytes(raw)
        return dict(remaining_edits=delta(self.baseline,raw),time=await self.page.evaluate("Date.now()"))
if __name__=='__main__':
    async def check():
        async with Screen() as screen:
            async def run(c):
                screen=Screen()
                screen.page=None
                screen.browser=browser
                for color in ['BLUE','GREEN']:
                    for v in cases(c):
                        await screen.open(c,v,color)
                        dest=D/'preflight'/c['id']/v['key'] if color=='BLUE' and c['phase']=='pilot' else None
                        if dest:dest.mkdir(parents=True,exist_ok=True)
                        await screen.capture(dest,v)
                await screen.page.close()
                print('PASS',c['id'],flush=True)
            browser=screen.browser
            items=sorted(read(D/'plan.json')['cases'],key=lambda x:x['phase']!='pilot')
            for i in range(0,len(items),3):
                await asyncio.gather(*(run(c) for c in items[i:i+3]))
        save(D/'preflight.json',dict(plan=sha(D/'plan.json'),bundle=sha(D/'app.js')))
    asyncio.run(check())
