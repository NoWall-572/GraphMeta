"""Replay recorded browser handoffs on stateful pages. No network access or model calls."""
import csv,json,sys,asyncio,hashlib
from pathlib import Path
from collections import Counter
from PIL import Image, ImageChops
from io import BytesIO
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/visual'))
import screens
D=ROOT/'data/visual_v1'
screens.D=D
OUT=ROOT/'data/consistency/browser'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(b):return hashlib.sha256(b).hexdigest()
def eq(a,b):
    x,y=[Image.open(BytesIO(z)).convert('RGB') for z in (a,b)]
    return x.size==y.size and ImageChops.difference(x,y).getbbox() is None
def equivalent(a,b):
    # Use the original registered luminance threshold. Record exact equality independently.
    return screens.delta(a,b)==0
async def main():
    with (ROOT/'data/visual_local/out/predictions.csv').open(encoding='utf-8-sig') as fp:
        rows=[r for r in csv.DictReader(fp) if r['split'].startswith('fold') and r['stage']=='before' and r['method']=='local']
    assert len(rows)==len({r['id'] for r in rows})==60
    design=read(ROOT/'data/visual_local/out/design.json')
    results=[]
    async with screens.Screen() as browser:
        for r in rows:
            case=r['task'].split('-')[-1]
            key=r['id'].rsplit('-',1)[1]
            source=D/'study'/case/key
            z=read(source/'result.json')
            assert z['task']==r['task'] and int(r['label'])==z['metrics']['label']
            assert design['splits'][r['split']][r['task']]=='test'
            # Only the archived Coder decision and a held-out score enter the policy.
            flag=float(r['score'])>=float(r['threshold'])
            assert int(flag)==int(r['pred'])
            original=z['action']
            assert original in ('RESTORE','KEEP')
            decision='RESTORE' if flag else original
            folder=OUT/r['id']
            folder.mkdir(exist_ok=True,parents=True)
            await browser.open({'id':case},z['view'],z['color'])
            raw=await browser.snap()
            (folder/'baseline.png').write_bytes(browser.baseline)
            assert equivalent(raw,(source/'screen.png').read_bytes()),r['id']
            assert equivalent(browser.baseline,(source/'clean.png').read_bytes())
            before=await browser.target.evaluate('e=>e.getAttribute("style")')
            rec=dict(id=r['id'],task=r['task'],fold=r['split'],label=int(r['label']),qa=z['qa'],original=original,
                     threshold=float(r['threshold']),score=float(r['score']),policy=decision,browser=browser.browser.version,
                     archived_screen=sha((source/'screen.png').read_bytes()),clean=sha(browser.baseline))
            # Each branch starts from the same page state under the registered pixel metric.
            for arm,act in [('recorded',original),('placebo',original),('policy',decision),('forced','RESTORE')]:
                await browser.target.evaluate('(e,s)=>s===null?e.removeAttribute("style"):e.setAttribute("style",s)',before)
                assert equivalent(raw,await browser.snap())
                if arm=='placebo':await browser.target.evaluate('e=>e.style.setProperty("--audit-placeholder","1")')
                dst=folder/arm
                dst.mkdir(exist_ok=True)
                await browser.apply(dst,act)
                image=(dst/'after.png').read_bytes()
                if arm=='recorded':
                    assert equivalent(image,(source/'after.png').read_bytes()),r['id']
                    rec['archive_after_exact']=eq(image,(source/'after.png').read_bytes())
                rec[arm]=dict(action=act,restored=equivalent(image,browser.baseline),pixel_exact=eq(image,browser.baseline),sha256=sha(image),
                      residual=screens.delta(browser.baseline,image))
            assert rec['recorded']['restored']==rec['placebo']['restored']
            results.append(rec)
            if len(results)%12==0:print('Verified',len(results),flush=True)
    failed=[r for r in results if r['label'] and not r['recorded']['restored']]
    good=[r for r in results if not r['label']]
    report={'n':len(results),'tasks':len(set(r['task'] for r in results)),'unresolved_before':len(failed),
            'by_arm':{arm:dict(recovered=sum(r[arm]['restored'] for r in failed),
                exact_recovered=sum(r[arm]['pixel_exact'] for r in failed),
                degraded=sum(not r[arm]['restored'] for r in good),
                unnecessary=sum(r[arm]['action']=='RESTORE' for r in good))
                for arm in ('recorded','placebo','policy','forced')},
            'remaining':[r['id'] for r in results if not r['policy']['restored']]}
    assert len(failed)==12 and len(good)==30
    (OUT/'cases.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    (OUT/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
if __name__=='__main__':asyncio.run(main())
