"""Optional real-browser test; requires Playwright and its Chromium shell."""
from ttt_scene.bootstrap import setup,ROOT
setup()
import argparse,asyncio,json,struct,time
from pathlib import Path
from playwright.async_api import async_playwright

async def run(url,output):
    output.mkdir(parents=True,exist_ok=True)
    errors=[];sent=[];frames=[];requests=[]
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
        try:
            page=await browser.new_page(viewport={'width':1440,'height':960})
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('request',lambda r:requests.append(r.url))
            def on_socket(ws):
                def receive(payload):
                    if isinstance(payload,bytes) and len(payload)>51:
                        h=struct.unpack('<Bid3f4fBB8B',payload[:51])
                        if h[0]==0:frames.append({'frame':h[1],'quaternion':list(h[6:10]),'time':time.monotonic()})
                def send(payload):
                    if isinstance(payload,str):
                        try:sent.append(json.loads(payload))
                        except ValueError:pass
                ws.on('framereceived',receive);ws.on('framesent',send)
            page.on('websocket',on_socket)
            async def until(predicate,seconds=60):
                end=time.monotonic()+seconds
                while not predicate():
                    if time.monotonic()>end:raise TimeoutError('Browser state did not arrive')
                    await page.wait_for_timeout(250)
            await page.goto(url + ('&' if '?' in url else '?') + 'mode=free',wait_until='domcontentloaded')
            await until(lambda:len(frames)>=9)
            assert await page.locator('img[src*="/api/scenes/"][src$="/thumbnail"]').count()==4
            await page.locator('img[src*="/api/scenes/r324/thumbnail"]').click()
            await until(lambda:any(m.get('type')=='start' and m.get('scene')=='r324' for m in sent))
            start=len(frames)
            await until(lambda:len(frames)>=start+9)
            before=len(frames)
            await page.keyboard.down('ArrowRight');await page.wait_for_timeout(1200);await page.keyboard.up('ArrowRight')
            await until(lambda:len(frames)>=before+24)
            keyboard=any(any(abs(float(v))>0 for v in m.get('look_delta',[])) or any(abs(float(o.get('look_x',0)))>0 for o in m.get('operations',[])) for m in sent if m.get('type')=='control')
            changed=len({tuple(f['quaternion']) for f in frames[before:]})>1
            assert keyboard and changed,(keyboard,changed)
            await page.screenshot(path=str(output/'running_r324.png'),full_page=True)
            starts=sum(m.get('type')=='control' and m.get('recenter',False) for m in sent)
            await page.get_by_role('button',name='reset',exact=True).click()
            await until(lambda:sum(m.get('type')=='control' and m.get('recenter',False) for m in sent)>starts)
            await page.wait_for_timeout(1000)
            assert not errors,errors
            external=sorted({r for r in requests if r.startswith(('http://','https://')) and not r.startswith(url.split('/world')[0])})
            assert not external,external
            report={'generated_frames_received':len(frames),'scene_switch_to_r324':True,'keyboard_control_sent':keyboard,'camera_changed':changed,'reset_requested_recenter':True,'javascript_errors':errors,'external_http_requests':external,'scope':'Real Chromium, actual model worker, original frontend/backend; functional verification, not a performance benchmark'}
            (output/'report.json').write_text(json.dumps(report,indent=2))
            print('BROWSER_E2E_PASSED',json.dumps(report),flush=True)
        finally:await browser.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:18971/world/');p.add_argument('--output',type=Path,default=ROOT/'outputs/validation/browser');a=p.parse_args()
    asyncio.run(run(a.url,a.output))
if __name__=='__main__':main()
