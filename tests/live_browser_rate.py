"""Measure real browser presentation and WebSocket arrivals after model prewarm."""
from ttt_scene.bootstrap import setup,ROOT
setup()
import argparse,asyncio,json,struct,time
from pathlib import Path
from playwright.async_api import async_playwright

async def run(a):
    a.output.mkdir(parents=True,exist_ok=True)
    frames=[];cameras=[];errors=[];started=False
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
        try:
            page=await browser.new_page(viewport={'width':1440,'height':960})
            page.on('pageerror',lambda e:errors.append(str(e)))
            await page.add_init_script("""window.__tttProbe={loads:[],rafs:[],changed:[],errors:[],images:[]};
const canvas=document.createElement('canvas');canvas.width=32;canvas.height=18;
const ctx=canvas.getContext('2d',{willReadFrequently:true});let lastHash=null;
document.addEventListener('load',e=>{
 const im=e.target;
 if(im instanceof HTMLImageElement && im.src.startsWith('blob:')){
  window.__tttProbe.loads.push({t:performance.now(),width:im.naturalWidth,height:im.naturalHeight});
 }
},true);
function sample(stamp){
 const p=window.__tttProbe;p.rafs.push(stamp);
 const im=[...document.images].find(i=>i.src.startsWith('blob:')&&i.naturalWidth>=800&&i.getBoundingClientRect().width>300);
 if(im){try{
  ctx.drawImage(im,0,0,32,18);const bytes=ctx.getImageData(0,0,32,18).data;
  let hash=2166136261;for(let i=0;i<bytes.length;i++)hash=Math.imul(hash^bytes[i],16777619);
  if(hash!==lastHash){p.changed.push(stamp);lastHash=hash;}
 }catch(e){if(p.errors.length<20)p.errors.push(String(e));}}
 requestAnimationFrame(sample);
}requestAnimationFrame(sample);
""")
            def socket(ws):
                def sent(payload):
                    nonlocal started
                    if isinstance(payload,str):
                        try:
                            m=json.loads(payload)
                            if m.get('type')=='start' and m.get('scene')==a.scene:
                                started=True;frames.clear();cameras.clear()
                        except ValueError:pass
                def received(payload):
                    if started and isinstance(payload,bytes) and len(payload)>51:
                        h=struct.unpack('<Bid3f4fBB8B',payload[:51])
                        if h[0]==0:
                            frames.append(time.monotonic())
                            cameras.append({'frame':h[1],'position':list(h[3:6]),'quaternion':list(h[6:10]),'keys':list(h[-8:])})
                ws.on('framesent',sent);ws.on('framereceived',received)
            page.on('websocket',socket)
            async def until(predicate,timeout=300):
                end=time.monotonic()+timeout
                while not predicate():
                    if time.monotonic()>end:raise TimeoutError('Timed out waiting for live frames')
                    await page.wait_for_timeout(100)
            await page.goto(a.url + ('&' if '?' in a.url else '?') + 'mode=free',wait_until='domcontentloaded')
            await page.locator(f'img[src*="/api/scenes/{a.scene}/thumbnail"]').wait_for()
            await page.locator(f'img[src*="/api/scenes/{a.scene}/thumbnail"]').click()
            await until(lambda:started and len(frames)>=21)
            await page.evaluate('window.__tttProbe.loads=[];window.__tttProbe.rafs=[];window.__tttProbe.changed=[]')
            offset=len(frames)
            await page.keyboard.down('ArrowRight');await page.wait_for_timeout(500);await page.keyboard.up('ArrowRight')
            await until(lambda:len(frames)>=a.frames)
            await page.wait_for_timeout(500)
            probe=await page.evaluate('window.__tttProbe')
            painted=probe['changed']
            images=await page.evaluate("[...document.images].filter(i=>i.src.startsWith('blob:')).map(i=>({width:i.naturalWidth,height:i.naturalHeight,complete:i.complete,rect:i.getBoundingClientRect().toJSON()}))")
            measured=frames[offset:a.frames]
            initial=cameras[0]['position']+cameras[0]['quaternion']
            camera_changed=any(max(abs(x-y) for x,y in zip(c['position']+c['quaternion'],initial))>1e-5 for c in cameras)
            assert camera_changed,'No camera response observed after the actual keyboard event'
            report={'camera_changed':camera_changed,'frame_id_range':[cameras[0]['frame'],cameras[-1]['frame']],'model':a.model,'world_size':a.world_size,'scene':a.scene,'generated_frames_received':len(frames),
                'discarded_initial_frames':offset,'arrival_measured_frames':len(measured),
                'websocket_arrival_fps':(len(measured)-1)/(measured[-1]-measured[0]),
                'browser_presented_updates':len(painted),
                'browser_presented_fps':1000*(len(painted)-1)/(painted[-1]-painted[0]) if len(painted)>1 else None,
                'javascript_errors':errors,'image_loads':probe['loads'],'raf_count':len(probe['rafs']),'sampling_errors':probe['errors'],'images':images,'browser_version':browser.version,'stream_functional':len(frames)>=a.frames and camera_changed and len(painted)>=2,'measurement_valid':len(measured)>30 and len(painted)>10,'scope':'Actual Chromium visible decoded-image pixel changes sampled at requestAnimationFrame (32x18 hash; does not assert physical monitor scanout) and real WebSocket generated JPEG arrivals; warm persistent model, initial 21 frames discarded; interactive controls/network/render/encode/generate/decode/JPEG/frontend pacing included; not film playback'}
            report['frames_contiguous']=all(c['frame']==i for i,c in enumerate(cameras))
            report['measurement_valid'] &= report['frames_contiguous'] and not errors and not probe['errors']
            await page.screenshot(path=str(a.output/'browser.png'),full_page=True)
            (a.output/'report.json').write_text(json.dumps(report,indent=2))
            print('LIVE_BROWSER_RATE',json.dumps({k:v for k,v in report.items() if k!='image_loads'}),flush=True)
            assert report['stream_functional'] and report['measurement_valid'],(len(measured),len(painted),report['frames_contiguous'],errors,probe['errors'])
        finally:await browser.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--url',required=True);p.add_argument('--scene',default='r324');p.add_argument('--frames',type=int,default=189)
    p.add_argument('--model',required=True);p.add_argument('--world-size',type=int,default=8);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    asyncio.run(run(a))
if __name__=='__main__':main()
