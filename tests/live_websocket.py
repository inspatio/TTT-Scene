from ttt_scene.bootstrap import setup,ROOT
setup()
import asyncio,json,time,struct,io,os
from PIL import Image
import websockets
async def main():
 out=ROOT/os.environ.get('LIVE_TEST_OUTPUT','outputs/validation/live');out.mkdir(parents=True,exist_ok=True)
 messages=[];frames=[];times=[];target=int(os.environ.get('LIVE_TEST_FRAMES','105'))
 async with websockets.connect(os.environ.get('LIVE_TEST_URL','ws://127.0.0.1:18971/ws/frames'),max_size=8*1024*1024,ping_timeout=120) as ws:
  scene=os.environ.get('LIVE_TEST_SCENE','orbit11906')
  route=json.loads((ROOT/'examples/live/recorded_route.json').read_text())[scene]
  assert 0 < target <= len(route['frames'])
  await ws.send(json.dumps({'type':'start','film_route':True,'scene':scene,'view_cone_angle':180}))
  # The server consumes a batch of control ticks before advancing each segment.
  async def tick():
   await ws.send(json.dumps({'type':'control','operations':[{'move_x':0,'move_y':0,'look_x':0,'look_y':0,'client_ts':time.time()*1000} for _ in range(12)]}))
  await tick()
  full_route=target==len(route['frames'])
  deadline=time.monotonic()+max(240,2*target)
  while time.monotonic()<deadline:
   msg=await asyncio.wait_for(ws.recv(),timeout=120)
   if isinstance(msg,str):
    m=json.loads(msg);messages.append(m)
    if m.get('type')=='error':raise RuntimeError(m)
    if m.get('type')=='completed':
     assert full_route and len(frames)==target and m['total_frames']==target,m
     break
    if m.get('type')=='status':await tick()
   else:
    header=struct.unpack('<Bid3f4fBB8B',msg[:51]);im=Image.open(io.BytesIO(msg[51:]));assert im.size==(832,480)
    if header[0]==0:
     if os.environ.get('LIVE_SAVE_JPEGS')=='1':
      (out/f'{header[1]}.jpg').write_bytes(msg[51:])
     frames.append({'type':header[0],'frame':header[1],'position':header[3:6],'quaternion':header[6:10],'keys':header[-8:]});times.append(time.monotonic())
     if len(frames) in [1,9,21,33,45,57]:im.save(out/f'frame_{len(frames):03}.jpg')
    assert len(frames)<=target,'Unexpected padding frames after the end of the route'
    if len(frames)==target and not full_route:break
 assert len(frames)==target,len(frames)
 if full_route:assert sum(m.get('type')=='completed' for m in messages)==1,'Missing completion'
 report={'generated_frames':len(frames),'camera_changed':len(set(tuple(f['quaternion']) for f in frames))>1,'generated_interarrival_fps':(len(times)-1)/(times[-1]-times[0]),'scope':'post-first-frame interarrival; control/status pacing included; functional streaming check, not formal eight-GPU speed benchmark','messages':messages,'frames':frames}
 indices=[f['frame'] for f in frames]
 report['frames_contiguous']=indices==list(range(len(indices)))
 (out/'report.json').write_text(json.dumps(report,indent=2))
 assert report['frames_contiguous'],f'Unexpected frame order in new session: {indices}'
 assert [list(f['keys']) for f in frames]==[f['k'] for f in route['frames'][:target]]
 if len({tuple(f['q']) for f in route['frames'][:target]})>1:assert report['camera_changed'],report
 print('LIVE_WS_PASSED',json.dumps({k:v for k,v in report.items() if k not in ['messages','frames']}),flush=True)
asyncio.run(main())
