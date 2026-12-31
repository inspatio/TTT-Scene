"""Measure the paper's browser consumer rate against a running live demo."""
import argparse
import json
import struct
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


KEYS = [('w', 0), ('s', 1), ('ArrowRight', 7), ('ArrowLeft', 6)]
FIRST, LAST = 44, 248
HOOK = 'N.keyStates && (j.value = N.keyStates)'
PROBE = '''
window.audit = {shown: [], loads: [], raf: []};
document.addEventListener('load', ({target: im}) => {
    if (im instanceof HTMLImageElement && im.src.startsWith('blob:') && im.naturalWidth === 832)
        audit.loads.push(Date.now());
}, true);
function tick() { audit.raf.push(Date.now()); requestAnimationFrame(tick); }
requestAnimationFrame(tick);
'''


def measure(session):
    def window(stream):
        frames = [f for f in session[stream] if FIRST <= f['i'] <= LAST]
        if [f['i'] for f in frames] != list(range(FIRST, LAST + 1)):
            raise ValueError(f"{session['scene']}: incomplete or reordered {stream} window")
        return frames

    def rate(frames):
        return 1000 * (len(frames) - 1) / (frames[-1]['t'] - frames[0]['t'])

    received, shown = window('received'), window('shown')
    start, stop = shown[0]['t'], shown[-1]['t']
    counts = {k: sum(start <= t < stop for t in session[k]) for k in ('controls', 'loads', 'raf')}
    return dict(websocket_fps=rate(received), browser_updates_fps=rate(shown),
                control_hz=counts['controls'] * 1000 / (stop - start),
                raf_hz=counts['raf'] * 1000 / (stop - start),
                image_loads=counts['loads'], frames=len(shown),
                response_ms=[a['response']['t'] - a['t'] for a in session['actions']])


def run(page, args, report):
    page.add_init_script(PROBE)
    errors = report['errors']
    page.on('pageerror', lambda exc: errors.append(str(exc)))

    def instrument(route):
        response = route.fetch()
        source = response.text()
        if source.count(HOOK) != 1:
            errors.append('Could not find the frame consumer in the frontend bundle')
            return route.fulfill(response=response)
        log = 'window.audit.shown.push({i:N.frameIdx,t:Date.now(),keys:Object.values(N.keyStates)})'
        route.fulfill(response=response, body=source.replace(HOOK, HOOK + ', ' + log))

    page.route('**/assets/index-voiceover-scenes-free-view.js', instrument)
    current = None

    def socket(ws):
        if not ws.url.endswith('/ws/frames'):
            return
        session = None

        def sent(data):
            nonlocal session, current
            msg = json.loads(data)
            if msg['type'] == 'start':
                session = current = dict(scene=msg['scene'], config=msg, received=[], controls=[], actions=[])
            elif session and msg['type'] == 'control':
                session['controls'].append(msg['ts'])

        def received(data):
            if isinstance(data, str):
                msg = json.loads(data)
                if msg.get('type') == 'error':
                    errors.append(msg)
            elif session and len(data) > 51 and data[0] == 0:
                session['received'].append(dict(i=struct.unpack_from('<i', data, 1)[0],
                                                t=time.time_ns() // 1_000_000,
                                                pose=struct.unpack_from('<7f', data, 13)))

        ws.on('framesent', sent)
        ws.on('framereceived', received)

    page.on('websocket', socket)

    def wait(predicate, timeout=120):
        deadline = time.monotonic() + timeout
        while not predicate():
            if errors or time.monotonic() > deadline:
                raise RuntimeError(errors or f'Timeout: {len(current["received"]) if current else 0} frames')
            page.wait_for_timeout(40)

    def arrived(n):
        return current and current['received'] and current['received'][-1]['i'] >= n

    page.goto(args.url.rstrip('/') + '/?mode=free&warmup=1&kb_look_gain=0.0248&move_speed=0.0715')
    wait(lambda: arrived(24), 300)
    for scene in ('r324', 'p08'):
        previous = current
        page.locator(f'[data-scene-id="{scene}"]').first.click()
        wait(lambda: current is not previous and current['scene'] == scene and arrived(36))
        session = current
        report['sessions'].append(session)
        page.evaluate('window.audit = {shown: [], loads: [], raf: []}')
        for key, index in KEYS:
            action = dict(key=key, k=index, t=page.evaluate('Date.now()'), prev=session['received'][-1]['i'])
            session['actions'].append(action)
            page.keyboard.down(key)
            try:
                def responded():
                    action['response'] = page.evaluate('''a => audit.shown.find(
                        f => f.t >= a.t && f.i > a.prev && f.keys[a.k])''', action)
                    return action['response']
                wait(responded, 30)
            finally:
                page.keyboard.up(key)
            page.wait_for_timeout(2200)
        wait(lambda: arrived(LAST) and page.evaluate('audit.shown.at(-1)?.i >= 248'))
        session.update(page.evaluate('window.audit'))
        if errors or len({tuple(f['pose']) for f in session['received']}) < 2:
            raise RuntimeError(errors or 'Camera did not move')
        session['metrics'] = measure(session)
        print(scene, json.dumps(session['metrics']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18971/world/')
    parser.add_argument('--output', type=Path, default=Path('outputs/live-paper/report.json'))
    parser.add_argument('--channel', help='Optional Playwright browser channel, e.g. chrome')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(window=[FIRST, LAST], sessions=[], errors=[])
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, args=[
            '--disable-background-timer-throttling', '--disable-renderer-backgrounding'])
        report['browser'] = browser.version
        try:
            run(browser.new_page(viewport={'width': 1280, 'height': 720}), args, report)
        finally:
            args.output.write_text(json.dumps(report, indent=2))
            browser.close()


if __name__ == '__main__':
    main()
