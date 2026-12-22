"""원본(파이썬) 물리의 궤적을 뽑아 tests/traces.json.gz 로 저장한다. sim.test.mjs 의 기준값.
실행: blender -b --factory-startup -P tests/make_trace.py -- [원본 게임 폴더] [--full 격자덤프파일]"""
import os, sys, json, gzip, math, random
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
full = None
if '--full' in argv: k = argv.index('--full'); full = argv[k + 1]; del argv[k:k + 2]
SRC = argv[0] if argv else os.path.join(os.path.dirname(ROOT), 'forest_mail')
g = {'__name__': 't'}
exec(compile(''.join(open(os.path.join(SRC, 'src', f), encoding='utf-8').read() + '\n' for f in ('00_core.py', '30_game.py')), 'fm', 'exec'), g)
Track, Sim, wrap, clamp = g['Track'], g['Sim'], g['_wrap'], g['_clamp']
tr = Track()
KEYS = ('x', 'y', 'z', 'yaw', 'speed', 's', 'lat', 'time', 'steer', 'bounce', 'roll', 'pitch', 'hits')
snap = lambda s: [round(getattr(s, k), 9) for k in KEYS]

def run(name, policy, frames, dt=1 / 60, start=None, limit=None, begin=True, every=12):
    """policy(sim, 프레임번호) -> (throttle, steer, brake). dt 는 값 또는 f(프레임번호)"""
    s = Sim(tr, start, limit)
    if begin: s.begin()
    inputs, samples, events = [], [[-1] + snap(s)], []
    for f in range(frames):
        h = dt(f) if callable(dt) else dt
        thr, st, br = policy(s, f)
        s.step(h, thr, st, br)
        row = [h, thr, st, int(br)]
        if inputs and inputs[-1][1:] == row: inputs[-1][0] += 1
        else: inputs.append([1] + row)
        for e in s.events: events.append(dict(e, f=f))
        s.events = []
        if f % every == every - 1 or f == frames - 1: samples.append([f] + snap(s))
    end = dict(state=s.state, time=s.time, hits=s.hits, stars=s.stars(), progress=s.progress, end_t=s.end_t)
    print('  %-12s %-5s %6.2f초 충돌 %d 진행 %.2f' % (name, s.state, s.time, s.hits, s.progress), {k: sum(e['kind'] == k for e in events) for k in {e['kind'] for e in events}})
    return dict(name=name, start=start, limit=limit, begin=begin, inputs=inputs, samples=samples, events=events, end=end)

def auto(look=4.0, noise=0.0, seed=1):
    """키보드처럼 -1/0/1 만 쓰는 자동 운전"""
    rng = random.Random(seed); m = dict(wander=0.0, stuck=0.0, rev=0.0)
    def policy(s, f):
        dt = 1 / 60; tgt = 0.0
        for o in tr.obstacles:
            if noise == 0 and abs(o['lat']) < 1.75 and -1.2 < o['s'] - s.s < 9: tgt = -math.copysign(max(0, 1.02 + o['r'] - abs(o['lat'])), o['lat'])
        m['wander'] += (rng.uniform(-1, 1) * noise - m['wander']) * .02; tgt += m['wander'] * 6
        x, y, _ = tr.at(s.s + look, tgt); e = wrap(math.atan2(-(x - s.x), y - s.y) - s.yaw)
        steer = 0 if abs(e) < .05 else int(math.copysign(1, e)); thr = 1
        if s.state == 'play':
            m['stuck'] = m['stuck'] + dt if abs(s.speed) < .35 and m['rev'] <= 0 else 0
            if m['stuck'] > .8: m['rev'] = 1.1
        if m['rev'] > 0: m['rev'] -= dt; thr = -1; steer = -steer
        return thr, steer, False
    return policy

def rand(seed):
    rng = random.Random(seed); inp = [(1, 0, False)]
    def policy(s, f):
        if f % 25 == 0: inp[0] = (rng.choice((1, 1, 1, -1, 0)), rng.choice((-1, 0, 1)), rng.random() < .1)
        return inp[0]
    return policy

def follow(s, lat=0.0):
    x, y, _ = tr.at(s.s + 4, lat); e = wrap(math.atan2(-(x - s.x), y - s.y) - s.yaw)
    return clamp(e * 3, -1, 1)

p0 = tr.puddles[0]
rock = next(o for o in tr.obstacles if o['kind'] == 'rock' and abs(o['lat']) < 1.75)
shroom = next(o for o in tr.obstacles if 'mushroom' in o['kind'] and abs(o['lat']) < 1.75)
runs = [
    run('straight', lambda s, f: (1, 0, False), 900),
    run('steer', lambda s, f: (1, (0, 1, 0, -1)[(f // 45) % 4] if f > 200 else 0, False), 900),
    run('follow', lambda s, f: (1, follow(s), False), 1500),
    run('brake', lambda s, f: (1, follow(s), False) if (f % 300) < 220 else (0, 1 if f > 600 else 0, True), 900),
    run('reverse', lambda s, f: (0, 0, False) if f < 190 else (1, 0, False) if f < 300 else (-1, 1 if f > 520 else 0, False), 800),
    run('hit_rock', lambda s, f: (1, follow(s, rock['lat']), False), 600, start=rock['s'] - 16),
    run('hit_shroom', lambda s, f: (1, follow(s, shroom['lat']), False), 600, start=shroom['s'] - 16),
    run('puddle', lambda s, f: (1, follow(s, p0['lat']), False), 600, start=p0['s'] - 14),
    run('offroad', lambda s, f: (1, -1 if 200 < f < 260 else 0, False), 900),
    run('park_title', lambda s, f: (1, 1, False), 60, begin=False),
    run('timeout', lambda s, f: (1, follow(s), False) if f < 400 else (0, 0, True), 1100, limit=12),
    run('dt30', auto(), 700, dt=1 / 30),
    run('dt_mixed', auto(), 900, dt=lambda f: (1 / 48, 1 / 80, .1, 1 / 144, 1 / 60)[f % 5]),
    run('auto_finish', auto(), 4300),
    run('sloppy1', auto(noise=1.5, seed=1), 5300),
    run('sloppy3', auto(noise=3.3, seed=3), 5300),
    run('random0', rand(0), 2400, dt=1 / 40),
    run('random5', rand(5), 2400, dt=1 / 40, start=tr.s_start + 190),
]

# 길·지형 탐침
rng = random.Random(3); probes = []
for n in range(400):
    s = rng.uniform(-5, tr.length + 5); lat = rng.uniform(-8, 8)
    if n < 100: p = tr.puddles[n % len(tr.puddles)]; x, y = p['x'] + rng.uniform(-3, 3), p['y'] + rng.uniform(-4, 4)
    else: x, y = rng.uniform(tr.X0 - 3, tr.X1 + 3), rng.uniform(tr.Y0 - 3, tr.Y1 + 3)
    l = tr.locate(x, y); h = rng.randrange(len(tr.S)); i, d = tr.puddle_at(x, y)
    probes.append(dict(s=s, lat=lat, at=tr.at(s, lat), x=x, y=y, loc=l, hint=h, loch=tr.locate(x, y, h, 14), h=tr.height(x, y), pud=[i, d]))
ny, nx = tr.H.shape
grid = [[k, float(tr.H.flat[k]), float(tr.D.flat[k]), float(tr.Lat.flat[k]), float(tr.wet.flat[k]), float(tr.Sg.flat[k])] for k in range(0, nx * ny, 97)]
grid += [[int(k), float(tr.H.flat[k]), float(tr.D.flat[k]), float(tr.Lat.flat[k]), float(tr.wet.flat[k]), float(tr.Sg.flat[k])] for k in np.nonzero(tr.wet.ravel() > .2)[0][::7]]
data = dict(keys=list(KEYS), runs=runs, probes=probes, grid=grid,
            track=dict(length=tr.length, s_start=tr.s_start, s_goal=tr.s_goal, yard_z=tr.yard_z, n=len(tr.S), T=tr.T[::37].tolist(), N=tr.N[::37].tolist(), S=tr.S[::37].tolist()))
with open(os.path.join(ROOT, 'tests', 'traces.json.gz'), 'wb') as f: f.write(gzip.compress(json.dumps(data, separators=(',', ':')).encode(), 9, mtime=0))
if full: np.stack([tr.H, tr.D, tr.Lat, tr.wet, tr.Sg]).astype('<f8').tofile(full)
