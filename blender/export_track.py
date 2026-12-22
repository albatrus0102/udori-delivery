"""길·지형 데이터를 assets/track.json + track.bin 으로 내보낸다.
실행: blender -b --factory-startup -P blender/export_track.py -- [원본 게임 폴더]
track.bin = gzip( 길 중심점 P(float64 x,y) + H 16비트 예측 잔차(상위 바이트 전체, 하위 바이트 전체) )
D·Lat·wet 는 저장하지 않고 track.js 가 같은 식으로 다시 계산한다."""
import os, sys, json, gzip
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
SRC = argv[0] if argv else os.path.join(os.path.dirname(ROOT), 'forest_mail')
g = {'__name__': 'export'}
exec(compile(open(os.path.join(SRC, 'src', '00_core.py'), encoding='utf-8').read(), '00_core', 'exec'), g)
tr = g['Track']()

H = tr.H; ny, nx = H.shape
lo, hi = float(H.min()), float(H.max()); step = (hi - lo) / 65535
q = np.rint((H - lo) / step).astype(np.int64)
pad = np.zeros((ny + 1, nx + 1), np.int64); pad[1:, 1:] = q
res = ((q - pad[1:, :-1] - pad[:-1, 1:] + pad[:-1, :-1]) & 0xffff).astype(np.uint16)  # 왼쪽+위-대각 예측
blob = tr.P.astype('<f8').tobytes() + (res >> 8).astype(np.uint8).tobytes() + (res & 255).astype(np.uint8).tobytes()

meta = dict(
    version=1, HALF_W=tr.HALF_W, X0=tr.X0, X1=tr.X1, Y0=tr.Y0, Y1=tr.Y1, RES=tr.RES, NX=nx, NY=ny, n=len(tr.S),
    length=tr.length, s_start=tr.s_start, s_goal=tr.s_goal, cabin_pos=list(tr.cabin_pos), yard_z=tr.yard_z,
    time_limit=g['TIME_LIMIT'], h_min=lo, h_step=step, puddles=tr.puddles,
    obstacle_keys=['x', 'y', 's', 'lat', 'r', 'kind', 'h', 'seed'],
    obstacles=[[o[k] for k in ('x', 'y', 's', 'lat', 'r', 'kind', 'h', 'seed')] for o in tr.obstacles])
out = os.path.join(ROOT, 'assets')
with open(os.path.join(out, 'track.json'), 'w') as f: json.dump(meta, f, separators=(',', ':'))
with open(os.path.join(out, 'track.bin'), 'wb') as f: f.write(gzip.compress(blob, 9, mtime=0))
print('track: n=%d grid=%dx%d H %.3f..%.3f obstacles=%d puddles=%d' % (len(tr.S), nx, ny, lo, hi, len(tr.obstacles), len(tr.puddles)))
for f in ('track.json', 'track.bin'): print(f, os.path.getsize(os.path.join(out, f)), 'bytes')
