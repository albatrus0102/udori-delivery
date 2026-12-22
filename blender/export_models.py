# -*- coding: utf-8 -*-
"""숲·밴 모델 내보내기 -> assets/models.json + assets/models.bin(gzip)

실행: blender -b --factory-startup -P blender/export_models.py -- <원본 src 폴더> [출력 폴더]
원본(00_core, 10_env, 20_van)의 생성 함수를 그대로 불러, 청크에 굽는 대신
원형 메시(템플릿)와 배치 목록을 따로 뽑는다. 장애물(나무·바위·버섯)은 정규화한 원형 + 배치로 바꾼다.
"""
import sys, os, glob, json, gzip, math, random
import numpy as np
import bpy

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = argv[0] if argv else os.path.join(HERE, '..', '..', 'forest_mail', 'src')
OUT = argv[1] if len(argv) > 1 else os.path.join(HERE, '..', 'assets')

src = ''.join(open(f, encoding='utf-8').read() + '\n' for k in ('00', '10', '20') for f in sorted(glob.glob(f'{SRC}/{k}_*.py')))
os.environ['FM_NOSTART'] = '1'
g = {'__name__': 'fm_export', '__file__': os.path.join(SRC, 'x.py')}
exec(compile(src, 'fm', 'exec'), g)
SEED = g['SEED']; _c = g['_e_c']; vnoise = g['vnoise']; smoothstep = g['smoothstep']

sc = bpy.data.scenes.new('FM_Export'); tr = g['Track'](); ctx = g['Ctx'](sc, tr)

# ------------------------------------------------------------------ 바이너리 모음
class Bin:
    def __init__(s): s.parts = []; s.n = 0
    def put(s, arr, dtype):
        a = np.ascontiguousarray(np.asarray(arr).astype(dtype)); b = a.tobytes()
        pad = (-s.n) % 4
        if pad: s.parts.append(b'\0' * pad); s.n += pad
        ref = [s.n, int(a.size), np.dtype(dtype).name]
        s.parts.append(b); s.n += len(b); return ref

BIN = Bin()
META = {'version': 1}

def enc_col(c):
    """선형 색 -> 제곱근 부호화 8비트"""
    return np.clip(np.sqrt(np.clip(np.asarray(c, float), 0, 1)) * 255 + .5, 0, 255).astype(np.uint8)

def weld(V, F, C, extra=None):
    """위치·색이 같은 정점을 합친다"""
    V = np.asarray(V, np.float32).reshape(-1, 3); C = np.asarray(C, float)
    if C.ndim == 1: C = np.tile(C, (len(V), 1))
    key = np.concatenate([np.round(V * 20000).astype(np.int64), np.round(C[:, :4] * 1000).astype(np.int64)] + ([extra.reshape(-1, 1).astype(np.int64)] if extra is not None else []), 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); F = inv[np.asarray(F, np.int64)]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[first], F, C[first], (extra[first] if extra is not None else None)

TEMPLATES = []          # 메타
def add_template(kind, mat, tmpl, lo=None):
    V, F, C, _ = weld(*tmpl)
    t = dict(kind=kind, mat=int(mat), nv=len(V), nt=len(F), pos=BIN.put(V, np.float32),
             col=BIN.put(np.concatenate([enc_col(C[:, :3]), np.full((len(V), 1), 255, np.uint8)], 1), np.uint8), idx=BIN.put(F, np.uint16))
    if lo is not None: t['lo'] = lo
    TEMPLATES.append(t); return len(TEMPLATES) - 1

INST = []               # (tmpl, x, y, z, rz, sxy, sz, tilt, ta, tr, tg, tb)
def add_inst(tm, x, y, z, rz=0.0, sxy=1.0, sz=1.0, tilt=0.0, ta=0.0, tint=(1, 1, 1)):
    INST.append((tm, x, y, z, rz, sxy, sz, tilt, ta, tint[0], tint[1], tint[2]))

BARK, ROCK, MATTE, GLOSS, LEAF, GLOW = range(6)

# ------------------------------------------------------------------ 장식: 원본 _e_props 를 돌리며 배치만 기록
class _NullBuf:
    def __init__(s): pass
    def add(s, *a, **k): pass
    def build(s, *a, **k): return None

_tm_kind = {}; _tm_idx = {}
def _tag(name, fn):
    def w(*a, **k):
        t = fn(*a, **k); _tm_kind[id(t)] = name; _keep.append(t); return t
    return w
_keep = []
for nm, kind in (('_e_foxtail_tmpl', 'fox'), ('_e_fern_tmpl', 'fern'), ('_e_grass_tmpl', 'grass'), ('_e_shroomlet_tmpl', 'shroomlet')):
    g[nm] = _tag(kind, g[nm])

def _rec_place(bufs, tmpl, x, y, z, rz, sc_, mat, tint=None, sz=None):
    if not len(x): return
    key = id(tmpl)
    if key not in _tm_idx:
        _keep.append(tmpl); _tm_idx[key] = add_template(_tm_kind.get(key, 'lump'), mat, tmpl)
    sz = sc_ if sz is None else sz
    for i in range(len(x)):
        t = tint[i] if tint is not None else (1, 1, 1)
        add_inst(_tm_idx[key], x[i], y[i], z[i], rz[i], sc_[i], sz[i], 0, 0, t[:3])

_E = np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros((0, 4))
orig = {k: g[k] for k in ('_e_Buf', '_e_place', '_e_trunk', '_e_rock', '_e_mushroom', '_e_lump')}
g['_e_Buf'] = _NullBuf; g['_e_place'] = _rec_place
g['_e_trunk'] = lambda o: tuple(a.copy() for a in _E); g['_e_rock'] = lambda o, t: _E; g['_e_mushroom'] = lambda o, t, red: (_E, _E)
g['_e_props'](ctx, {k: None for k in ('bark', 'rock', 'matte', 'gloss', 'leaf')})
for k, v in orig.items(): g[k] = v
N_DECOR = len(INST)

# ------------------------------------------------------------------ 장애물 원형
class _Flat:
    def height(s, x, y): return 0.0
_flat = _Flat()

# 나무줄기: 반지름 1, 높이 20 기준. 낮은 품질은 고리를 솎는다
TRUNK_H = 20.0
trunk_tm = []
for v in range(8):
    V, F, C = orig['_e_trunk'](dict(x=0.0, y=0.0, r=1.0, h=TRUNK_H, seed=1000 + v * 7919))
    n = 12; m = (len(V) - 1) // n
    rows = [0, 2, 4, 6, 8, 10]; Vl = np.concatenate([V[r * n:(r + 1) * n] for r in rows]); Cl = np.concatenate([C[r * n:(r + 1) * n] for r in rows])
    i = np.arange(len(rows) - 1)[:, None] * n; k = np.arange(n)[None, :]; a = i + k; b = i + (k + 1) % n
    Fl = np.concatenate([np.stack([a, b, b + n], -1).reshape(-1, 3), np.stack([a, b + n, a + n], -1).reshape(-1, 3)])
    lo = add_template('trunk', BARK, (Vl, Fl, Cl))
    trunk_tm.append(add_template('trunk', BARK, (V, F, C), lo=lo))

# 바위: 반지름 1, 높이 1 기준 (작은 것은 이끼가 적다)
rock_tm = {}
for big in (0, 1):
    for v in range(6):
        r0 = 1.0 if big else .4; o = dict(x=0.0, y=0.0, r=r0, h=r0, seed=3000 + v * 131 + big * 17)
        ids = []
        for lvl in (1, 2):
            g['_e_lump'] = lambda seed, level, amp, freq=1.6, _l=lvl: orig['_e_lump'](seed, _l, amp, freq)
            V, F, C = orig['_e_rock'](o, _flat); ids.append((V / r0, F, C))
        g['_e_lump'] = orig['_e_lump']
        lo = add_template('rock', ROCK, ids[0]); rock_tm[(big, v)] = add_template('rock', ROCK, ids[1], lo=lo)

def lathe(pr, pz, n, col):
    """z 축 둘레 회전체. pr 이 0 에 가까운 끝은 한 점으로 모은다. col: (m,4) 또는 (m,n,4)"""
    pr = np.asarray(pr, float); pz = np.asarray(pz, float); m = len(pr); ang = np.arange(n) * 2 * math.pi / n
    V = np.stack([pr[:, None] * np.cos(ang)[None, :], pr[:, None] * np.sin(ang)[None, :], np.broadcast_to(pz[:, None], (m, n))], -1).reshape(-1, 3)
    col = np.asarray(col, float); C = np.broadcast_to(col if col.ndim == 3 else col[:, None, :], (m, n, 4)).reshape(-1, 4)
    i = np.arange(m - 1)[:, None] * n; k = np.arange(n)[None, :]; a = i + k; b = i + (k + 1) % n
    F = np.concatenate([np.stack([a, b, b + n], -1).reshape(-1, 3), np.stack([a, b + n, a + n], -1).reshape(-1, 3)])
    return V, F, C

def outward(V, F):
    """닫힌 덩어리의 면을 바깥이 앞면이 되게"""
    c = V.mean(0); a, b, d = V[F[:, 0]] - c, V[F[:, 1]] - c, V[F[:, 2]] - c
    return F[:, ::-1] if float((a * np.cross(b, d)).sum()) < 0 else F

def mush_tmpl(red, seed, lod):
    """(자루: 밑동 반지름 1·높이 1, 갓: 반지름 1·높이 1·원점 = 갓 밑면)"""
    rng = random.Random(seed); hi = lod == 0
    ns = 10 if hi else 6; t = np.linspace(0, 1, 8 if hi else 5)
    rs = (.42 + .58 * np.exp(-t * 6.0)) * (1 - .1 * t)
    white = _c('#e6dec9'); cream = _c('#d8cba9')
    scol = white[None, :] * (1 - .4 * np.exp(-t * 5))[:, None] * np.array([1, .97, .9, 1])[None, :] ** np.exp(-t * 5)[:, None]; scol[:, 3] = 1
    if not red: scol = scol * np.array([1, .99, .96, 1])
    parts = [lathe(rs, t, ns, scol)]
    zk = rng.uniform(.6, .7); rk = float(np.interp(zk, t, rs)); a = .17
    parts.append(lathe([rk * 1.02, rk * 1.3, rk * 1.6, rk * (1.85 if red else 1.7)], [zk + .02, zk, zk - .22 * a, zk - .5 * a], ns, np.tile(cream, (4, 1))))
    stem = g['_e_join'](parts)
    n = 18 if hi else 10; a = np.linspace(0, math.pi / 2, 7 if hi else 5)
    if red: pr = np.sin(a) ** .9; pz = np.cos(a) ** 1.15
    else: pr = np.sin(a) ** 1.25 * .93 + .07 * a / (math.pi / 2); pz = np.cos(a) ** .8 * .9 + .1 * (1 - a / (math.pi / 2)) ** 3
    pr[0] = .02
    prof_r = np.concatenate([pr, [.985, .9]]); prof_z = np.concatenate([pz, [-.07, -.02]]); ang = np.arange(n) * 2 * math.pi / n
    u = np.arange(len(prof_r)) / (len(pr) - 1) * 6                      # 높은 품질 기준 고리 번호
    if red:
        top = _c('#c9200f'); rim = _c('#e2531a'); k = (u / 6).clip(0, 1) ** 3
        cc = top[None, :] * (1 - k[:, None]) + rim[None, :] * k[:, None]
        cc = cc[:, None, :] * (.9 + .2 * vnoise(ang[None, :] * 2 + seed % 97, u[:, None] * .7, 31))[..., None]
    else:
        top = _c('#a37d4f'); body = _c('#e7dfca'); k = np.exp(-(u / 1.6) ** 2)
        cc = body[None, :] * (1 - k[:, None]) + top[None, :] * k[:, None]
        sp = vnoise(ang[None, :] * 3 + seed % 97, u[:, None] * 1.3, 33)
        cc = cc[:, None, :] * (1 - .22 * smoothstep(.55, .8, sp))[..., None]
    cc = np.array(cc); cc[..., 3] = 1
    capp = [lathe(prof_r[::-1], prof_z[::-1], n, cc[::-1])]
    V0, F0, C0 = capp[0]; capp[0] = (V0, outward(V0, F0), C0)
    gcol = (_c('#e6d8b4') if red else _c('#d9c3a4'))[None, None, :] * (np.where(np.arange(n * 2) % 2 == 0, 1.0, .62))[None, :, None] * np.array([1., .85, .7])[:, None, None]
    gcol = np.array(gcol); gcol[..., 3] = 1
    gill = lathe([.9, .5, .3], [-.02, .12, .2], n * 2, gcol)
    if red:
        nsp = rng.randint(13, 20) if hi else 9; nr = 9 if hi else 5; spot = _c('#f6f1e4'); Vs = []; Fs = []; nv = 0
        for i in range(nsp):
            aa = math.acos(rng.uniform(.12, .97)); pa = rng.uniform(0, 6.28); sz = rng.uniform(.07, .14) * (1.25 - .5 * aa / 1.57) * (1 if hi else 1.2)
            surf = lambda a_, p_: np.array([math.sin(a_) ** .9 * math.cos(p_), math.sin(a_) ** .9 * math.sin(p_), math.cos(a_) ** 1.15])
            c0 = surf(aa, pa); e1 = surf(min(aa + .05, 1.55), pa) - c0; e1 /= np.linalg.norm(e1) + 1e-9
            e2 = surf(aa, pa + .05) - c0; e2 /= np.linalg.norm(e2) + 1e-9; nn = np.cross(e2, e1); nn /= np.linalg.norm(nn) + 1e-9
            if nn[2] < 0: nn = -nn
            ring = [c0 + (e1 * math.cos(q) + e2 * math.sin(q)) * sz * rng.uniform(.9, 1.1) - nn * sz * .2 for q in np.arange(nr) * 2 * math.pi / nr]
            fl = [(nv, nv + 1 + q, nv + 1 + (q + 1) % nr) for q in range(nr)]
            if np.dot(np.cross(ring[0] - (c0 + nn * sz * .3), ring[1] - (c0 + nn * sz * .3)), nn) < 0: fl = [f[::-1] for f in fl]
            Vs += [c0 + nn * sz * .3] + ring; Fs += fl; nv += nr + 1
        capp.append((np.array(Vs), np.array(Fs, np.int32), spot))
    return stem, g['_e_join'](capp), gill

mush_tm = {}
for red in (0, 1):
    for v in range(4 if red else 3):
        ids = []
        for lod in (1, 0):
            st, cp, gl = mush_tmpl(red, 500 + v * 37 + red * 11, lod)
            ids.append((st, cp, gl))
        lo = [add_template('mush', m, t) for m, t in zip((MATTE, GLOSS, MATTE), ids[0])]
        mush_tm[(red, v)] = [add_template('mush', m, t, lo=l) for m, t, l in zip((MATTE, GLOSS, MATTE), ids[1], lo)]

# ------------------------------------------------------------------ 장애물 배치
def place_trunk(o):
    add_inst(trunk_tm[o['seed'] % len(trunk_tm)], o['x'], o['y'], tr.height(o['x'], o['y']), 0.0, o['r'], o['h'] / TRUNK_H)

for o in tr.obstacles:
    z0 = tr.height(o['x'], o['y'])
    if o['kind'] == 'trunk': place_trunk(o)
    elif o['kind'] == 'rock':
        add_inst(rock_tm[(1 if o['r'] > .55 else 0, o['seed'] % 6)], o['x'], o['y'], z0, (o['seed'] % 628) / 100.0, o['r'], o['h'])
    else:
        red = o['kind'] == 'red_mushroom'; rng = random.Random(o['seed']); r, h = o['r'], o['h']
        Rc = min(r * 2.7, r + .42, h * .46) * rng.uniform(.92, 1.05)
        hc = Rc * (rng.uniform(.62, .8) if red else rng.uniform(.85, 1.1)); zs = h - hc * .9
        rng.uniform(0, 1); rng.uniform(0, 1); rng.uniform(0, 1)
        tilt = rng.uniform(0, .10); ta = rng.uniform(0, 6.28); rz = rng.uniform(0, 6.28)
        st, cp, gl = mush_tm[(int(red), o['seed'] % (4 if red else 3))]
        add_inst(st, o['x'], o['y'], z0 - .12, rz, r, zs + .12)
        add_inst(cp, o['x'], o['y'], z0 + h - hc, rz, Rc, hc, tilt, ta)
        add_inst(gl, o['x'], o['y'], z0 + h - hc, rz, Rc, hc, tilt, ta)
brng = random.Random(SEED + 7)                                       # 배경 나무(원본과 같은 순서)
for _ in range(46):
    back = brng.random() < .25
    place_trunk(dict(x=brng.uniform(-30, 30), y=brng.uniform(-29, -25.5) if back else brng.uniform(313.5, 328), r=brng.uniform(.45, .95), h=brng.uniform(16, 24), seed=brng.randrange(10 ** 6)))

I = np.array(INST, float)
META['templates'] = TEMPLATES
META['inst'] = dict(n=len(I), n_decor=N_DECOR, tmpl=BIN.put(I[:, 0], np.uint8), f=BIN.put(I[:, 1:9], np.float32),
                    tint=BIN.put(np.clip(I[:, 9:12] * 127.5, 0, 255), np.uint8))
assert len(TEMPLATES) < 256

# ------------------------------------------------------------------ 오두막·빛줄기: build 를 가로채 배열을 얻는다
CAP = {}
class _CapBuf(orig['_e_Buf']):
    def build(s, ctx_, name, mats, shadow=True):
        if s.V: CAP[name] = (np.concatenate(s.V), np.concatenate(s.F), np.concatenate(s.C), np.concatenate(s.M))
        return None
g['_e_Buf'] = _CapBuf
_, _, cab_lights = g['_e_cabin'](ctx, {k: None for k in ('matte', 'glow', 'gloss', 'add')})
g['_e_shafts'](ctx, {'add': None})
g['_e_Buf'] = orig['_e_Buf']

def put_mesh(V, F, C, M=None, alpha=False):
    Vw, Fw, Cw, Mw = weld(V, F, C, M)
    a = np.clip(Cw[:, 3:4] * 255 + .5, 0, 255).astype(np.uint8) if alpha else (Mw.reshape(-1, 1).astype(np.uint8) if Mw is not None else np.full((len(Vw), 1), 255, np.uint8))
    return dict(nv=len(Vw), nt=len(Fw), pos=BIN.put(Vw, np.float32), col=BIN.put(np.concatenate([enc_col(Cw[:, :3]), a], 1), np.uint8),
                idx=BIN.put(Fw, np.uint16 if len(Vw) < 65536 else np.uint32))

V, F, C, M = CAP['Cabin']; M = np.array([MATTE, GLOW, GLOSS])[M]
# 면 재질 -> 정점 재질 (상자는 면마다 정점이 따로라 그대로 옮겨진다)
VM = np.zeros(len(V), np.int64); VM[F.ravel()] = np.repeat(M, 3)
META['cabin'] = put_mesh(V, F, C, VM)
V, F, C, M = CAP['CabinGlow']; META['cabin_glow'] = put_mesh(V, F, C, alpha=True)
V, F, C, M = CAP['Shafts']; C = C.copy(); C[:, 3] *= 4.0; META['shafts'] = put_mesh(V, F, C, alpha=True); META['shafts']['alpha_scale'] = .25
META['cabin_lights'] = [dict(name=o.name[3:], pos=list(o.location), energy=o.data.energy, color=list(o.data.color)) for o in cab_lights]
META['sun_dir'] = list(g['_E_SUN']); META['fog_color'] = list(g['_E_FOG'][:3]); META['warm_color'] = list(g['_E_WARM'][:3])

# ------------------------------------------------------------------ 밴
g['build_van'](ctx)
MUD = {'red': 1.0, 'tire': .45, 'bumper': .8}
VMATS = []; _vm = {}
def van_mat(m):
    if m.name not in _vm:
        b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); nm = m.name[len('FM_van_'):]
        def val(k):
            s = b.inputs[k]
            while s.is_linked:                                         # 진흙 Mix 노드: 깨끗한 쪽 값을 읽는다
                n = s.links[0].from_node; s = n.inputs[6 if n.data_type == 'RGBA' else 2]
            v = s.default_value; return list(v)[:3] if hasattr(v, '__len__') else float(v)
        _vm[m.name] = len(VMATS)
        VMATS.append(dict(name=nm, color=val('Base Color'), rough=val('Roughness'), metal=val('Metallic'), coat=val('Coat Weight'),
                          emit=val('Emission Color'), strength=val('Emission Strength'), mud=MUD.get(nm, 0.0)))
    return _vm[m.name]

def mesh_arrays(me):
    me.calc_loop_triangles(); nt = len(me.loop_triangles); nl = len(me.loops)
    cn = np.empty(nl * 3, np.float32); me.corner_normals.foreach_get('vector', cn); cn = cn.reshape(-1, 3)
    lv = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', lv)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    tl = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('loops', tl)
    tm = np.empty(nt, np.int32); me.loop_triangles.foreach_get('material_index', tm)
    gm = np.array([van_mat(m) for m in me.materials])[tm]
    return co[lv[tl]], cn[tl], np.repeat(gm, 3)

def pack(parts):
    P = np.concatenate([p[0] for p in parts]); Nn = np.concatenate([p[1] for p in parts]); Mi = np.concatenate([p[2] for p in parts])
    nq = np.clip(np.round(Nn * 127), -127, 127).astype(np.int64)
    key = np.concatenate([np.round(P * 50000).astype(np.int64), nq, Mi.reshape(-1, 1).astype(np.int64)], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    F = inv.reshape(-1, 3); F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    nm = np.concatenate([nq[first], Mi[first].reshape(-1, 1)], 1)
    return dict(nv=len(first), nt=len(F), pos=BIN.put(P[first], np.float32), nrm=BIN.put(nm, np.int8), idx=BIN.put(F, np.uint16 if len(first) < 65536 else np.uint32))

def decimated(ob, ratio, sharp):
    if ratio >= 1: return ob.data
    md = ob.modifiers.new('d', 'DECIMATE'); md.ratio = ratio
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg)); ob.modifiers.remove(md)
    me.set_sharp_from_angle(angle=math.radians(sharp)); return me

bpy.context.window.scene = sc
BODY = (('van_shell', .55, 50), ('van_trim', .28, 40), ('van_glass', .5, 40), ('van_lamps', .4, 50), ('van_tails', .35, 40),
        ('van_decal', .75, 30), ('van_rack', .3, 40), ('van_cargo', .3, 40), ('van_chassis', 1, 40))
van = {}
van['body'] = pack([mesh_arrays(bpy.data.objects['FM_' + n].data) for n, r, s in BODY])
van['body_lo'] = pack([mesh_arrays(decimated(bpy.data.objects['FM_' + n], r, s)) for n, r, s in BODY])
w = bpy.data.objects['FM_van_wheel_FR']
van['wheel'] = pack([mesh_arrays(w.data)]); van['wheel_lo'] = pack([mesh_arrays(decimated(w, .22, 40))])
van['materials'] = VMATS
van['wheel_pos'] = [list(p) for p in ctx.h['wheel_pos']]; van['wheel_radius'] = ctx.h['wheel_radius']
van['headlights'] = [dict(pos=list(o.location), rot=list(o.rotation_euler), energy=o.data.energy, color=list(o.data.color), angle=o.data.spot_size, blend=o.data.spot_blend) for o in ctx.h['headlights']]
META['van'] = van

# ------------------------------------------------------------------ 저장
os.makedirs(OUT, exist_ok=True)
raw = b''.join(BIN.parts); META['bin_size'] = len(raw)
with open(os.path.join(OUT, 'models.bin'), 'wb') as f:
    with gzip.GzipFile(fileobj=f, mode='wb', compresslevel=9, mtime=0) as z: z.write(raw)
json.dump(META, open(os.path.join(OUT, 'models.json'), 'w'), separators=(',', ':'))
def r5(o):
    return o
kinds = {}
for i in I[:, 0].astype(int): kinds[TEMPLATES[i]['kind']] = kinds.get(TEMPLATES[i]['kind'], 0) + TEMPLATES[i]['nt']
print('EXPORT templates', len(TEMPLATES), 'inst', len(I), 'decor', N_DECOR, 'tris by kind', kinds)
print('EXPORT van', {k: (v['nv'], v['nt']) for k, v in van.items() if isinstance(v, dict)}, 'cabin', META['cabin']['nt'])
print('EXPORT raw %.2f MB, gz %.2f MB, json %.1f KB' % (len(raw) / 1e6, os.path.getsize(os.path.join(OUT, 'models.bin')) / 1e6, os.path.getsize(os.path.join(OUT, 'models.json')) / 1e3))
