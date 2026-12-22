# -*- coding: utf-8 -*-
"""우돌이 배달 - 블렌더 뷰포트에서 바로 플레이하는 미니 게임 (Blender 5.x)

실행: blender -P forest_mail.py   또는   Scripting 탭에서 열고 ▶(Run Script)
조작: WASD/방향키 운전 · Space 브레이크 · Enter 시작 · R 재시작 · 1/2/3 품질 · 0 자동 품질 · Esc 종료
"""
import bpy, blf, gpu, math, os, random, sys, time
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion
from gpu_extras.batch import batch_for_shader

PREFIX = "FM_"          # 이 게임이 만드는 모든 데이터블록의 접두사
TIME_LIMIT = 80.0       # 제한 시간(초)
SEED = 7

# ------------------------------------------------------------------ 노이즈
def _hash2(ix, iy, seed):
    n = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 144269) & 0x7fffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0x7fffffff
    return ((n ^ (n >> 16)) & 0xffff) / 65535.0

def vnoise(x, y, seed=0):
    """0..1 값 노이즈 (numpy 배열/스칼라 모두 가능)"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ix = np.floor(x); iy = np.floor(y)
    fx = x - ix; fy = y - iy
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
    a = _hash2(ix, iy, seed); b = _hash2(ix + 1, iy, seed)
    c = _hash2(ix, iy + 1, seed); d = _hash2(ix + 1, iy + 1, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy

def fbm(x, y, seed=0, octaves=3):
    t = 0.0; amp = 0.5; tot = 0.0
    for o in range(octaves):
        t = t + amp * vnoise(np.asarray(x) * 2 ** o, np.asarray(y) * 2 ** o, seed + o * 17)
        tot += amp; amp *= 0.5
    return t / tot

def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

# ------------------------------------------------------------------ 길 · 지형 · 장애물
class Track:
    """장면과 물리가 함께 쓰는 유일한 기준 데이터. 단위: 1 = 약 1m(밴 길이 2.4)"""
    HALF_W = 1.9                       # 흙길 반폭
    X0, X1, Y0, Y1, RES = -42.0, 42.0, -30.0, 330.0, 0.4

    def __init__(self):
        y = np.linspace(-24, 312, 4000)
        fade = smoothstep(0, 25, y) * (1 - smoothstep(262, 285, y))
        x = fade * (13 * np.sin(y * 0.045) + 4.6 * np.sin(y * 0.108 + 1.0))
        seg = np.hypot(np.diff(x), np.diff(y)); s = np.concatenate([[0], np.cumsum(seg)])
        n = int(s[-1] / 0.5)
        self.S = np.linspace(0, s[-1], n)              # 호 길이 매개변수
        self.P = np.stack([np.interp(self.S, s, x), np.interp(self.S, s, y)], 1)
        t = np.gradient(self.P, axis=0); self.T = t / np.linalg.norm(t, axis=1)[:, None]
        self.N = np.stack([self.T[:, 1], -self.T[:, 0]], 1)   # 진행 방향의 오른쪽
        self.length = float(self.S[-1])
        self.s_start = float(np.interp(0.0, self.P[:, 1], self.S))
        self.s_goal = float(np.interp(286.0, self.P[:, 1], self.S))   # 오두막 앞 도착선
        self.cabin_pos = (0.0, 297.0)                                  # 오두막 중심(문은 -Y 쪽)
        self._build_puddles(); self._build_obstacles(); self._build_height()

    def at(self, s, lat=0.0):
        """호 길이 s, 오른쪽 오프셋 lat -> (x, y, 진행각). 진행각 0 = +Y, 반시계 양수"""
        i = np.interp(s, self.S, np.arange(len(self.S)))
        k = int(i); k1 = min(k + 1, len(self.S) - 1); f = i - k
        p = self.P[k] * (1 - f) + self.P[k1] * f
        n = self.N[k] * (1 - f) + self.N[k1] * f; t = self.T[k] * (1 - f) + self.T[k1] * f
        return float(p[0] + n[0] * lat), float(p[1] + n[1] * lat), math.atan2(-t[0], t[1])

    def locate(self, x, y, hint=None, window=30):
        """가장 가까운 길 위치 -> (s, 오른쪽 오프셋, 인덱스)"""
        lo, hi = (0, len(self.S)) if hint is None else (max(0, hint - window), min(len(self.S), hint + window))
        d = self.P[lo:hi] - (x, y)
        i = lo + int(np.argmin((d * d).sum(1)))
        v = np.array((x, y)) - self.P[i]
        return float(self.S[i] + v @ self.T[i]), float(v @ self.N[i]), i

    def _build_puddles(self):
        rng = random.Random(SEED); self.puddles = []
        s = self.s_start + 24
        while s < self.s_goal - 12:
            lat = rng.uniform(-0.7, 0.7); x, y, a = self.at(s, lat)
            self.puddles.append(dict(x=x, y=y, s=s, lat=lat, angle=a, rx=rng.uniform(1.0, 1.55),
                                     ry=rng.uniform(1.6, 2.9), level=0.0))   # rx 폭, ry 진행방향 반지름
            s += rng.uniform(19, 31)

    def _build_obstacles(self):
        """kind: white_mushroom, red_mushroom, rock, trunk / r 충돌 반지름, h 높이(지면 위)"""
        rng = random.Random(SEED + 1); obs = []
        def add(s, lat, r, kind, h):
            x, y, _ = self.at(s, lat)
            _, l2, _ = self.locate(x, y)
            if abs(l2) + 0.15 < abs(lat): return                # 굽은 길 안쪽에서 길을 침범하면 제외
            if math.hypot(x - self.cabin_pos[0], y - self.cabin_pos[1]) < 9: return
            if any(math.hypot(x - o['x'], y - o['y']) < r + o['r'] + 0.25 for o in obs): return
            obs.append(dict(x=x, y=y, s=s, lat=lat, r=r, kind=kind, h=h, seed=rng.randrange(10 ** 6)))
        # 길 위 장애물: 한쪽으로 치우치게 두어 항상 지나갈 틈이 있다
        s = self.s_start + 34; side = 1
        while s < self.s_goal - 14:
            if all(abs(s - p['s']) > p['ry'] + 2.5 for p in self.puddles):
                k = rng.choice(['rock', 'rock', 'red_mushroom', 'white_mushroom'])
                r = rng.uniform(.32, .5) if k == 'rock' else rng.uniform(.18, .26)
                add(s, side * rng.uniform(1.1, 1.6), r, k, r * 1.3 if k == 'rock' else rng.uniform(.8, 1.5))
                side = -side if rng.random() < .7 else side
                s += rng.uniform(13, 22)
            else: s += 2
        # 길가: 차 지붕 높이(1.7)를 넘는 거대 버섯, 이끼 바위
        s = self.s_start - 8
        while s < self.length - 6:
            for sd in (-1, 1):
                q = rng.random()
                if q < .30: add(s, sd * rng.uniform(2.7, 4.2), rng.uniform(.22, .34), 'white_mushroom', rng.uniform(1.5, 2.6))
                elif q < .55: add(s, sd * rng.uniform(2.8, 4.4), rng.uniform(.24, .38), 'red_mushroom', rng.uniform(1.3, 2.7))
                elif q < .85: add(s, sd * rng.uniform(3.0, 5.0), rng.uniform(.6, 1.3), 'rock', rng.uniform(.7, 1.7))
            s += rng.uniform(4.5, 7.5)
        # 곧은 나무줄기 (h는 줄기 높이, 화면 밖까지 솟음)
        for _ in range(420):
            add(rng.uniform(2, self.length - 2), rng.choice((-1, 1)) * rng.uniform(5.6, 24), rng.uniform(.45, .95),
                'trunk', rng.uniform(16, 24))
        self.obstacles = obs

    def _build_height(self):
        self.gx = np.arange(self.X0, self.X1 + 1e-6, self.RES); self.gy = np.arange(self.Y0, self.Y1 + 1e-6, self.RES)
        X, Y = np.meshgrid(self.gx, self.gy)                    # [iy, ix]
        D = np.empty_like(X); Lat = np.empty_like(X); Sg = np.empty_like(X)
        for j, yy in enumerate(self.gy):
            idx = np.nonzero(np.abs(self.P[:, 1] - yy) < 26)[0]
            dx = X[j][:, None] - self.P[idx, 0]; dy = yy - self.P[idx, 1]
            d2 = dx * dx + dy * dy; m = d2.argmin(1); k = idx[m]; r = np.arange(len(m))
            D[j] = np.sqrt(d2[r, m]); Sg[j] = self.S[k]
            Lat[j] = dx[r, m] * self.N[k, 0] + dy[m] * self.N[k, 1]
        base = 2.2 * fbm(X * .03, Y * .03, 3, 2) + .25 * fbm(X * .15, Y * .15, 5, 2)
        off = smoothstep(self.HALF_W, self.HALF_W + 2.2, D)
        bank = off * (.35 + .75 * fbm(X * .35, Y * .35, 9, 3)) + smoothstep(6, 26, D) * 3.2 * fbm(X * .07, Y * .07, 21, 2)
        rut = -.07 * np.exp(-((np.abs(Lat) - .62) / .25) ** 2)   # 바퀴 자국
        bump = .17 * (fbm(X * .55, Y * .55, 31, 2) - .5) + .07 * (vnoise(X * 1.2, Y * 1.2, 41) - .5)
        H = base + bank + (rut + bump) * (1 - off * .6)
        cd = np.hypot(X - self.cabin_pos[0], Y - self.cabin_pos[1])  # 오두막 마당은 평평하게
        yard = float(base[np.argmin(abs(self.gy - self.cabin_pos[1])), np.argmin(abs(self.gx - self.cabin_pos[0]))])
        H = H + (yard - H) * (1 - smoothstep(5.0, 9.5, cd)); self.yard_z = yard
        wet = np.zeros_like(H)
        for p in self.puddles:
            c, s = math.cos(-p['angle']), math.sin(-p['angle'])
            dx, dy = X - p['x'], Y - p['y']; u = dx * c - dy * s; v = dx * s + dy * c
            q = np.sqrt((u / p['rx']) ** 2 + (v / p['ry']) ** 2) + .35 * (vnoise(X * 1.1, Y * 1.1, 77) - .5)
            j, i = np.argmin(abs(self.gy - p['y'])), np.argmin(abs(self.gx - p['x']))
            p['level'] = float(base[j, i]) - .06
            shape = p['level'] + np.clip((q * q - 1) * .15, -.15, .10)
            H = H + (shape - H) * (1 - smoothstep(1.05, 1.75, q)); wet = np.maximum(wet, 1 - smoothstep(.9, 1.8, q))
        self.H = H; self.D = D; self.Lat = Lat; self.wet = wet; self.Sg = Sg

    def _bil(self, G, x, y):
        fx = min(max((x - self.X0) / self.RES, 0), len(self.gx) - 1.001); fy = min(max((y - self.Y0) / self.RES, 0), len(self.gy) - 1.001)
        i, j = int(fx), int(fy); u, v = fx - i, fy - j
        return float((G[j, i] * (1 - u) + G[j, i + 1] * u) * (1 - v) + (G[j + 1, i] * (1 - u) + G[j + 1, i + 1] * u) * v)

    def height(self, x, y): return self._bil(self.H, x, y)

    def heights(self, x, y):
        """배열용 지면 높이"""
        fx = np.clip((np.asarray(x) - self.X0) / self.RES, 0, len(self.gx) - 1.001); fy = np.clip((np.asarray(y) - self.Y0) / self.RES, 0, len(self.gy) - 1.001)
        i, j = fx.astype(int), fy.astype(int); u, v = fx - i, fy - j; G = self.H
        return (G[j, i] * (1 - u) + G[j, i + 1] * u) * (1 - v) + (G[j + 1, i] * (1 - u) + G[j + 1, i + 1] * u) * v

    def puddle_at(self, x, y):
        """(x,y)에 물이 있으면 (웅덩이 인덱스, 수심>0), 아니면 (None, 0)"""
        for i, p in enumerate(self.puddles):
            if abs(p['x'] - x) < 5 and abs(p['y'] - y) < 5 and math.hypot(p['x'] - x, p['y'] - y) < p['ry'] * 1.3:
                d = p['level'] - self.height(x, y)
                if d > 0: return i, d
        return None, 0.0

# ------------------------------------------------------------------ 공용 도우미
class Ctx:
    """모듈 사이에서 주고받는 핸들 모음"""
    def __init__(self, scene, track):
        self.scene = scene; self.track = track; self.coll = scene.collection
        self.h = {}                                             # 핸들 이름 -> 오브젝트/노드

def new_mesh_obj(ctx, name, verts, faces, mats=(), mat_idx=None, smooth=True, parent=None):
    """verts (N,3), faces: 같은 각수면 (F,k) 배열, 섞이면 리스트. 이름에 접두사가 자동으로 붙는다"""
    me = bpy.data.meshes.new(PREFIX + name)
    verts = np.asarray(verts, np.float32)
    if isinstance(faces, np.ndarray) and faces.ndim == 2:
        k = faces.shape[1]; me.vertices.add(len(verts)); me.vertices.foreach_set('co', verts.ravel())
        me.loops.add(faces.size); me.loops.foreach_set('vertex_index', faces.astype(np.int32).ravel())
        me.polygons.add(len(faces)); me.polygons.foreach_set('loop_start', np.arange(0, faces.size, k, dtype=np.int32))
        me.update(calc_edges=True)
    else:
        me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces]); me.update()
    for m in mats: me.materials.append(m)
    if mat_idx is not None: me.polygons.foreach_set('material_index', np.asarray(mat_idx, np.int32))
    if smooth: me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new(PREFIX + name, me); ctx.coll.objects.link(ob)
    if parent: ob.parent = parent
    return ob

def purge_previous():
    """이전 실행이 만든 데이터만 지운다(사용자 데이터는 건드리지 않음)"""
    for sc in [s for s in bpy.data.scenes if s.name.startswith(PREFIX)]:
        if len(bpy.data.scenes) > 1: bpy.data.scenes.remove(sc)
    for name in ('objects', 'meshes', 'curves', 'lights', 'cameras', 'materials', 'node_groups', 'worlds'):
        col = getattr(bpy.data, name)
        for d in [d for d in col if d.name.startswith(PREFIX)]: col.remove(d)
# ================================================================== 10_env : 안개 낀 숲 환경
_E_CHUNK = 20.0                                                   # 청크 길이(Y 방향)
_E_SUN = Vector((-0.66, 0.52, 0.54)).normalized()                 # 태양을 향하는 방향(왼쪽 앞 역광)

def _e_c(hexs, a=1.0):
    """'#rrggbb'(sRGB) -> 선형 RGBA"""
    v = [int(hexs[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    return np.array([((c + .055) / 1.055) ** 2.4 if c > .04045 else c / 12.92 for c in v] + [a])

_E_FOG = _e_c('#93b3aa'); _E_WARM = _e_c('#ffdc9c')

# ------------------------------------------------------------------ 노드 도우미
class _e_NT:
    """노드 트리를 짧게 쓰기 위한 도우미. 값 인자는 소켓이면 링크, 아니면 기본값"""
    def __init__(s, tree):
        s.t = tree; s.n = tree.nodes; s.l = tree.links
    def node(s, typ, **kw):
        n = s.n.new(typ)
        for k, v in kw.items(): setattr(n, k, v)
        return n
    def put(s, sock, v):
        if v is None: return
        if isinstance(v, bpy.types.NodeSocket): s.l.new(v, sock)
        elif hasattr(sock.default_value, '__len__'):
            v = tuple(v); n = len(sock.default_value)
            sock.default_value = (v + (1.0,))[:n] if len(v) < n else v[:n]
        else: sock.default_value = v
    def math(s, op, a, b=None, c=None, clamp=False):
        n = s.node('ShaderNodeMath', operation=op, use_clamp=clamp)
        s.put(n.inputs[0], a); s.put(n.inputs[1], b); s.put(n.inputs[2], c); return n.outputs[0]
    def mix(s, f, a, b, blend='MIX'):
        n = s.node('ShaderNodeMix', data_type='RGBA', blend_type=blend)
        s.put(n.inputs[0], f); s.put(n.inputs[6], a); s.put(n.inputs[7], b); return n.outputs[2]
    def ramp(s, x, lo, hi, a=0.0, b=1.0, smooth=True):
        n = s.node('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR', clamp=True)
        s.put(n.inputs[0], x); s.put(n.inputs[1], lo); s.put(n.inputs[2], hi); s.put(n.inputs[3], a); s.put(n.inputs[4], b)
        return n.outputs[0]
    def noise(s, vec, scale, detail=2.0, rough=.55, dim='3D', w=None):
        n = s.node('ShaderNodeTexNoise', noise_dimensions=dim)
        if vec is not None: s.put(n.inputs['Vector'], vec)
        s.put(n.inputs['Scale'], scale); s.put(n.inputs['Detail'], detail)
        s.put(n.inputs['Roughness'], rough)
        if w is not None: s.put(n.inputs['W'], w)
        return n
    def bump(s, height, strength, dist=.1):
        n = s.node('ShaderNodeBump'); s.put(n.inputs['Strength'], strength); s.put(n.inputs['Distance'], dist)
        s.put(n.inputs['Height'], height); return n.outputs[0]
    def bsdf(s, color, rough, normal=None, spec=None, **kw):
        n = s.node('ShaderNodeBsdfPrincipled')
        s.put(n.inputs['Base Color'], color); s.put(n.inputs['Roughness'], rough); s.put(n.inputs['Normal'], normal)
        if spec is not None: s.put(n.inputs['Specular IOR Level'], spec)
        for k, v in kw.items(): s.put(n.inputs[k], v)
        return n.outputs[0]
    def out(s, shader):
        n = s.node('ShaderNodeOutputMaterial'); s.l.new(shader, n.inputs['Surface']); return n

def _e_mat(name):
    m = bpy.data.materials.new(PREFIX + name)
    if m.node_tree is None: m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, _e_NT(m.node_tree)

def _e_fog_group():
    """값싼 거리 안개: 카메라 거리로 안개색 Emission 을 섞는다. 태양 쪽은 금빛으로 번진다"""
    g = bpy.data.node_groups.new(PREFIX + 'Fog', 'ShaderNodeTree')
    g.interface.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader')
    g.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    t = _e_NT(g); gi = t.node('NodeGroupInput'); go = t.node('NodeGroupOutput')
    dens = t.node('ShaderNodeValue', name='Density', label='Density'); dens.outputs[0].default_value = .03
    mx = t.node('ShaderNodeValue', name='Max', label='Max'); mx.outputs[0].default_value = .93
    cam = t.node('ShaderNodeCameraData'); geo = t.node('ShaderNodeNewGeometry')
    d = t.math('SUBTRACT', cam.outputs['View Distance'], 3.0)                       # 바로 앞은 맑게
    fac = t.math('MULTIPLY', t.math('SUBTRACT', 1.0, t.math('EXPONENT', t.math('MULTIPLY', t.math('MAXIMUM', d, 0.0), t.math('MULTIPLY', dens.outputs[0], -1.0)))), mx.outputs[0])
    dot = t.node('ShaderNodeVectorMath', operation='DOT_PRODUCT'); t.l.new(geo.outputs['Incoming'], dot.inputs[0])
    dot.inputs[1].default_value = tuple(-_E_SUN)
    glow = t.math('POWER', t.math('MAXIMUM', dot.outputs['Value'], 0.0), 2.5)
    col = t.mix(t.math('MULTIPLY', glow, .85), tuple(_E_FOG), tuple(_E_WARM))
    em = t.node('ShaderNodeEmission'); t.l.new(col, em.inputs[0])
    t.put(em.inputs[1], t.math('ADD', 1.0, t.math('MULTIPLY', glow, .9)))
    ms = t.node('ShaderNodeMixShader'); t.l.new(fac, ms.inputs[0]); t.l.new(gi.outputs[0], ms.inputs[1]); t.l.new(em.outputs[0], ms.inputs[2])
    t.l.new(ms.outputs[0], go.inputs[0])
    return g, dens, mx

def _e_add_fog(mat, group):
    """재질의 최종 셰이더와 출력 사이에 안개 그룹을 끼운다(이미 있으면 그대로)"""
    nt = mat.node_tree
    if nt is None: return
    for out in [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL']:
        sock = out.inputs['Surface']
        if not sock.is_linked: continue
        src = sock.links[0].from_socket
        if src.node.type == 'GROUP' and src.node.node_tree == group: continue
        gn = nt.nodes.new('ShaderNodeGroup'); gn.node_tree = group; gn.name = PREFIX + 'FogNode'
        nt.links.new(src, gn.inputs[0]); nt.links.new(gn.outputs[0], sock)

# ------------------------------------------------------------------ 재질
def _e_materials(ctx):
    M = {}
    # 지면: fm = (길까지 거리, 좌우 위치, 젖음), Col = 숲 바닥색
    m, t = _e_mat('Ground'); at = t.node('ShaderNodeAttribute', attribute_name='fm'); cf = t.node('ShaderNodeAttribute', attribute_name='Col')
    sep = t.node('ShaderNodeSeparateColor'); t.l.new(at.outputs['Color'], sep.inputs[0]); D, Lat, wet = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    pos = t.node('ShaderNodeNewGeometry').outputs['Position']
    n1 = t.noise(pos, .9, 3.0, .6).outputs[0]; n2 = t.noise(pos, 7.0, 2.0, .6).outputs[0]
    vor = t.node('ShaderNodeTexVoronoi'); t.l.new(pos, vor.inputs['Vector']); vor.inputs['Scale'].default_value = 3.6
    road = t.ramp(t.math('ADD', D, t.math('MULTIPLY', t.math('SUBTRACT', n1, .5), 1.5)), 2.2, 1.45)
    alat = t.math('ABSOLUTE', Lat)
    rut = t.ramp(t.math('ABSOLUTE', t.math('SUBTRACT', alat, .62)), .42, .12)
    mid = t.math('MULTIPLY', t.ramp(alat, .42, .08), t.ramp(n1, .42, .62))                # 가운데 풀 띠
    wetm = t.math('MAXIMUM', t.ramp(wet, .05, .7), t.math('MULTIPLY', t.ramp(n1, .5, .72), .75))
    wetm = t.math('MAXIMUM', wetm, t.math('MULTIPLY', rut, .45))
    dirt = t.mix(t.ramp(n2, .3, .7), tuple(_e_c('#7a5c3e')), tuple(_e_c('#a58660')))
    dirt = t.mix(wetm, dirt, tuple(_e_c('#3a2a1c')))
    dirt = t.mix(t.math('MULTIPLY', mid, .8), dirt, tuple(_e_c('#5d7a2c')))
    vcol = t.node('ShaderNodeSeparateColor'); t.l.new(vor.outputs['Color'], vcol.inputs[0])
    peb = t.math('MULTIPLY', t.ramp(vor.outputs['Distance'], .3, .12), t.ramp(vcol.outputs[0], .5, .58))
    stone = t.mix(vcol.outputs[1], tuple(_e_c('#6f6a62')), tuple(_e_c('#b3aa9a')))
    dirt = t.mix(peb, dirt, stone)
    col = t.mix(road, cf.outputs['Color'], dirt)
    col = t.mix(t.math('MULTIPLY', t.ramp(n2, .35, .75), .35), col, (0.02, 0.018, 0.012, 1), 'MULTIPLY')
    rough = t.math('SUBTRACT', .92, t.math('MULTIPLY', t.math('MULTIPLY', wetm, road), .72))
    h = t.math('ADD', t.math('MULTIPLY', n2, .5), t.math('MULTIPLY', t.math('MULTIPLY', peb, road), .9))
    t.out(t.bsdf(col, rough, t.bump(h, .55, .08), spec=.5)); M['ground'] = m
    # 정점색 재질들
    def vc(name, rough, spec=.4, noise=None, leaf=0.0, emit=0.0):
        m, t = _e_mat(name); a = t.node('ShaderNodeAttribute', attribute_name='Col'); col = a.outputs['Color']; nrm = None
        if noise:
            tc = t.node('ShaderNodeNewGeometry').outputs['Position']; mp = t.node('ShaderNodeMapping'); t.l.new(tc, mp.inputs[0])
            mp.inputs['Scale'].default_value = noise
            n = t.noise(mp.outputs[0], 1.0, 3.0, .65).outputs[0]
            col = t.mix(t.ramp(n, .25, .75, .0, 1.0, False), t.mix(1.0, col, (.42, .40, .38, 1), 'MULTIPLY'), t.mix(1.0, col, (1.35, 1.3, 1.25, 1), 'MULTIPLY'))
            nrm = t.bump(n, .7, .06)
        if emit:
            e = t.node('ShaderNodeEmission'); t.l.new(col, e.inputs[0]); e.inputs[1].default_value = emit; sh = e.outputs[0]
        else:
            sh = t.bsdf(col, rough, nrm, spec=spec)
            if leaf:                                           # 역광에 비치는 잎
                tr = t.node('ShaderNodeBsdfTranslucent'); t.l.new(t.mix(1.0, col, (1.4, 1.32, .85, 1), 'MULTIPLY'), tr.inputs[0])
                ms = t.node('ShaderNodeMixShader'); ms.inputs[0].default_value = leaf
                t.l.new(sh, ms.inputs[1]); t.l.new(tr.outputs[0], ms.inputs[2]); sh = ms.outputs[0]
        t.out(sh); return m
    M['bark'] = vc('Bark', .9, .25, noise=(5.0, 5.0, .45))
    M['rock'] = vc('Rock', .85, .35, noise=(2.2, 2.2, 2.2))
    M['matte'] = vc('Matte', .7, .3)
    M['gloss'] = vc('Gloss', .28, .6)
    M['leaf'] = vc('Leaf', .55, .35, leaf=.42)
    M['glow'] = vc('Glow', .5, emit=11.0)
    # 웅덩이: 젖은 갈색(얕은 곳)~어두운 청록(깊은 곳) 바탕 + 하늘·나무줄기 비침 + 부드러운 잔물결(4D 노이즈의 W = 시간)
    m, t = _e_mat('Water'); geo = t.node('ShaderNodeNewGeometry'); pos = geo.outputs['Position']
    tv = t.node('ShaderNodeValue', name='Ripple', label='Ripple'); tv.outputs[0].default_value = 0.0
    w1 = t.noise(pos, 3.2, 1.0, .5, '4D', t.math('MULTIPLY', tv.outputs[0], .45)).outputs[0]
    nrm = t.bump(w1, .3, .06)
    dep = t.node('ShaderNodeAttribute', attribute_name='Col').outputs['Fac']
    body = t.mix(t.ramp(dep, .1, .95), tuple(_e_c('#4a3a26')), tuple(_e_c('#18302b')))
    # 거짓 반사(품질과 무관하게 같은 모습): 반사 방향의 차분한 하늘빛, 방위각에 따라 어두운 나무줄기 줄. 잔물결에 살짝 일렁인다
    inc = t.node('ShaderNodeSeparateXYZ'); t.l.new(geo.outputs['Incoming'], inc.inputs[0])
    az = t.math('ADD', t.math('ARCTAN2', inc.outputs['Y'], inc.outputs['X']), t.math('MULTIPLY', t.math('SUBTRACT', w1, .5), .07))
    trunk = t.ramp(t.noise(None, 11.0, 0.0, .5, '1D', az).outputs[0], .40, .56)
    rv = t.node('ShaderNodeCombineXYZ'); t.put(rv.inputs[0], t.math('MULTIPLY', inc.outputs['X'], -1.0)); t.put(rv.inputs[1], t.math('MULTIPLY', inc.outputs['Y'], -1.0)); t.put(rv.inputs[2], inc.outputs['Z'])
    dot = t.node('ShaderNodeVectorMath', operation='DOT_PRODUCT'); t.l.new(rv.outputs[0], dot.inputs[0]); dot.inputs[1].default_value = tuple(_E_SUN)
    glow = t.math('POWER', t.math('MAXIMUM', dot.outputs['Value'], 0.0), 3.0)
    sky = t.mix(t.math('MULTIPLY', glow, .7), tuple(_E_FOG * np.array([.5, .6, .62, 1])), tuple(_E_WARM * np.array([.75, .75, .75, 1])))
    refl = t.mix(t.math('MULTIPLY', trunk, .88), sky, tuple(_e_c('#16201a')))
    em = t.node('ShaderNodeEmission'); t.l.new(refl, em.inputs[0]); em.inputs[1].default_value = 1.0
    lw = t.node('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = .25; t.l.new(nrm, lw.inputs['Normal'])
    wat = t.bsdf(body, .12, nrm, spec=.3)
    fr = t.math('MULTIPLY', t.ramp(lw.outputs['Fresnel'], .03, .6, .12, .8, False), t.ramp(dep, 0.0, .5, .45, 1.0))   # 얕은 가장자리는 바닥이 비친다
    ms = t.node('ShaderNodeMixShader'); t.l.new(fr, ms.inputs[0]); t.l.new(wat, ms.inputs[1]); t.l.new(em.outputs[0], ms.inputs[2])
    # 물가: 깊이에 노이즈를 더해 들쭉날쭉하게 사라지게(격자 모양 물가를 감춘다)
    edge = t.ramp(t.math('ADD', dep, t.math('MULTIPLY', t.math('SUBTRACT', t.noise(pos, 4.5, 2.0, .6).outputs[0], .5), .5)), .06, .2)
    tp = t.node('ShaderNodeBsdfTransparent'); m2 = t.node('ShaderNodeMixShader'); t.l.new(edge, m2.inputs[0]); t.l.new(tp.outputs[0], m2.inputs[1]); t.l.new(ms.outputs[0], m2.inputs[2]); ms = m2
    t.out(ms.outputs[0]); M['water'] = m; ripple = tv
    # 가산 혼합(빛줄기·빛 번짐): 정점색 rgb*a, 카메라 가까이에서는 옅어진다
    m, t = _e_mat('Add'); a = t.node('ShaderNodeAttribute', attribute_name='Col'); cam = t.node('ShaderNodeCameraData')
    st = t.node('ShaderNodeValue', name='Strength', label='Strength'); st.outputs[0].default_value = 1.0
    e = t.node('ShaderNodeEmission'); t.l.new(a.outputs['Color'], e.inputs[0])
    t.put(e.inputs[1], t.math('MULTIPLY', t.math('MULTIPLY', a.outputs['Alpha'], st.outputs[0]), t.ramp(cam.outputs['View Distance'], 2.0, 9.0)))
    tp = t.node('ShaderNodeBsdfTransparent'); ad = t.node('ShaderNodeAddShader'); t.l.new(e.outputs[0], ad.inputs[0]); t.l.new(tp.outputs[0], ad.inputs[1])
    t.out(ad.outputs[0]); m.surface_render_method = 'BLENDED'; m.use_transparency_overlap = True
    try: m.use_transparent_shadow = True
    except Exception: pass
    M['add'] = m; M['add_strength'] = st
    return M, ripple

# ------------------------------------------------------------------ 메시 도우미
class _e_Buf:
    """삼각형 버퍼 (청크 하나)"""
    def __init__(s): s.V = []; s.F = []; s.C = []; s.M = []; s.n = 0
    def add(s, v, f, c, m):
        v = np.asarray(v, np.float32).reshape(-1, 3); c = np.asarray(c, np.float32)
        if c.ndim == 1: c = np.tile(c, (len(v), 1))
        s.V.append(v); s.F.append(np.asarray(f, np.int32) + s.n); s.C.append(c)
        s.M.append(np.full(len(f), m, np.int32)); s.n += len(v)
    def build(s, ctx, name, mats, shadow=True):
        if not s.V: return None
        ob = new_mesh_obj(ctx, name, np.concatenate(s.V), np.concatenate(s.F), mats, np.concatenate(s.M))
        ca = ob.data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.concatenate(s.C).ravel())
        ob.visible_shadow = shadow
        return ob

def _e_chunk(y): return np.clip(((np.asarray(y) - Track.Y0) / _E_CHUNK).astype(int), 0, int((Track.Y1 - Track.Y0) / _E_CHUNK) - 1)

def _e_tube(P, R, n, col, caps=(True, True), ph=0.0):
    """중심선 P(m,3)을 따라 반지름 R(m,) 또는 (m,n)인 관 -> (V,F,C)"""
    P = np.asarray(P, float); m = len(P)
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
    ref = np.zeros(3); ref[int(np.argmin(np.abs(T.mean(0))))] = 1.0
    A = np.cross(T, ref); A /= np.linalg.norm(A, axis=1)[:, None] + 1e-9; B = np.cross(T, A)
    ang = ph + np.arange(n) * 2 * math.pi / n
    R = np.asarray(R, float); R = R[:, None] if R.ndim == 1 else R
    V = (P[:, None, :] + (np.cos(ang)[None, :, None] * A[:, None, :] + np.sin(ang)[None, :, None] * B[:, None, :]) * R[..., None]).reshape(-1, 3)
    col = np.asarray(col, float)
    C = np.broadcast_to(col if col.ndim == 3 else (col[:, None, :] if col.ndim == 2 else col[None, None, :]), (m, n, 4)).reshape(-1, 4)
    i = np.arange(m - 1)[:, None] * n; k = np.arange(n)[None, :]; a = i + k; b = i + (k + 1) % n
    F = [np.stack([a, b, b + n], -1).reshape(-1, 3), np.stack([a, b + n, a + n], -1).reshape(-1, 3)]
    Vs = [V]; Cs = [C]; nv = m * n
    for end, on in ((0, caps[0]), (m - 1, caps[1])):
        if not on: continue
        Vs.append(P[end][None]); Cs.append(C[end * n:end * n + n].mean(0)[None]); kk = np.arange(n)
        F.append(np.stack([np.full(n, nv), end * n + kk, end * n + (kk + 1) % n], -1)); nv += 1
    return np.concatenate(Vs), np.concatenate(F), np.concatenate(Cs)

_e_ico_cache = {}
def _e_ico(level):
    """정이십면체 분할 구 -> (단위 정점, 삼각형)"""
    if level in _e_ico_cache: return _e_ico_cache[level]
    t = (1 + 5 ** .5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        cache = {}; nf = []
        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                p = v[a] + v[b]; v.append(p / np.linalg.norm(p)); cache[key] = len(v) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a); nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    _e_ico_cache[level] = (np.array(v), np.array(f, np.int32)); return _e_ico_cache[level]

def _e_lump(seed, level, amp, freq=1.6):
    """울퉁불퉁한 덩어리의 반지름 배율 (정점별)"""
    d, f = _e_ico(level); o = seed * 7.31
    n = (vnoise(d[:, 0] * freq + o, d[:, 1] * freq + o * .7, 3) + vnoise(d[:, 1] * freq - o, d[:, 2] * freq + o * 1.3, 5)
         + vnoise(d[:, 2] * freq + o * .4, d[:, 0] * freq - o, 9)) / 3
    return d, f, 1 + amp * (n - .5) * 2

def _e_place(bufs, tmpl, x, y, z, rz, sc, mat, tint=None, sz=None):
    """템플릿 (V,F,C)를 여러 위치에 복제해 청크 버퍼에 넣는다"""
    V0, F0, C0 = tmpl; n = len(V0); ci = _e_chunk(y); sz = sc if sz is None else sz
    for c in np.unique(ci):
        k = np.nonzero(ci == c)[0]; K = len(k); cs = np.cos(rz[k])[:, None]; sn = np.sin(rz[k])[:, None]
        vx = V0[None, :, 0] * sc[k, None]; vy = V0[None, :, 1] * sc[k, None]; vz = V0[None, :, 2] * sz[k, None]
        V = np.stack([vx * cs - vy * sn + x[k, None], vx * sn + vy * cs + y[k, None], vz + z[k, None]], -1).reshape(-1, 3)
        F = (F0[None] + (np.arange(K) * n)[:, None, None]).reshape(-1, 3)
        C = np.broadcast_to(C0[None], (K, n, 4))
        if tint is not None: C = C * tint[k][:, None, :]
        bufs[int(c)].add(V, F, C.reshape(-1, 4), mat)

def _e_join(parts):
    """[(V,F,C),...] -> (V,F,C)"""
    Vs, Fs, Cs, n = [], [], [], 0
    for v, f, c in parts:
        v = np.asarray(v, float).reshape(-1, 3); c = np.asarray(c, float)
        if c.ndim == 1: c = np.tile(c, (len(v), 1))
        Vs.append(v); Fs.append(np.asarray(f, np.int32) + n); Cs.append(c); n += len(v)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs)

def _e_tris(P, C):
    """공유 정점 없는 삼각형들 P(k,3,3), C(k,3,4)"""
    P = np.asarray(P, float); return P.reshape(-1, 3), np.arange(len(P) * 3, dtype=np.int32).reshape(-1, 3), np.asarray(C, float).reshape(-1, 4)

def _e_box(c, s, col, rz=0.0, shade=True):
    """평평한 음영의 상자. c 중심, s 크기"""
    hx, hy, hz = s[0] / 2, s[1] / 2, s[2] / 2
    q = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz], [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]])
    cs, sn = math.cos(rz), math.sin(rz); q = np.stack([q[:, 0] * cs - q[:, 1] * sn, q[:, 0] * sn + q[:, 1] * cs, q[:, 2]], 1) + np.asarray(c, float)
    fs = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)]; sh = (.86, .93, 1.0, .9, 1.08, .7)
    V = []; C = []; col = np.asarray(col, float)
    for f, k in zip(fs, sh):
        V += [q[f[0]], q[f[1]], q[f[2]], q[f[0]], q[f[2]], q[f[3]]]
        cc = col.copy(); cc[:3] *= k if shade else 1.0; C += [cc] * 6
    return np.array(V), np.arange(36, dtype=np.int32).reshape(-1, 3), np.array(C)

def _e_bil(tr, G, x, y):
    fx = np.clip((np.asarray(x) - tr.X0) / tr.RES, 0, len(tr.gx) - 1.001); fy = np.clip((np.asarray(y) - tr.Y0) / tr.RES, 0, len(tr.gy) - 1.001)
    i, j = fx.astype(int), fy.astype(int); u, v = fx - i, fy - j
    return (G[j, i] * (1 - u) + G[j, i + 1] * u) * (1 - v) + (G[j + 1, i] * (1 - u) + G[j + 1, i + 1] * u) * v

# ------------------------------------------------------------------ 지형
def _e_terrain(ctx, M):
    tr = ctx.track; X, Y = np.meshgrid(tr.gx, tr.gy); H = tr.H; ny, nx = H.shape
    cd = np.hypot(X - tr.cabin_pos[0], Y - tr.cabin_pos[1])
    Dv = np.minimum(tr.D + smoothstep(290.5, 295, Y) * 12, cd - 2.4)         # 오두막 마당은 다진 흙
    Lat = tr.Lat * (1 - smoothstep(287, 291, Y))
    n1 = fbm(X * .12, Y * .12, 51, 3); n2 = fbm(X * .5, Y * .5, 52, 3); n3 = vnoise(X * 1.7, Y * 1.7, 53)
    col = _e_c('#30261a')[None, None, :3] * (1 - n2[..., None]) + _e_c('#6e4f2c')[None, None, :3] * n2[..., None]
    moss = smoothstep(.45, .66, n1 * .65 + n3 * .35)[..., None]; col = col * (1 - moss) + _e_c('#34521a')[None, None, :3] * moss
    br = (smoothstep(.5, .75, n2) * moss[..., 0] * .8)[..., None]; col = col * (1 - br) + _e_c('#6c8a2e')[None, None, :3] * br
    verge = ((1 - smoothstep(2.0, 5.5, tr.D)) * .5 * (.4 + .6 * n3))[..., None]; col = col * (1 - verge) + _e_c('#4f7426')[None, None, :3] * verge
    col = col * (.8 + .4 * n3[..., None])
    gy_, gx_ = np.gradient(H, tr.RES); nr = np.stack([-gx_, -gy_, np.ones_like(H)], -1); nr /= np.linalg.norm(nr, axis=-1)[..., None]
    fm = np.stack([Dv, Lat, tr.wet, np.ones_like(H)], -1); col4 = np.concatenate([col, np.ones_like(H)[..., None]], -1)
    objs = []
    def make(name, step, j0, j1, sel, dz):
        js = np.arange(j0, min(j1, ny - 1) + 1, step); is_ = np.arange(0, nx, step)
        if len(js) < 2: return
        JJ, II = np.meshgrid(js, is_, indexing='ij'); nyy, nxx = JJ.shape
        Dq = tr.D[JJ, II]; q = np.stack([Dq[:-1, :-1], Dq[:-1, 1:], Dq[1:, 1:], Dq[1:, :-1]], -1)
        keep = sel(q.min(-1), q.max(-1)).ravel()
        a = (np.arange(nyy - 1)[:, None] * nxx + np.arange(nxx - 1)[None, :]).ravel()[keep]
        if not len(a): return
        F = np.stack([a, a + 1, a + nxx + 1, a + nxx], 1); used, inv = np.unique(F, return_inverse=True); F = inv.reshape(-1, 4)
        jj = JJ.ravel()[used]; ii = II.ravel()[used]
        V = np.stack([X[jj, ii], Y[jj, ii], H[jj, ii] + dz], 1)
        ob = new_mesh_obj(ctx, name, V, F, [M['ground']])
        me = ob.data
        me.color_attributes.new('fm', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', fm[jj, ii].astype(np.float32).ravel())
        me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', col4[jj, ii].astype(np.float32).ravel())
        try: me.normals_split_custom_set_from_vertices(nr[jj, ii].tolist())
        except Exception: pass
        objs.append(ob)
    rows = int(round(_E_CHUNK / tr.RES))
    for c, j0 in enumerate(range(0, ny - 1, rows)):                      # 길 주변: 물리와 같은 격자
        make('Ground_%02d' % c, 1, j0, j0 + rows, lambda lo, hi: lo < 13.0, 0.0)
    for c, j0 in enumerate(range(0, ny - 1, rows * 3)):                  # 먼 곳: 성긴 격자
        make('GroundFar_%02d' % c, 2, j0, j0 + rows * 3, lambda lo, hi: hi > 11.5, -0.05)
    return objs

# ------------------------------------------------------------------ 웅덩이 수면
def _e_puddles(ctx, M):
    """수면: 지형 격자에서 수위보다 낮고 웅덩이 중심과 이어진 칸만 덮는다(떨어진 물 조각이 생기지 않게)"""
    tr = ctx.track; out = []; H = tr.H; ny, nx = H.shape
    for i, p in enumerate(tr.puddles):
        lv = p['level']; R = int((max(p['rx'], p['ry']) * 1.9) / tr.RES) + 2
        ic = int(round((p['x'] - tr.X0) / tr.RES)); jc = int(round((p['y'] - tr.Y0) / tr.RES))
        i0, i1 = max(ic - R, 0), min(ic + R, nx - 1); j0, j1 = max(jc - R, 0), min(jc + R, ny - 1)
        sub = H[j0:j1 + 1, i0:i1 + 1]; low = sub < lv; sj, si = jc - j0, ic - i0
        if not low[sj, si]:
            jj, ii = np.nonzero(low)
            if not len(jj): out.append(new_mesh_obj(ctx, 'Puddle_%02d' % i, np.zeros((3, 3)), np.array([[0, 1, 2]], np.int32), [M['water']])); continue
            k = int(np.argmin((jj - sj) ** 2 + (ii - si) ** 2)); sj, si = int(jj[k]), int(ii[k])
        comp = np.zeros_like(low); comp[sj, si] = True
        while True:                                                  # 중심에서 번져 나가기(8방향)
            g = comp.copy()
            g[1:, :] |= comp[:-1, :]; g[:-1, :] |= comp[1:, :]; g[:, 1:] |= comp[:, :-1]; g[:, :-1] |= comp[:, 1:]
            g[1:, 1:] |= comp[:-1, :-1]; g[:-1, :-1] |= comp[1:, 1:]; g[1:, :-1] |= comp[:-1, 1:]; g[:-1, 1:] |= comp[1:, :-1]
            g &= low
            if (g == comp).all(): break
            comp = g
        q = comp[:-1, :-1] | comp[:-1, 1:] | comp[1:, 1:] | comp[1:, :-1]   # 물에 닿는 칸(나머지 꼭짓점은 지형 아래로 숨는다)
        mm, nn = sub.shape; a = (np.arange(mm - 1)[:, None] * nn + np.arange(nn - 1)[None, :])[q]
        F = np.stack([a, a + 1, a + nn + 1, a + nn], 1); used, inv = np.unique(F, return_inverse=True); F = inv.reshape(-1, 4)
        jj, ii = used // nn, used % nn
        dx = tr.gx[i0 + ii] - p['x']; dy = tr.gy[j0 + jj] - p['y']; c, s = math.cos(-p['angle']), math.sin(-p['angle'])
        V = np.stack([dx * c - dy * s, dx * s + dy * c, np.zeros(len(dx))], 1)
        ob = new_mesh_obj(ctx, 'Puddle_%02d' % i, V, F, [M['water']])
        dep = np.clip((lv - sub[jj, ii]) / .14, 0, 1)                  # 얕은 가장자리 0 .. 깊은 곳 1
        ob.data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.stack([dep, dep, dep, np.ones(len(dep))], 1).astype(np.float32).ravel())
        ob.location = (p['x'], p['y'], lv); ob.rotation_euler = (0, 0, p['angle']); ob.visible_shadow = False
        out.append(ob)
    return out

# ------------------------------------------------------------------ 장애물 시각물
def _e_trunk(o):
    rng = random.Random(o['seed']); r, h = o['r'], o['h']; n = 12
    z = np.array([-.7, 0, .18, .45, .9, 1.7, 3.2, 6, 10, 15, h]); m = len(z)
    rad = r * (.72 + .28 * np.exp(-np.maximum(z, 0) / .45)) * (1 - .32 * np.clip(z / h, 0, 1)) / 1.06
    ang = np.arange(n) * 2 * math.pi / n; ph = rng.uniform(0, 6.28); lob = rng.choice((4, 5, 6))
    R = rad[:, None] * (1 + .10 * np.exp(-np.maximum(z, 0) / .4)[:, None] * np.cos(lob * ang + ph)[None, :])
    lean = rng.uniform(0, .018); la = rng.uniform(0, 6.28)
    P = np.stack([o['x'] + z * lean * math.cos(la), o['y'] + z * lean * math.sin(la), z], 1)
    sd = o['seed'] % 997
    nz = vnoise(ang[None, :] * 2.2 + sd, z[:, None] * .22 + sd * .3, 11)
    base = _e_c('#3b2d22')[None, None, :] * (1 - nz[..., None]) + _e_c('#6b5a49')[None, None, :] * nz[..., None]
    # 밑동과 그늘진 쪽에 이끼
    side = .5 + .5 * np.cos(ang - math.atan2(-_E_SUN.y, -_E_SUN.x))[None, :]
    mk = np.clip(np.exp(-np.maximum(z, 0)[:, None] / (.5 + 1.6 * side)) * (.5 + .9 * vnoise(ang[None, :] * 1.7 + sd, z[:, None] * .6, 13)), 0, 1)
    C = base * (1 - mk[..., None]) + _e_c('#4e7420')[None, None, :] * mk[..., None]; C[..., 3] = 1
    return _e_tube(P, R, n, C, caps=(False, True))

def _e_rock(o, tr):
    rng = random.Random(o['seed']); r, h = o['r'], o['h']
    d, f, k = _e_lump(o['seed'] % 991, 2, .2, 1.5 + rng.random())
    ax = rng.uniform(.82, 1.0); rz = rng.uniform(0, 3.14); cs, sn = math.cos(rz), math.sin(rz)
    px = d[:, 0] * k * r; py = d[:, 1] * k * r * ax
    hmax = np.hypot(px, py).max(); px *= r / hmax; py *= r / hmax
    cz = h * .28; zz = d[:, 2] * k; zz = zz / zz.max() * (h - cz)
    V = np.stack([o['x'] + px * cs - py * sn, o['y'] + px * sn + py * cs, tr.height(o['x'], o['y']) + cz + zz], 1)
    sd = o['seed'] % 983
    n1 = vnoise(d[:, 0] * 2.3 + sd, d[:, 1] * 2.3 + d[:, 2] * 1.7, 21); n2 = vnoise(d[:, 0] * 5 + sd, d[:, 2] * 5 + d[:, 1] * 3, 23)
    col = _e_c('#5a5852')[None, :] * (1 - n1[:, None]) + _e_c('#8d887c')[None, :] * n1[:, None]
    big = min(1.0, .45 + r * .6)                                  # 큰 바위일수록 이끼가 많다
    mk = smoothstep(.15, .5, d[:, 2] + (n2 - .5) * .7 + (n1 - .5) * .5) * big
    moss = _e_c('#3f6a1c')[None, :] * (1 - n2[:, None]) + _e_c('#86a637')[None, :] * n2[:, None]
    col = col * (1 - mk[:, None]) + moss * mk[:, None]; col[:, 3] = 1
    return V, f, col

def _e_mushroom(o, tr, red):
    """(자루·주름 부분, 갓 부분) 두 묶음을 돌려준다. 갓 꼭대기 = 지면 + h"""
    rng = random.Random(o['seed']); r, h = o['r'], o['h']; z0 = tr.height(o['x'], o['y'])
    Rc = min(r * 2.7, r + .42, h * .46) * rng.uniform(.92, 1.05)
    hc = Rc * (rng.uniform(.62, .8) if red else rng.uniform(.85, 1.1))
    zs = h - hc * .9                                                # 자루 끝(갓 속)
    t = np.linspace(0, 1, 8); bend = rng.uniform(-.06, .06) * h; ba = rng.uniform(0, 6.28)
    off = bend * np.sin(t * math.pi) * .5
    P = np.stack([o['x'] + off * math.cos(ba), o['y'] + off * math.sin(ba), z0 - .12 + t * (zs + .12)], 1)
    rs = r * (.42 + .58 * np.exp(-t * 6.0)) * (1 - .1 * t)
    white = _e_c('#e6dec9'); cream = _e_c('#d8cba9')
    sc = white[None, :] * (1 - .4 * np.exp(-t * 5))[:, None] * np.array([1, .97, .9, 1])[None, :] ** np.exp(-t * 5)[:, None]; sc[:, 3] = 1
    if not red: sc = sc * np.array([1, .99, .96, 1])
    parts_s = [_e_tube(P, rs, 10, sc, caps=(False, False))]
    cx, cy = o['x'], o['y']
    # 턱받이
    zk = zs * rng.uniform(.62, .72); rk = float(np.interp(zk / max(zs, .01), t, rs)); zk += z0
    Pk = np.array([[cx, cy, zk + .03], [cx, cy, zk], [cx, cy, zk - .22 * r], [cx, cy, zk - .5 * r]])
    parts_s.append(_e_tube(Pk, np.array([rk * 1.02, rk * 1.3, rk * 1.6, rk * (1.85 if red else 1.7)]), 10, cream, caps=(False, False)))
    # 갓: 위쪽 돔 + 말린 테두리 + 아래 주름
    n = 18; a = np.linspace(0, math.pi / 2, 7)
    if red: pr = Rc * np.sin(a) ** .9; pz = hc * np.cos(a) ** 1.15
    else: pr = Rc * (np.sin(a) ** 1.25 * .93 + .07 * a / (math.pi / 2)); pz = hc * (np.cos(a) ** .8 * .9 + .1 * (1 - a / (math.pi / 2)) ** 3)
    pr[0] = Rc * .02
    zb = h - hc                                                      # 갓 밑면 높이
    prof_r = np.concatenate([pr, [Rc * .985, Rc * .9]]); prof_z = np.concatenate([pz, [-hc * .07, -hc * .02]]) + zb
    tilt = rng.uniform(0, .10); ta = rng.uniform(0, 6.28)
    Pc = np.stack([np.full(len(prof_r), cx), np.full(len(prof_r), cy), z0 + prof_z], 1)
    ang = np.arange(n) * 2 * math.pi / n
    if red:
        top = _e_c('#c9200f'); rim = _e_c('#e2531a'); k = (np.arange(len(prof_r)) / (len(pr) - 1)).clip(0, 1) ** 3
        cc = top[None, :] * (1 - k[:, None]) + rim[None, :] * k[:, None]
        cc = cc[:, None, :] * (.9 + .2 * vnoise(ang[None, :] * 2 + o['seed'] % 97, np.arange(len(prof_r))[:, None] * .7, 31))[..., None]
    else:
        top = _e_c('#a37d4f'); body = _e_c('#e7dfca'); k = np.exp(-(np.arange(len(prof_r)) / 1.6) ** 2)
        cc = body[None, :] * (1 - k[:, None]) + top[None, :] * k[:, None]
        sp = vnoise(ang[None, :] * 3 + o['seed'] % 97, np.arange(len(prof_r))[:, None] * 1.3, 33)   # 옅은 비늘 무늬
        cc = cc[:, None, :] * (1 - .22 * smoothstep(.55, .8, sp))[..., None]
    cc = np.array(cc); cc[..., 3] = 1
    cap = _e_tube(Pc[::-1], prof_r[::-1], n, cc[::-1], caps=(False, True))
    # 주름(밑면): 테두리에서 자루까지, 칸마다 밝기 교차
    rt = float(rs[-1]) * 1.05
    Pg = np.array([[cx, cy, z0 + zb - hc * .02], [cx, cy, z0 + zb + hc * .12], [cx, cy, z0 + zb + hc * .2]])
    gcol = (_e_c('#e6d8b4') if red else _e_c('#d9c3a4'))[None, None, :] * (np.where(np.arange(n * 2) % 2 == 0, 1.0, .62))[None, :, None] * np.array([1., .85, .7])[:, None, None]
    gcol = np.array(gcol); gcol[..., 3] = 1
    gill = _e_tube(Pg, np.array([Rc * .9, Rc * .5, rt]), n * 2, gcol, caps=(False, False))
    parts_s.append(gill)
    parts_c = [cap]
    if red:                                                         # 흰 반점: 갓 표면에 얹은 작은 돔
        ns = rng.randint(13, 20); spot = _e_c('#f6f1e4'); Vs = []; Fs = []; nv = 0
        for i in range(ns):
            aa = math.acos(rng.uniform(.12, .97)); pa = rng.uniform(0, 6.28); sz = Rc * rng.uniform(.07, .14) * (1.25 - .5 * aa / 1.57)
            def surf(a_, p_):
                rr = Rc * math.sin(a_) ** .9; return np.array([cx + rr * math.cos(p_), cy + rr * math.sin(p_), z0 + zb + hc * math.cos(a_) ** 1.15])
            c0 = surf(aa, pa); e1 = surf(min(aa + .05, 1.55), pa) - c0; e1 /= np.linalg.norm(e1) + 1e-9
            e2 = surf(aa, pa + .05) - c0; e2 /= np.linalg.norm(e2) + 1e-9; nn = np.cross(e2, e1); nn /= np.linalg.norm(nn) + 1e-9
            if nn[2] < 0: nn = -nn
            ring = [c0 + (e1 * math.cos(q) + e2 * math.sin(q)) * sz * rng.uniform(.9, 1.1) - nn * sz * .2 for q in np.arange(9) * .698]
            Vs += [c0 + nn * sz * .3] + ring; Fs += [(nv, nv + 1 + q, nv + 1 + (q + 1) % 9) for q in range(9)]; nv += 10
        parts_c.append((np.array(Vs), np.array(Fs, np.int32), spot))
    Vc, Fc, Cc = _e_join(parts_c)
    if tilt:                                                        # 갓을 살짝 기울인다(꼭대기 높이는 유지)
        ax = np.array([math.cos(ta), math.sin(ta)]); dxy = Vc[:, :2] - (cx, cy); Vc[:, 2] += (dxy @ ax) * tilt
        Vc[:, 2] += (z0 + h) - Vc[:, 2].max()
    Vs_, Fs_, Cs_ = _e_join(parts_s)
    return (Vs_, Fs_, Cs_), (Vc, Fc, Cc)

# ------------------------------------------------------------------ 장식 템플릿
def _e_fern_tmpl(rng, nfr, nst, L):
    P = []; C = []; dk = _e_c('#2f6a1e'); lt = _e_c('#8ab83a')
    for j in range(nfr):
        ph = 2 * math.pi * j / nfr + rng.uniform(-.3, .3); e0 = rng.uniform(.95, 1.35); Lf = L * rng.uniform(.75, 1.1)
        ds = Lf / nst; r = 0.0; z = 0.0; pts = []; dr = rng.uniform(.5, .9)
        for i in range(nst + 1):
            tt = i / nst; pit = e0 - (e0 + dr) * tt ** 1.25
            pts.append((r, z, pit)); r += math.cos(pit) * ds; z += math.sin(pit) * ds
        rad = np.array([math.cos(ph), math.sin(ph), 0]); side = np.array([-math.sin(ph), math.cos(ph), 0]); up = np.array([0, 0, 1.0])
        tone = rng.uniform(.8, 1.15); lw = Lf * rng.uniform(.26, .34)
        for i in range(1, nst + 1):
            tt = i / nst; r0, z0, pit = pts[i - 1]; r1, z1, _ = pts[i]
            a = rad * r0 + up * z0; b = rad * (r0 + (r1 - r0) * .92) + up * (z0 + (z1 - z0) * .92)
            T = (b - a) / (np.linalg.norm(b - a) + 1e-9)
            ll = lw * min(1.0, tt * 3.2) * (1.02 - tt) ** .75 + .012
            cb = (dk * (1 - tt * .5) + lt * tt * .5) * tone; ct = (dk * .35 + lt * .65) * tone
            for sgn in (-1, 1):
                tip = (a + b) / 2 + side * sgn * ll + T * ll * .45 - up * ll * .22
                P.append([a, b, tip]); C.append([cb, cb, ct])
    return _e_tris(P, C)

def _e_grass_tmpl(rng, nb, hgt, col_a, col_b):
    P = []; C = []
    for j in range(nb):
        ph = rng.uniform(0, 6.28); lean = rng.uniform(.1, .75); hh = hgt * rng.uniform(.55, 1.1); w = hgt * rng.uniform(.035, .06) + .008
        o = np.array([math.cos(ph), math.sin(ph), 0]) * rng.uniform(0, .12 * hgt); d = np.array([math.cos(ph), math.sin(ph), 0])
        s = np.array([-math.sin(ph), math.cos(ph), 0]); up = np.array([0, 0, 1.0])
        p0 = o; p1 = o + d * lean * hh * .25 + up * hh * .55; p2 = o + d * lean * hh * .75 + up * hh * (1 - lean * .25)
        tone = rng.uniform(.8, 1.2); ca = col_a * tone; cb = (col_a + col_b) / 2 * tone; cc = col_b * tone
        P += [[p0 - s * w, p0 + s * w, p1 - s * w * .8], [p0 + s * w, p1 + s * w * .8, p1 - s * w * .8], [p1 - s * w * .8, p1 + s * w * .8, p2]]
        C += [[ca, ca, cb], [ca, cb, cb], [cb, cb, cc]]
    return _e_tris(P, C)

def _e_foxtail_tmpl(rng):
    """강아지풀 한 포기: 가는 줄기 + 휘어 늘어진 털 이삭 + 긴 잎. 높이 약 1.9, +X 쪽으로 휜다"""
    h = rng.uniform(1.65, 2.1); bend = rng.uniform(.5, 1.0)
    stem_c = _e_c('#a89a5c'); sp_c = _e_c('#cbb98c'); br_c = _e_c('#eee3c4'); leaf_a = _e_c('#5f7f2e'); leaf_b = _e_c('#b9b266')
    # 중심선: 위로 갈수록 +X 로 휘고 이삭은 더 숙인다
    pit = math.pi / 2 - .05; p = np.zeros(3); pts = [p.copy()]; n_st = 7; n_sp = 8; Ls = h * .8; Lp = h * rng.uniform(.2, .26)
    for i in range(n_st):
        pit -= bend * .09 * (i / n_st) * 2; p = p + np.array([math.cos(pit), 0, math.sin(pit)]) * Ls / n_st; pts.append(p.copy())
    for i in range(n_sp):
        pit -= bend * .22; p = p + np.array([math.cos(pit), 0, math.sin(pit)]) * Lp / n_sp; pts.append(p.copy())
    pts = np.array(pts); stem = pts[:n_st + 1]; spk = pts[n_st:]
    parts = [_e_tube(stem, np.linspace(.02, .011, n_st + 1), 3, stem_c, caps=(False, False))]
    u = np.linspace(0, 1, n_sp + 1); rsp = .078 * np.sin(np.clip(u * 1.08 + .06, 0, 1) * math.pi) ** .6 * (1 - .35 * u) + .006
    parts.append(_e_tube(spk, rsp, 5, sp_c, caps=(False, True)))
    # 털: 이삭 표면에서 끝 쪽으로 비스듬히 뻗는 가는 삼각형
    T = np.gradient(spk, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    P3 = []; C3 = []
    for i in range(n_sp):
        for k in range(8):
            a = rng.uniform(0, 6.28); side = np.array([0.0, math.sin(a), math.cos(a)])
            nrm = side - T[i] * (side @ T[i]); nrm /= np.linalg.norm(nrm) + 1e-9
            c0 = spk[i] + (spk[i + 1] - spk[i]) * rng.random(); ln = rng.uniform(.12, .19) * (1 - .3 * u[i])
            b0 = c0 + nrm * rsp[i] * .6; tip = b0 + nrm * ln * .75 + T[i] * ln * .7
            w = np.cross(nrm, T[i]) * .008
            P3.append([b0 - w, b0 + w, tip]); C3.append([sp_c, sp_c, br_c])
    parts.append(_e_tris(P3, C3))
    for j in range(rng.randint(2, 3)):                               # 긴 잎
        a = rng.uniform(0, 6.28); d = np.array([math.cos(a), math.sin(a), 0]); s = np.array([-math.sin(a), math.cos(a), 0])
        zb = h * rng.uniform(.08, .3); ll = h * rng.uniform(.4, .62); w = .035; P3 = []; C3 = []; q = []
        for i in range(5):
            tt = i / 4; q.append(np.array([0, 0, zb]) + d * ll * (.55 * tt + .25 * tt * tt) + np.array([0, 0, 1.0]) * ll * (.85 * tt - .75 * tt * tt))
        for i in range(4):
            w0 = w * (1 - (i / 4) ** 1.5); w1 = w * (1 - ((i + 1) / 4) ** 1.5); c0 = leaf_a * (1 - i / 4) + leaf_b * (i / 4); c1 = leaf_a * (1 - (i + 1) / 4) + leaf_b * ((i + 1) / 4)
            P3.append([q[i] - s * w0, q[i] + s * w0, q[i + 1] - s * w1]); C3.append([c0, c0, c1])
            if i < 3: P3.append([q[i] + s * w0, q[i + 1] + s * w1, q[i + 1] - s * w1]); C3.append([c0, c1, c1])
        parts.append(_e_tris(P3, C3))
    return _e_join(parts)

def _e_shroomlet_tmpl(rng, cap_col):
    h = rng.uniform(.6, 1.0); rc = rng.uniform(.38, .55); rs_ = rng.uniform(.07, .1)
    st = _e_tube(np.array([[0, 0, -.1], [0, 0, h * .5], [0, 0, h * .8]]), np.array([rs_ * 1.3, rs_, rs_ * .9]), 6, _e_c('#e9dfc6'), caps=(False, False))
    a = np.linspace(0, math.pi / 2, 4); pr = np.concatenate([rc * np.sin(a), [rc * .75]]); pr[0] = .01; pz = np.concatenate([h * .72 + (h * .28) * np.cos(a), [h * .76]])
    cc = np.stack([cap_col * (1.15 - .3 * i / 4) for i in range(5)]); cc[4] = _e_c('#d8c9a2'); cc[:, 3] = 1
    cp = _e_tube(np.stack([np.zeros(5), np.zeros(5), pz], 1)[::-1], pr[::-1], 8, cc[::-1], caps=(False, True))
    return _e_join([st, cp])

def _e_scatter(tr, rng, n, lo, hi, power=1.0, clear=.25, trunk_clear=.1, min_wet=None):
    """길에서 lo..hi 떨어진 곳에 n개를 뿌린다 -> x, y, z, 길까지 거리"""
    i = rng.integers(0, len(tr.S), n); lat = (lo + (hi - lo) * rng.random(n) ** power) * rng.choice((-1.0, 1.0), n)
    x = tr.P[i, 0] + tr.N[i, 0] * lat; y = tr.P[i, 1] + tr.N[i, 1] * lat
    ok = (x > tr.X0 + 1) & (x < tr.X1 - 1) & (y > tr.Y0 + 1) & (y < tr.Y1 - 1)
    d = _e_bil(tr, tr.D, x, y); ok &= np.abs(d - np.abs(lat)) < .35                      # 굽은 길 안쪽으로 접히는 점 제외
    ok &= np.hypot(x - tr.cabin_pos[0], y - tr.cabin_pos[1]) > 5.2
    ok &= ~((np.abs(x - tr.cabin_pos[0]) < 2.2) & (y > 285) & (y < 296))               # 오두막 앞마당 길
    if min_wet is not None: ok &= _e_bil(tr, tr.wet, x, y) < min_wet
    ox = np.array([o['x'] for o in tr.obstacles]); oy = np.array([o['y'] for o in tr.obstacles])
    orr = np.array([o['r'] + (trunk_clear if o['kind'] == 'trunk' else clear) for o in tr.obstacles])
    for a in range(0, n, 2000):
        sl = slice(a, a + 2000); dd = np.hypot(x[sl, None] - ox[None, :], y[sl, None] - oy[None, :]) - orr[None, :]
        ok[sl] &= dd.min(1) > 0
    x, y, d = x[ok], y[ok], d[ok]
    return x, y, tr.heights(x, y), d

# ------------------------------------------------------------------ 식생·장애물 채우기
def _e_props(ctx, M):
    tr = ctx.track; nch = int((tr.Y1 - tr.Y0) / _E_CHUNK); bufs = [_e_Buf() for _ in range(nch)]
    mats = [M['bark'], M['rock'], M['matte'], M['gloss'], M['leaf']]; BARK, ROCK, MATTE, GLOSS, LEAF = range(5)
    rng = np.random.default_rng(SEED + 5); prng = random.Random(SEED + 6)
    for o in tr.obstacles:
        b = bufs[int(_e_chunk(o['y']))]
        if o['kind'] == 'trunk':
            V, F, C = _e_trunk(o); V[:, 2] += tr.height(o['x'], o['y']); b.add(V, F, C, BARK)
        elif o['kind'] == 'rock':
            b.add(*_e_rock(o, tr), ROCK)
        else:
            s, c = _e_mushroom(o, tr, o['kind'] == 'red_mushroom'); b.add(*s, MATTE); b.add(*c, GLOSS)
    brng = random.Random(SEED + 7)                                   # 길 끝 너머·출발점 뒤 배경 나무(차가 닿지 않는 곳)
    for _ in range(46):
        back = brng.random() < .25
        o = dict(x=brng.uniform(-30, 30), y=brng.uniform(-29, -25.5) if back else brng.uniform(313.5, 328), r=brng.uniform(.45, .95), h=brng.uniform(16, 24), seed=brng.randrange(10 ** 6))
        V, F, C = _e_trunk(o); V[:, 2] += tr.height(o['x'], o['y']); bufs[int(_e_chunk(o['y']))].add(V, F, C, BARK)
    one = lambda n: np.ones(n)
    def tint(n, lo=.8, hi=1.15, warm=.0):
        k = rng.uniform(lo, hi, n); w = rng.uniform(-warm, warm, n); return np.stack([k * (1 + w), k, k * (1 - w), one(n)], 1)
    # 강아지풀: 길가에 무리지어, 길 쪽으로는 휘지 않게
    fox = [_e_foxtail_tmpl(prng) for _ in range(7)]
    cx, cy, cz, cd = _e_scatter(tr, rng, 460, 2.25, 6.5, 2.2, clear=.3)
    k = rng.integers(3, 6, len(cx)); idx = np.repeat(np.arange(len(cx)), k); n = len(idx)
    x = cx[idx] + rng.normal(0, .28, n); y = cy[idx] + rng.normal(0, .28, n); d = _e_bil(tr, tr.D, x, y); ok = d > 2.15
    x, y, d = x[ok], y[ok], d[ok]; n = len(x); z = tr.heights(x, y) - .03
    lat_s = np.sign(_e_bil(tr, tr.Lat, x, y)); si = np.clip(np.searchsorted(tr.S, _e_bil(tr, tr.Sg, x, y)), 0, len(tr.S) - 1)
    outa = np.arctan2(tr.N[si, 1] * lat_s, tr.N[si, 0] * lat_s)                                   # 길 바깥 방향
    rz = outa + rng.uniform(-1.9, 1.9, n); sc = rng.uniform(.72, 1.25, n); var = rng.integers(0, len(fox), n); tn = tint(n, .85, 1.12, .05)
    for v in range(len(fox)):
        m = var == v; _e_place(bufs, fox[v], x[m], y[m], z[m], rz[m], sc[m], LEAF, tn[m])
    # 고사리 (가까이는 크고 촘촘, 멀리는 간단)
    fb = [_e_fern_tmpl(prng, prng.randint(8, 10), 13, prng.uniform(1.2, 1.5)) for _ in range(5)]
    fs = [_e_fern_tmpl(prng, 6, 7, prng.uniform(1.0, 1.3)) for _ in range(4)]
    for tm, (cnt, lo, hi, pw, s0, s1) in ((fb, (900, 2.9, 11, 1.7, .7, 1.25)), (fs, (900, 6, 26, 1.3, .8, 1.6))):
        x, y, z, d = _e_scatter(tr, rng, cnt, lo, hi, pw, clear=.2); n = len(x)
        rz = rng.uniform(0, 6.28, n); sc = rng.uniform(s0, s1, n); var = rng.integers(0, len(tm), n); tn = tint(n, .75, 1.2, .08)
        for v in range(len(tm)):
            m = var == v; _e_place(bufs, tm[v], x[m], y[m], z[m] - .04, rz[m], sc[m], LEAF, tn[m])
    # 풀 포기: 길가·숲 바닥·길 가운데
    ga = [_e_grass_tmpl(prng, 11, 1.0, _e_c('#3d6f1f'), _e_c('#a3bf45')) for _ in range(5)]
    gd = [_e_grass_tmpl(prng, 9, 1.0, _e_c('#7f7a3a'), _e_c('#d7c98c')) for _ in range(3)]
    for tm, (cnt, lo, hi, pw, s0, s1, wet) in ((ga, (3600, 1.95, 9, 1.8, .28, .75, None)), (gd, (1300, 2.0, 7, 1.5, .4, .95, None)),
                                                 (ga, (900, 0.0, .34, 1.0, .1, .2, .05)), (ga, (1500, 9, 30, 1.0, .5, 1.1, None))):
        x, y, z, d = _e_scatter(tr, rng, cnt, lo, hi, pw, clear=.05, min_wet=wet); n = len(x)
        rz = rng.uniform(0, 6.28, n); sc = rng.uniform(s0, s1, n); var = rng.integers(0, len(tm), n); tn = tint(n, .8, 1.2, .06)
        for v in range(len(tm)):
            m = var == v; _e_place(bufs, tm[v], x[m], y[m], z[m] - .02, rz[m], sc[m], LEAF, tn[m])
    # 작은 버섯 무리
    sm = [_e_shroomlet_tmpl(prng, _e_c(h)) for h in ('#b5522a', '#d9b98a', '#c9200f', '#efe7d2', '#8a5a34', '#e0902f')]
    cx, cy, cz, cd = _e_scatter(tr, rng, 330, 2.1, 10, 1.6, clear=.15)
    k = rng.integers(2, 7, len(cx)); idx = np.repeat(np.arange(len(cx)), k); n = len(idx)
    x = cx[idx] + rng.normal(0, .22, n); y = cy[idx] + rng.normal(0, .22, n); ok = _e_bil(tr, tr.D, x, y) > 2.0; x, y = x[ok], y[ok]; n = len(x)
    var = np.repeat(rng.integers(0, len(sm), len(cx)), k)[ok]; sc = rng.uniform(.14, .42, n); rz = rng.uniform(0, 6.28, n); z = tr.heights(x, y)
    tn = tint(n, .9, 1.1); szz = sc * rng.uniform(.8, 1.5, n)
    for v in range(len(sm)):
        m = var == v; _e_place(bufs, sm[v], x[m], y[m], z[m], rz[m], sc[m], GLOSS, tn[m], sz=szz[m])
    # 자갈(길 위)·잔돌(길가)·이끼 덩이
    for (lvl, cnt, lo, hi, pw, s0, s1, flat, mat, ca, cb, wet) in ((0, 2000, 0, 2.3, 1.0, .025, .085, .6, ROCK, '#6f6a60', '#b5ad9c', .3),
                                                                 (1, 420, 1.5, 3.2, 1.0, .09, .2, .6, ROCK, '#5f5c55', '#9a948a', .2),
                                                                 (1, 480, 2.0, 12, 1.5, .15, .4, .34, ROCK, '#3a6119', '#7f9f33', None)):
        tms = []
        for q in range(5):
            dd, ff, kk = _e_lump(prng.randrange(999), lvl, .22, 1.4); V = dd * kk[:, None]; V[:, 2] *= flat
            w = vnoise(dd[:, 0] * 3 + q, dd[:, 1] * 3 + dd[:, 2], 41); C = _e_c(ca)[None, :] * (1 - w[:, None]) + _e_c(cb)[None, :] * w[:, None]; C[:, 3] = 1
            tms.append((V, ff, C))
        x, y, z, d = _e_scatter(tr, rng, cnt, lo, hi, pw, clear=.02, min_wet=wet); n = len(x)
        rz = rng.uniform(0, 6.28, n); sc = rng.uniform(s0, s1, n); var = rng.integers(0, 5, n); tn = tint(n, .75, 1.2, .05)
        for v in range(5):
            m = var == v; _e_place(bufs, tms[v], x[m], y[m], z[m] + sc[m] * flat * .15, rz[m], sc[m], mat, tn[m])
    return [b.build(ctx, 'Props_%02d' % i, mats) for i, b in enumerate(bufs)]

# ------------------------------------------------------------------ 오두막
def _e_cabin(ctx, M):
    tr = ctx.track; cx, cy = tr.cabin_pos; z0 = tr.yard_z; rng = random.Random(SEED + 9)
    b = _e_Buf(); MATTE, GLOW, GLOSS = 0, 1, 2
    W, Dp, lr, nl = 4.6, 3.6, .15, 8; fy = cy - Dp / 2; wall_h = .32 + nl * lr * 2      # 앞벽 y, 벽 높이
    stone = lambda: _e_c(rng.choice(('#77736a', '#8a857a', '#66625b', '#938c7e')))
    wood = lambda k=1.0: _e_c(rng.choice(('#6b4a2e', '#7a5636', '#5e4027', '#70502f'))) * np.array([k, k, k, 1])
    for i in range(9):                                               # 돌 기초
        for sx, sy, ln, ax in ((0, -1, W, 0), (0, 1, W, 0), (-1, 0, Dp, 1), (1, 0, Dp, 1)):
            t = (i + .5) / 9 - .5
            c = (cx + (t * ln if ax == 0 else sx * W / 2), cy + (sy * Dp / 2 if ax == 0 else t * ln), z0 + .12)
            b.add(*_e_box(c, (ln / 9 + .02 if ax == 0 else .5, .5 if ax == 0 else ln / 9 + .02, .42), stone(), rng.uniform(-.05, .05)), MATTE)
    b.add(*_e_box((cx, cy, z0 + .2), (W - .2, Dp - .2, .3), _e_c('#3a2c1e')), MATTE)
    for i in range(nl):                                              # 통나무 벽(모서리 엇갈림)
        zc = z0 + .32 + lr + i * lr * 2
        for sy in (-1, 1):
            P = np.array([[cx - W / 2 - .28, cy + sy * Dp / 2, zc], [cx, cy + sy * Dp / 2, zc], [cx + W / 2 + .28, cy + sy * Dp / 2, zc]])
            b.add(*_e_tube(P, np.full(3, lr * 1.04), 8, wood(rng.uniform(.85, 1.1)), caps=(True, True), ph=.39), MATTE)
        for sx in (-1, 1):
            P = np.array([[cx + sx * W / 2, cy - Dp / 2 - .28, zc + lr], [cx + sx * W / 2, cy, zc + lr], [cx + sx * W / 2, cy + Dp / 2 + .28, zc + lr]])
            b.add(*_e_tube(P, np.full(3, lr * 1.04), 8, wood(rng.uniform(.85, 1.1)), caps=(True, True), ph=.39), MATTE)
    zt = z0 + wall_h + lr; pitch = math.radians(42); ov = .55; hw = W / 2 + ov; rh = hw * math.tan(pitch)
    for sy in (-1, 1):                                               # 박공(세로 널)
        nb = 14
        for i in range(nb):
            u0 = -W / 2 + W * i / nb; u1 = u0 + W / nb; um = (u0 + u1) / 2; hh = max(.05, (W / 2 - abs(um)) * math.tan(pitch) + .25)
            b.add(*_e_box((cx + um, cy + sy * (Dp / 2), zt + hh / 2 - .1), (W / nb - .01, .09, hh), wood(rng.uniform(.9, 1.15))), MATTE)
    # 지붕: 너와 줄 + 이끼
    rows = 9; ry0 = cy - Dp / 2 - .5; ry1 = cy + Dp / 2 + .5; slope = hw / math.cos(pitch)
    for sx in (-1, 1):
        for r in range(rows):
            for c in range(7):
                u = (r + .5) / rows; v0 = ry0 + (ry1 - ry0) * c / 7
                px = cx + sx * (hw - u * hw); pz = zt - .28 + u * rh + .14
                mossy = rng.random() < (.5 if sx < 0 else .25) * (1.2 - u)
                col = _e_c(rng.choice(('#4f6f24', '#6f8f30', '#40601e'))) if mossy else _e_c(rng.choice(('#4a3526', '#5a4130', '#3f2d20', '#65492f')))
                V, F, C = _e_box((0, 0, 0), (slope / rows * 1.18, (ry1 - ry0) / 7 - .015, .07), col)
                a = -sx * pitch; ca, sa = math.cos(a), math.sin(a); xx = V[:, 0] * ca - V[:, 2] * sa; zz = V[:, 0] * sa + V[:, 2] * ca
                V = np.stack([xx + px, V[:, 1] + v0 + (ry1 - ry0) / 14 + rng.uniform(-.02, .02), zz + pz + rng.uniform(0, .025)], 1)
                b.add(V, F, C, MATTE)
    b.add(*_e_tube(np.array([[cx, ry0 - .05, zt - .28 + rh + .2], [cx, cy, zt - .28 + rh + .2], [cx, ry1 + .05, zt - .28 + rh + .2]]), np.full(3, .11), 6, _e_c('#3f2d20')), MATTE)
    # 굴뚝
    chx, chy = cx + 1.25, cy + .6
    for i in range(9):
        b.add(*_e_box((chx + rng.uniform(-.02, .02), chy + rng.uniform(-.02, .02), z0 + 2.6 + i * .3), (.72, .72, .31), stone(), rng.uniform(-.06, .06)), MATTE)
    b.add(*_e_box((chx, chy, z0 + 2.6 + 9 * .3 - .08), (.9, .9, .14), _e_c('#55514a')), MATTE)
    # 문·창
    yf = fy - lr - .03; warm = np.array([1.0, .62, .22, 1.0]); warm2 = np.array([1.0, .78, .42, 1.0])
    b.add(*_e_box((cx, yf, z0 + .32 + .98), (1.0, .08, 1.96), _e_c('#7c3f22')), MATTE)
    for i in range(4): b.add(*_e_box((cx - .36 + i * .24, yf - .03, z0 + .32 + .95), (.21, .04, 1.84), _e_c('#8f4a26') * np.array([rng.uniform(.85, 1.1)] * 3 + [1])), MATTE)
    b.add(*_e_box((cx, yf - .06, z0 + .32 + 1.45), (.42, .03, .42), warm2, shade=False), GLOW)
    b.add(*_e_box((cx, yf - .08, z0 + .32 + 1.45), (.46, .03, .04), _e_c('#5a2f18')), MATTE); b.add(*_e_box((cx, yf - .08, z0 + .32 + 1.45), (.04, .03, .46), _e_c('#5a2f18')), MATTE)
    b.add(*_e_box((cx + .36, yf - .09, z0 + .32 + .95), (.07, .07, .07), _e_c('#d9b25a')), GLOSS)
    b.add(*_e_box((cx, yf - .02, z0 + .32 + 2.02), (1.2, .12, .12), _e_c('#4a3020')), MATTE)
    def window(px, py, pz, w, h, along_x=True):
        s = (lambda a, b_, c: (a, b_, c)) if along_x else (lambda a, b_, c: (b_, a, c))
        b.add(*_e_box((px, py, pz), s(w, .05, h), warm, shade=False), GLOW)
        fr = _e_c('#e9dcc0'); t = .07; o = .035 * (-1 if (py < cy if along_x else px < cx) else 1)
        ox, oy = (0, o) if along_x else (o, 0)
        for dx, dz, ww, hh in ((0, h / 2, w + t * 2, t), (0, -h / 2, w + t * 2.6, t * 1.3), (-w / 2, 0, t, h), (w / 2, 0, t, h), (0, 0, t * .6, h), (0, 0, w, t * .6)):
            c = (px + (dx if along_x else 0) + ox, py + (0 if along_x else dx) + oy, pz + dz)
            b.add(*_e_box(c, s(ww, .06, hh), fr), MATTE)
        for sd in (-1, 1):                                           # 덧문
            c = (px + (sd * (w / 2 + .2) if along_x else 0) + ox * .5, py + (0 if along_x else sd * (w / 2 + .2)) + oy * .5, pz)
            b.add(*_e_box(c, s(.3, .05, h + .1), _e_c('#3f6b4a')), MATTE)
    window(cx - 1.42, yf, z0 + 1.62, .78, .86); window(cx + 1.42, yf, z0 + 1.62, .78, .86)
    window(cx - W / 2 - lr - .03, cy, z0 + 1.62, .9, .86, False); window(cx + W / 2 + lr + .03, cy - .5, z0 + 1.62, .9, .86, False)
    b.add(*_e_box((cx, cy - Dp / 2 - .02, zt + .75), (.5, .06, .5), warm2, shade=False), GLOW)       # 다락 창
    # 현관: 데크, 기둥, 처마, 계단, 등
    py0 = fy - 1.25
    for i in range(6): b.add(*_e_box((cx - 1.25 + i * .5, fy - .68, z0 + .26), (.47, 1.3, .09), wood(rng.uniform(.9, 1.15))), MATTE)
    for sx in (-1, 1):
        b.add(*_e_tube(np.array([[cx + sx * 1.3, py0 + .08, z0], [cx + sx * 1.3, py0 + .08, z0 + 1.2], [cx + sx * 1.3, py0 + .08, z0 + 2.35]]), np.full(3, .075), 6, wood(.9)), MATTE)
    for i in range(5):
        u = i / 4; b.add(*_e_box((cx, fy - .15 - u * 1.2, z0 + 2.82 - u * .5), (3.3, .36, .07), _e_c(rng.choice(('#4a3526', '#5a4130', '#4f6f24')))), MATTE)
    b.add(*_e_box((cx, py0 + .08, z0 + 2.3), (2.9, .1, .1), wood(.85)), MATTE)
    b.add(*_e_box((cx, py0 - .28, z0 + .12), (1.5, .5, .2), stone(), .03), MATTE); b.add(*_e_box((cx + .05, py0 - .72, z0 + .04), (1.2, .5, .14), stone(), -.05), MATTE)
    lx, ly, lz = cx + .78, fy - .32, z0 + 2.05
    b.add(*_e_box((lx, ly, lz), (.16, .16, .22), np.array([1.0, .7, .3, 1]), shade=False), GLOW)
    b.add(*_e_box((lx, ly, lz + .15), (.22, .22, .05), _e_c('#2a2a2a')), MATTE); b.add(*_e_box((lx, ly, lz - .13), (.2, .2, .04), _e_c('#2a2a2a')), MATTE)
    b.add(*_e_box((lx, ly + .14, lz + .2), (.04, .3, .04), _e_c('#2a2a2a')), MATTE)
    # 장작 더미
    for r in range(4):
        for i in range(6 - r):
            px = cx - W / 2 - .55; pyy = cy - 1.2 + i * .25 + r * .125; pz = z0 + .12 + r * .22
            b.add(*_e_tube(np.array([[px - .35, pyy, pz], [px, pyy, pz], [px + .35, pyy, pz]]), np.full(3, .115), 6, wood(1.1), caps=(True, True)), MATTE)
    # 우편함
    mx, my = cx + 2.05, cy - 5.6; mz = tr.height(mx, my)
    b.add(*_e_tube(np.array([[mx, my, mz - .2], [mx, my, mz + .6], [mx, my, mz + 1.05]]), np.full(3, .055), 6, wood(.9)), MATTE)
    b.add(*_e_tube(np.array([[mx, my - .3, mz + 1.22], [mx, my, mz + 1.22], [mx, my + .3, mz + 1.22]]), np.full(3, .17), 10, _e_c('#c22a1c'), caps=(True, True)), GLOSS)
    b.add(*_e_box((mx, my, mz + 1.1), (.34, .6, .1), _e_c('#a82214')), GLOSS)
    b.add(*_e_box((mx - .185, my + .1, mz + 1.36), (.02, .04, .3), _e_c('#f0c23a')), GLOSS); b.add(*_e_box((mx - .185, my + .16, mz + 1.46), (.02, .16, .1), _e_c('#f0c23a')), GLOSS)
    b.add(*_e_box((mx, my - .31, mz + 1.22), (.2, .015, .13), _e_c('#f3ecd9')), MATTE)
    ob = b.build(ctx, 'Cabin', [M['matte'], M['glow'], M['gloss']])
    # 따뜻한 불빛
    lights = []
    for name, loc, en, rad in (('PorchLight', (lx, ly - .25, lz - .1), 140, .12), ('WindowLight', (cx, fy - 2.2, z0 + 1.9), 200, .8)):
        ld = bpy.data.lights.new(PREFIX + name, 'POINT'); ld.energy = en; ld.color = (1.0, .62, .28); ld.shadow_soft_size = rad
        ld.use_shadow = name == 'PorchLight'
        ld.specular_factor = .25 if name == 'PorchLight' else 0.0        # 젖은 마당에 흰 얼룩(반사광)이 생기지 않게
        lo = bpy.data.objects.new(PREFIX + name, ld); lo.location = loc; ctx.coll.objects.link(lo); lights.append(lo)
    # 창·등 빛 번짐(가산 원판, 앞쪽을 향함)
    hb = _e_Buf()
    for px, pz, rr, al in ((cx - 1.42, z0 + 1.62, 1.5, .5), (cx + 1.42, z0 + 1.62, 1.5, .5), (cx, z0 + 1.77, 1.0, .35), (lx, lz, 1.2, .6), (cx, zt + .75, .9, .3)):
        n = 16; ang = np.arange(n) * 2 * math.pi / n
        V = [(px, yf - .22, pz)] + [(px + rr * .4 * math.cos(a), yf - .22, pz + rr * .4 * math.sin(a)) for a in ang] + [(px + rr * math.cos(a), yf - .22, pz + rr * math.sin(a)) for a in ang]
        F = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)] + [(1 + k, 1 + n + k, 1 + n + (k + 1) % n) for k in range(n)] + [(1 + k, 1 + n + (k + 1) % n, 1 + (k + 1) % n) for k in range(n)]
        C = [(1.0, .6, .25, al)] + [(1.0, .55, .2, al * .32)] * n + [(1.0, .5, .2, 0.0)] * n
        hb.add(np.array(V), np.array(F, np.int32), np.array(C), 0)
    halo = hb.build(ctx, 'CabinGlow', [M['add']], shadow=False)
    return ob, halo, lights

# ------------------------------------------------------------------ 빛줄기(가짜, 가산 혼합)
def _e_shafts(ctx, M):
    tr = ctx.track; rng = np.random.default_rng(SEED + 11); b = _e_Buf(); sd = np.array(_E_SUN)
    perp = np.array([sd[1], -sd[0], 0.0]); perp /= np.linalg.norm(perp); up2 = np.cross(sd, perp)
    x, y, z, d = _e_scatter(tr, rng, 120, 0.0, 12, 1.0, clear=-5, trunk_clear=-5)
    for i in range(len(x)):
        base = np.array([x[i], y[i], z[i] - .3]); L = rng.uniform(16, 26); w = rng.uniform(.5, 1.5); al = rng.uniform(.05, .12)
        col = np.array([1.0, .82, .52])
        for ax in (perp, up2):
            V = []; C = []
            for u, au in ((0, .0), (.12, .8), (.55, 1.0), (1.0, 0.0)):
                for s, as_ in ((-1, 0.0), (0, 1.0), (1, 0.0)):
                    V.append(base + sd * L * u + ax * w * s * (1 + u * .5)); C.append((*col, al * au * as_))
            F = []
            for r in range(3):
                for c in range(2):
                    a = r * 3 + c; F += [(a, a + 1, a + 4), (a, a + 4, a + 3)]
            b.add(np.array(V), np.array(F, np.int32), np.array(C), 0)
    return b.build(ctx, 'Shafts', [M['add']], shadow=False)

# ------------------------------------------------------------------ 하늘·태양·안개
def _e_world(name):
    w = bpy.data.worlds.new(PREFIX + name)
    if w.node_tree is None: w.use_nodes = True
    w.node_tree.nodes.clear(); t = _e_NT(w.node_tree)
    tc = t.node('ShaderNodeTexCoord'); dot = t.node('ShaderNodeVectorMath', operation='DOT_PRODUCT')
    t.l.new(tc.outputs['Generated'], dot.inputs[0]); dot.inputs[1].default_value = tuple(_E_SUN)
    g = t.math('MAXIMUM', dot.outputs['Value'], 0.0); glow = t.math('POWER', g, 2.5); core = t.math('POWER', g, 40.0)
    col = t.mix(t.math('MULTIPLY', glow, .85), tuple(_E_FOG), tuple(_E_WARM))
    sep = t.node('ShaderNodeSeparateXYZ'); t.l.new(tc.outputs['Generated'], sep.inputs[0])
    col = t.mix(t.ramp(sep.outputs['Z'], -.05, -.5), col, tuple(_e_c('#3f4a3c')))         # 아래쪽은 어두운 숲 바닥빛
    bg = t.node('ShaderNodeBackground'); t.l.new(col, bg.inputs[0])
    lp = t.node('ShaderNodeLightPath')
    st = t.math('ADD', t.math('ADD', 1.0, t.math('MULTIPLY', glow, .9)), t.math('MULTIPLY', core, 2.5))
    t.put(bg.inputs[1], t.math('MULTIPLY', st, t.ramp(lp.outputs['Is Camera Ray'], 0.0, 1.0, .55, 1.0, False)))
    out = t.node('ShaderNodeOutputWorld'); t.l.new(bg.outputs[0], out.inputs['Surface'])
    return w

def build_environment(ctx):
    """숲 환경 전체를 만든다. 핸들은 ctx.h 에"""
    sc = ctx.scene; tr = ctx.track
    M, ripple = _e_materials(ctx)
    fog, dens, fmax = _e_fog_group()
    ground = _e_terrain(ctx, M)
    puddles = _e_puddles(ctx, M)
    props = _e_props(ctx, M)
    cabin, halo, cabin_lights = _e_cabin(ctx, M)
    shafts = _e_shafts(ctx, M)
    for k in ('ground', 'bark', 'rock', 'matte', 'gloss', 'leaf', 'glow', 'water'): _e_add_fog(M[k], fog)
    # 태양
    sd = bpy.data.lights.new(PREFIX + 'Sun', 'SUN'); sd.energy = 5.0; sd.color = (1.0, .78, .52); sd.angle = math.radians(2.5); sd.volume_factor = 2.5
    sun = bpy.data.objects.new(PREFIX + 'Sun', sd); ctx.coll.objects.link(sun)
    sun.location = (0, 150, 40); sun.rotation_euler = _E_SUN.to_track_quat('Z', 'Y').to_euler()
    sc.world = _e_world('World')
    # 볼류메트릭 안개 상자(고품질에서만 보임): 햇살이 나무 사이로 갈라진다
    vm, t = _e_mat('FogVolume')
    vs = t.node('ShaderNodeVolumeScatter'); vs.inputs['Color'].default_value = (.8, .93, .9, 1); vs.inputs['Density'].default_value = .009
    vs.inputs['Anisotropy'].default_value = .6; vo = t.node('ShaderNodeOutputMaterial'); t.l.new(vs.outputs[0], vo.inputs['Volume'])
    bx = np.array([[x, y, z] for z in (-3.0, 24.0) for y in (tr.Y0 - 6, tr.Y1 + 6) for x in (tr.X0 - 6, tr.X1 + 6)])
    fogvol = new_mesh_obj(ctx, 'FogVolume', bx, np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]), [vm], smooth=False)
    fogvol.display_type = 'BOUNDS'; fogvol.visible_shadow = False; fogvol.hide_select = True
    ev = sc.eevee
    for k, v in (('use_shadows', True), ('use_volumetric_shadows', True), ('volumetric_tile_size', '8'), ('volumetric_samples', 48),
                 ('volumetric_start', .5), ('volumetric_end', 110.0), ('use_volume_custom_range', True), ('volumetric_sample_distribution', .7)):
        try: setattr(ev, k, v)
        except Exception: pass
    try:
        sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
    except Exception: pass
    state = {'q': None}
    def fog_quality(q):
        """0 저: 거리 안개만 / 1 중: + 가짜 빛줄기 / 2 고: 볼류메트릭 안개와 진짜 빛줄기"""
        q = int(max(0, min(2, q)))
        if state['q'] == q: return
        state['q'] = q
        fogvol.hide_viewport = fogvol.hide_render = q != 2
        dens.outputs[0].default_value = (.019, .016, .008)[q]; fmax.outputs[0].default_value = (.9, .9, .8)[q]
        if shafts: shafts.hide_viewport = shafts.hide_render = q == 0
    fog_quality(1)
    def ripple_time(t): ripple.outputs[0].default_value = t
    ctx.h.update(fog_quality=fog_quality, fog_group=fog, add_fog=lambda m: _e_add_fog(m, fog), ripple_time=ripple_time,
                 puddle_objs=puddles, sun=sun, cabin=cabin, cabin_lights=cabin_lights, env_materials=M)
# ------------------------------------------------------------------ 우편 밴
# 로컬 좌표: 앞 +Y, 오른쪽 +X, 원점 = 지면 위 차 중심
_V_W = 0.575            # 차체 반폭
_V_L = 1.2              # 차체 반길이
_V_TOP = 1.70           # 지붕 높이
_V_BELT = 0.90          # 크림/빨강 경계
_V_ZB = 0.27            # 차체 바닥
_V_RE = 0.12            # 앞뒤 모서리 둥글기
_V_RT = 0.21            # 지붕 모서리 둥글기
_V_WR = 0.27            # 바퀴 반지름
_V_WX, _V_WY = 0.50, 0.74
_V_AR = 0.34            # 휠아치 반지름


def _v_ss(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _v_deform(p):
    """앞유리와 뒷면을 살짝 눕힌다 (차체와 부착물에 똑같이 적용)"""
    x, y, z = p
    h = max(0.0, z - _V_BELT)
    return (x, y - 0.20 * h * _v_ss(0.45, 1.15, y) + 0.07 * h * _v_ss(0.45, 1.15, -y), z)


def _v_section(y):
    """단면의 오른쪽 절반: 바닥 모서리 -> 지붕 중앙. 점 개수는 항상 같다"""
    d = _V_L - abs(y)
    ins = 0.0
    if d < _V_RE:
        ins = _V_RE - math.sqrt(max(_V_RE ** 2 - (_V_RE - d) ** 2, 0.0))
    zb = _V_ZB
    for yw in (-_V_WY, _V_WY):
        q = _V_AR ** 2 - (y - yw) ** 2
        if q > 0:
            zb = max(zb, _V_WR + math.sqrt(q))
    zb = max(zb, _V_ZB + ins)
    w = _V_W - ins
    top = _V_TOP - ins
    rb = 0.06
    pts = []
    for i in range(5):                                   # 바닥 모서리
        a = -math.pi / 2 + i / 4 * math.pi / 2
        pts.append((w - rb + rb * math.cos(a), zb + rb + rb * math.sin(a)))
    z0 = zb + rb
    for i in range(1, 5):                                # 아래 옆면 (마지막 = 경계선)
        pts.append((w, z0 + (_V_BELT - z0) * i / 4))
    zr = top - _V_RT - 0.02                              # 지붕 모서리 시작
    wr = w - 0.055
    for i in range(1, 5):
        t = i / 4
        pts.append((w + (wr - w) * t, _V_BELT + (zr - _V_BELT) * t))
    for i in range(1, 9):                                # 지붕 모서리
        a = i / 8 * math.pi / 2
        pts.append((wr - _V_RT + _V_RT * math.cos(a), zr + _V_RT * math.sin(a)))
    x1 = wr - _V_RT
    for i in (1, 2, 3):                                  # 지붕 볼록면
        t = i / 3
        pts.append((x1 * (1 - t), zr + _V_RT + 0.02 * (1 - (1 - t) ** 2)))
    return pts


_V_IBELT = 8             # 단면에서 경계선 점 번호


def _v_side_x(y, z):
    """옆면의 x (z 높이에서)"""
    p = _v_section(y)[4:]
    return float(np.interp(z, [q[1] for q in p], [q[0] for q in p]))


def _v_side(s):
    return lambda y, z, off: _v_deform((s * (_v_side_x(y, z) + off), y, z))


def _v_front(x, z, off):
    return _v_deform((x, _V_L + off, z))


def _v_rear(x, z, off):
    return _v_deform((x, -_V_L - off, z))


# ------------------------------------------------------------------ 메시 모음
class _v_Buf:
    def __init__(self):
        self.v, self.f, self.m, self.mats = [], [], [], []

    def mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def add(self, verts, faces, mat, closed=True, out=None):
        """closed: 닫힌 덩어리면 부피 부호로, 아니면 out 방향으로 면 방향을 맞춘다. mat 은 면별 목록도 가능"""
        V = np.asarray(verts, float)
        faces = [list(f) for f in faces]
        if closed:
            vol = 0.0
            c = V.mean(0)
            for f in faces:
                a = V[f[0]] - c
                for i in range(1, len(f) - 1):
                    vol += float(np.dot(a, np.cross(V[f[i]] - c, V[f[i + 1]] - c)))
            if vol < 0:
                faces = [f[::-1] for f in faces]
        elif out is not None:
            n = np.zeros(3)
            for f in faces:
                for i in range(1, len(f) - 1):
                    n += np.cross(V[f[i]] - V[f[0]], V[f[i + 1]] - V[f[0]])
            if float(np.dot(n, out)) < 0:
                faces = [f[::-1] for f in faces]
        b = len(self.v)
        self.v += [tuple(p) for p in V]
        self.f += [[b + i for i in f] for f in faces]
        if isinstance(mat, list):
            self.m += [self.mi(q) for q in mat]
        else:
            self.m += [self.mi(mat)] * len(faces)

    def obj(self, ctx, name, parent, sharp=40):
        ob = new_mesh_obj(ctx, name, self.v, self.f, self.mats, self.m, True, parent)
        ob.data.set_sharp_from_angle(angle=math.radians(sharp))
        return ob

    # --- 기본 도형
    def tube(self, path, r, mat, n=8, closed=False):
        P = [Vector(p) for p in path]
        if closed and (P[0] - P[-1]).length < 1e-5:
            P.pop()
        Q = [P[0]]
        for p in P[1:]:
            if (p - Q[-1]).length > 1e-4:
                Q.append(p)
        P = Q
        N = len(P)
        T = []
        for i in range(N):
            a = P[(i - 1) % N] if closed or i > 0 else P[i]
            b = P[(i + 1) % N] if closed or i < N - 1 else P[i]
            T.append((b - a).normalized())
        up = T[0].orthogonal().normalized()
        rings = []
        for i in range(N):
            up = (up - T[i] * up.dot(T[i])).normalized()
            rings.append((up, T[i].cross(up)))
        twist = 0.0
        if closed:                                       # 이음매 비틀림 보정
            u = rings[-1][0]
            u = (u - T[0] * u.dot(T[0])).normalized()
            u0, w0 = rings[0]
            twist = math.atan2(u.dot(w0), u.dot(u0))
        V = []
        for i in range(N):
            u, w = rings[i]
            for k in range(n):
                a = 2 * math.pi * k / n - (twist * i / N if closed else 0)
                V.append(P[i] + (u * math.cos(a) + w * math.sin(a)) * r)
        F = []
        for i in range(N if closed else N - 1):
            j = (i + 1) % N
            for k in range(n):
                l = (k + 1) % n
                F.append((i * n + k, i * n + l, j * n + l, j * n + k))
        if not closed:
            F.append(tuple(range(n))[::-1])
            F.append(tuple((N - 1) * n + k for k in range(n)))
        self.add(V, F, mat)

    def box(self, c, size, mat, bevel=0.02, seg=3, rot=None):
        h = [v / 2 for v in size]
        r = max(0.0, min(bevel, min(h) * 0.96))
        ax = []                                          # 축별 표본: (안쪽 점, 둥근 방향)
        for d in range(3):
            i = h[d] - r
            t = [math.tan(math.pi / 4 * k / seg) for k in range(seg + 1)] if r > 0 else [0.0]
            ax.append([(-i, -v) for v in t[::-1]] + [(i, v) for v in t])
        M = Matrix.Translation(c) @ (Euler(rot).to_matrix().to_4x4() if rot else Matrix())
        V, F, seen = [], [], {}

        def vert(idx):
            if idx not in seen:
                p = [ax[d][idx[d]][0] for d in range(3)]
                n = Vector([ax[d][idx[d]][1] for d in range(3)])
                if r > 0:
                    p = Vector(p) + n.normalized() * r
                else:
                    p = Vector([h[d] if idx[d] else -h[d] for d in range(3)])
                seen[idx] = len(V)
                V.append(M @ Vector(p))
            return seen[idx]

        for d in range(3):
            e, g = (d + 1) % 3, (d + 2) % 3
            for side in (0, len(ax[d]) - 1):
                for i in range(len(ax[e]) - 1):
                    for j in range(len(ax[g]) - 1):
                        q = []
                        for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                            idx = [0, 0, 0]
                            idx[d], idx[e], idx[g] = side, i + di, j + dj
                            q.append(vert(tuple(idx)))
                        F.append(q if side else q[::-1])
        self.add(V, F, mat)

    def lathe(self, prof, c, axis, mat, n=24):
        """prof: (반지름, 축방향 위치) 목록. 양 끝 반지름 0이면 닫힌다. mat 은 구간별 목록 가능"""
        ax = Vector(axis).normalized()
        u = ax.orthogonal().normalized()
        w = ax.cross(u)
        c = Vector(c)
        V, rows = [], []
        for r, h in prof:
            if r < 1e-6:
                rows.append([len(V)])
                V.append(c + ax * h)
            else:
                rows.append(list(range(len(V), len(V) + n)))
                V += [c + ax * h + (u * math.cos(2 * math.pi * k / n) + w * math.sin(2 * math.pi * k / n)) * r
                      for k in range(n)]
        F, M = [], []
        for s in range(len(prof) - 1):
            a, b = rows[s], rows[s + 1]
            for k in range(n):
                l = (k + 1) % n
                q = [a[k % len(a)], a[l % len(a)], b[l % len(b)], b[k % len(b)]]
                q = [v for i, v in enumerate(q) if v not in q[:i]]
                if len(q) >= 3:
                    F.append(q)
                    M.append(mat[s] if isinstance(mat, list) else mat)
        self.add(V, F, M)


def _v_rrect(u0, u1, v0, v1, r, k=5):
    """둥근 사각형의 가로줄 목록 [(v, 왼쪽u, 오른쪽u)]"""
    rows = []
    for i in range(k + 1):
        a = i / k * math.pi / 2
        rows.append((v0 + r - r * math.cos(a), u0 + r - r * math.sin(a), u1 - r + r * math.sin(a)))
    for i in range(1, 4):
        rows.append((v0 + r + (v1 - v0 - 2 * r) * i / 4, u0, u1))
    for i in range(k + 1):
        a = i / k * math.pi / 2
        rows.append((v1 - r + r * math.sin(a), u0 + r - r * math.cos(a), u1 - r + r * math.cos(a)))
    return rows


def _v_outline(u0, u1, v0, v1, r):
    R = _v_rrect(u0, u1, v0, v1, r)
    pts = [(b, v) for v, a, b in R] + [(a, v) for v, a, b in R[::-1]]
    out = [pts[0]]
    for p in pts[1:] + pts[:1]:                          # 긴 변은 잘게 나눈다
        q = out[-1]
        m = max(1, int(math.hypot(p[0] - q[0], p[1] - q[1]) / 0.06))
        out += [(q[0] + (p[0] - q[0]) * i / m, q[1] + (p[1] - q[1]) * i / m) for i in range(1, m + 1)]
    return out[:-1]


def _v_patch(buf, surf, out, u0, u1, v0, v1, r, off, mat, nu=10):
    R = _v_rrect(u0, u1, v0, v1, r)
    V = [surf(a + (b - a) * i / nu, v, off) for v, a, b in R for i in range(nu + 1)]
    F = []
    for j in range(len(R) - 1):
        for i in range(nu):
            p = j * (nu + 1) + i
            F.append((p, p + 1, p + nu + 2, p + nu + 1))
    buf.add(V, F, mat, closed=False, out=out)


def _v_frame(buf, surf, u0, u1, v0, v1, r, off, rad, mat, n=8):
    buf.tube([surf(u, v, off) for u, v in _v_outline(u0, u1, v0, v1, r)], rad, mat, n=n, closed=True)


# ------------------------------------------------------------------ 재질
def _v_mat(name, color, rough=0.5, metal=0.0, emit=None, strength=0.0, coat=0.0):
    m = bpy.data.materials.new(PREFIX + 'van_' + name)
    if m.node_tree is None: m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')   # 이름은 UI 언어에 따라 번역되므로 형식으로 찾는다
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    b.inputs['Coat Weight'].default_value = coat
    if emit:
        b.inputs['Emission Color'].default_value = (*emit, 1)
        b.inputs['Emission Strength'].default_value = strength
    return m


def _v_mud(m, amount=1.0):
    """차체 아래쪽과 바퀴 주변에 진흙 자국 (오브젝트 좌표 기준)"""
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = next(n for n in N if n.type == 'BSDF_PRINCIPLED')

    def math_(op, a, c):
        n = N.new('ShaderNodeMath')
        n.operation = op
        for i, val in enumerate((a, c)):
            if isinstance(val, (int, float)):
                n.inputs[i].default_value = val
            else:
                L.new(val, n.inputs[i])
        return n.outputs[0]

    def noise(scale, detail):
        n = N.new('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = scale
        n.inputs['Detail'].default_value = detail
        L.new(tc.outputs['Object'], n.inputs['Vector'])
        return n.outputs['Fac']

    def rng(src, a, c, d=0.0, e=1.0):
        n = N.new('ShaderNodeMapRange')
        n.interpolation_type = 'SMOOTHSTEP'
        L.new(src, n.inputs['Value'])
        for k, val in (('From Min', a), ('From Max', c), ('To Min', d), ('To Max', e)):
            n.inputs[k].default_value = val
        return n.outputs['Result']

    tc = N.new('ShaderNodeTexCoord')
    sep = N.new('ShaderNodeSeparateXYZ')
    L.new(tc.outputs['Object'], sep.inputs[0])
    # 높이가 낮을수록 + 얼룩 노이즈
    h = math_('ADD', sep.outputs['Z'], math_('MULTIPLY', math_('SUBTRACT', noise(7.0, 4.0), 0.5), -0.75))
    low = rng(h, 0.34, 0.60, 1.0, 0.0)
    speck = math_('MULTIPLY', rng(noise(26.0, 2.0), 0.60, 0.68), rng(sep.outputs['Z'], 0.50, 0.80, 1.0, 0.0))
    fac = math_('MULTIPLY', math_('MAXIMUM', low, speck), amount)
    col = tuple(b.inputs['Base Color'].default_value)
    for socket, clean, dirty, kind in (('Base Color', col, (0.11, 0.065, 0.032, 1), 'RGBA'),
                                       ('Roughness', b.inputs['Roughness'].default_value, 0.85, 'FLOAT'),
                                       ('Coat Weight', b.inputs['Coat Weight'].default_value, 0.0, 'FLOAT'),
                                       ('Metallic', b.inputs['Metallic'].default_value, 0.0, 'FLOAT')):
        mix = N.new('ShaderNodeMix')
        mix.data_type = kind
        i = 6 if kind == 'RGBA' else 2
        mix.inputs[i].default_value = clean
        mix.inputs[i + 1].default_value = dirty
        L.new(fac, mix.inputs[0])
        L.new(mix.outputs[2 if kind == 'RGBA' else 0], b.inputs[socket])
    return m


def _v_materials():
    M = dict(
        cream=_v_mat('cream', (0.82, 0.68, 0.42), 0.32, coat=0.4),
        red=_v_mud(_v_mat('red', (0.45, 0.028, 0.018), 0.30, coat=0.5)),
        dark=_v_mat('dark', (0.018, 0.016, 0.015), 0.8),
        rubber=_v_mat('rubber', (0.022, 0.02, 0.02), 0.65),
        tire=_v_mud(_v_mat('tire', (0.022, 0.02, 0.019), 0.8), 0.45),
        chrome=_v_mat('chrome', (0.86, 0.83, 0.76), 0.24, 1.0),
        bumper=_v_mud(_v_mat('bumper', (0.66, 0.56, 0.38), 0.4, coat=0.2), 0.8),
        hub=_v_mat('hub', (0.82, 0.68, 0.42), 0.35, coat=0.3),
        glass=_v_mat('glass', (0.035, 0.085, 0.10), 0.06, 0.35, emit=(0.10, 0.20, 0.22), strength=0.12),
        shine=_v_mat('shine', (0.35, 0.55, 0.60), 0.1, emit=(0.45, 0.65, 0.70), strength=0.25),
        lamp=_v_mat('lamp', (1.0, 0.85, 0.55), 0.2, emit=(1.0, 0.74, 0.34), strength=6.0),
        tail=_v_mat('tail', (0.35, 0.008, 0.005), 0.25, emit=(1.0, 0.0, 0.0), strength=0.7, coat=0.5),
        amber=_v_mat('amber', (0.8, 0.32, 0.02), 0.2, emit=(1.0, 0.4, 0.03), strength=0.7),
        paper=_v_mat('paper', (0.92, 0.90, 0.84), 0.6),
        ink=_v_mat('ink', (0.30, 0.015, 0.012), 0.5),
        text=_v_mat('text', (0.025, 0.10, 0.055), 0.5),
        card=_v_mat('card', (0.38, 0.21, 0.09), 0.85),
        tape=_v_mat('tape', (0.62, 0.47, 0.24), 0.45),
        leather=_v_mat('leather', (0.16, 0.055, 0.022), 0.45, coat=0.2),
        green=_v_mat('green', (0.07, 0.19, 0.13), 0.9),
        stripe=_v_mat('stripe', (0.72, 0.56, 0.26), 0.9),
        mail=_v_mat('mail', (0.09, 0.16, 0.30), 0.8),
        sack=_v_mat('sack', (0.50, 0.38, 0.20), 0.95),
        twine=_v_mat('twine', (0.66, 0.52, 0.30), 0.8),
    )
    return M


# ------------------------------------------------------------------ 차체
def _v_body_shell(B, M):
    ys = set()
    for s in (-1, 1):
        for i in range(9):                               # 앞뒤 모서리
            ys.add(s * (_V_L - _V_RE + _V_RE * math.sin(i / 8 * math.pi / 2)))
        for i in range(21):                              # 휠아치
            ys.add(s * _V_WY - _V_AR * math.cos(i / 20 * math.pi))
    ys |= {-_V_L + i * 0.12 for i in range(21)}
    Y = []
    for y in sorted(ys):
        if -_V_L <= y <= _V_L and (not Y or y - Y[-1] > 0.004):
            Y.append(y)
    Y[-1] = _V_L
    n = len(_v_section(0))
    m = 2 * n - 1                                        # 한 바퀴 점 개수
    V = []
    for y in Y:
        p = _v_section(y)
        ring = [(x, y, z) for x, z in p] + [(-x, y, z) for x, z in p[-2::-1]]
        V += [_v_deform(q) for q in ring]

    def mat_of(k):                                       # k: 링의 변 번호
        if k == m - 1:
            return M['dark']                             # 바닥
        i = k if k < n - 1 else m - 2 - k
        return M['red'] if i < _V_IBELT else M['cream']

    F, FM = [], []
    for j in range(len(Y) - 1):
        for k in range(m):
            l = (k + 1) % m
            F.append((j * m + k, j * m + l, (j + 1) * m + l, (j + 1) * m + k))
            FM.append(mat_of(k))
    for j in (0, len(Y) - 1):                            # 앞뒤 마감면: 좌우 점을 잇는 띠
        b = j * m
        for i in range(n - 1):
            a0, a1 = b + i, b + i + 1
            c0, c1 = b + m - 1 - i, b + m - 2 - i
            q = [a0, a1, c1, c0] if i < n - 2 else [a0, a1, c0]
            F.append(q if j else q[::-1])
            FM.append(M['red'] if i < _V_IBELT else M['cream'])
    B.add(V, F, FM)
    return Y


def _v_trim(B, M, Y):
    # 경계 몰딩: 차 둘레를 한 바퀴
    def pt(y, s):
        x, z = _v_section(y)[_V_IBELT]
        return _v_deform((s * (x + 0.004), y, z))

    path = [pt(y, 1) for y in Y]
    w = _v_section(_V_L)[_V_IBELT][0]
    path += [(w * (1 - i / 6), _V_L + 0.004, _V_BELT) for i in range(1, 12)]
    path += [pt(y, -1) for y in Y[::-1]]
    path += [(-w * (1 - i / 6), -_V_L - 0.004, _V_BELT) for i in range(1, 12)]
    B.tube(path, 0.021, M['chrome'], n=8, closed=True)

    for s in (-1, 1):
        # 휠아치 (펜더)
        for yw in (-_V_WY, _V_WY):
            a_end = math.acos((_V_ZB + 0.06 - _V_WR) / (_V_AR + 0.008))
            path = []
            for i in range(25):
                a = -a_end + 2 * a_end * i / 24
                y = yw + (_V_AR + 0.008) * math.sin(a)
                z = _V_WR + (_V_AR + 0.008) * math.cos(a)
                path.append((s * (_V_W + 0.002), y, z))
            B.tube(path, 0.038, M['red'], n=10)
        # 발판
        B.box((s * (_V_W - 0.005), 0, 0.305), (0.09, 0.76, 0.055), M['bumper'], 0.022)


def _v_windows(B, G, M):
    for s in (-1, 1):
        sf = _v_side(s)
        out = (s, 0, 0.1)
        # 운전석 옆창과 문
        _v_patch(G, sf, out, 0.34, 0.95, 1.00, 1.45, 0.11, 0.006, M['glass'])
        _v_frame(B, sf, 0.34, 0.95, 1.00, 1.45, 0.11, 0.008, 0.019, M['chrome'])
        _v_patch(G, sf, out, 0.40, 0.48, 1.08, 1.37, 0.035, 0.009, M['shine'], nu=3)
        _v_frame(B, sf, 0.27, 1.02, 0.66, 1.53, 0.09, 0.000, 0.0065, M['dark'], n=6)
        B.tube([sf(0.34, 0.80, 0.02), sf(0.45, 0.80, 0.02)], 0.014, M['chrome'])
        # 사이드미러
        a = sf(1.00, 1.00, -0.005)
        e = (s * 0.685, a[1] + 0.02, 1.08)
        B.tube([a, (s * 0.64, a[1] + 0.02, 1.02), e], 0.014, M['chrome'])
        B.box((s * 0.69, e[1], 1.125), (0.085, 0.05, 0.12), M['red'], 0.024)
        B.box((s * 0.69, e[1] - 0.027, 1.125), (0.062, 0.008, 0.092), M['chrome'], 0.003, 2)

    # 앞유리 (좌우 두 장)
    for a, b in ((-0.385, -0.018), (0.018, 0.385)):
        _v_patch(G, _v_front, (0, 1, 0.2), a, b, 1.01, 1.45, 0.09, 0.006, M['glass'])
        _v_frame(B, _v_front, a, b, 1.01, 1.45, 0.09, 0.009, 0.018, M['chrome'])
    _v_patch(G, _v_front, (0, 1, 0.2), 0.08, 0.14, 1.09, 1.37, 0.025, 0.009, M['shine'], nu=2)
    for x in (-0.25, 0.14):                              # 와이퍼
        B.tube([_v_front(x, 1.03, 0.034), _v_front(x + 0.15, 1.16, 0.034)], 0.007, M['dark'], n=6)
        B.tube([_v_front(x, 1.03, 0.000), _v_front(x, 1.03, 0.036)], 0.011, M['dark'], n=6)


def _v_front_parts(B, H, D, M):
    for s in (-1, 1):
        c = _v_front(s * 0.305, 0.69, 0)
        B.lathe([(0, -0.02), (0.128, -0.02), (0.128, 0.028), (0.114, 0.046), (0.096, 0.036), (0, 0.02)],
                c, (0, 1, 0), M['chrome'], 28)
        H.lathe([(0, 0.01), (0.097, 0.02), (0.092, 0.045), (0.065, 0.064), (0.033, 0.074), (0, 0.078)],
                c, (0, 1, 0), M['lamp'], 28)
        H.lathe([(0, -0.01), (0.042, -0.01), (0.038, 0.022), (0.022, 0.034), (0, 0.037)],
                _v_front(s * 0.40, 0.505, 0), (0, 1, 0), M['amber'], 16)
    for i in range(4):                                   # 그릴
        w = 0.135 - abs(i - 1.5) * 0.012
        z = 0.60 + i * 0.058
        B.tube([(-w, _V_L + 0.006, z), (w, _V_L + 0.006, z)], 0.015, M['chrome'])
    B.lathe([(0, -0.005), (0.05, -0.005), (0.047, 0.016), (0, 0.022)], (0, _V_L, 0.855), (0, 1, 0), M['cream'])
    # 앞 번호판
    B.box((0, _V_L + 0.080, 0.385), (0.36, 0.022, 0.092), M['paper'], 0.008, 2)
    _v_text(D, lambda x, z, off: (x, _V_L + off, z), (0, 1, 0), '우돌이 0815', 0.31, 0.0, 0.385, -1, 0.097, M['text'])


def _v_bumpers(B, M):
    for s in (-1, 1):
        y = s * (_V_L + 0.012)
        half = [(0.0, y + s * 0.01), (0.20, y + s * 0.008), (0.40, y), (0.49, y - s * 0.012),
                (0.545, y - s * 0.04), (0.578, y - s * 0.082), (0.585, y - s * 0.125)]
        pts = [(-x, yy, 0.385) for x, yy in half[::-1]] + [(x, yy, 0.385) for x, yy in half[1:]]
        B.tube(pts, 0.052, M['bumper'], n=12)
        for x in (-0.585, 0.585):
            yy = y - s * 0.125
            B.lathe([(0, -0.035), (0.042, -0.025), (0.052, 0.0), (0.042, 0.025), (0, 0.035)],
                    (x, yy, 0.385), (0, 1, 0), M['bumper'], 12)


def _v_text_mesh(body, size, bold=0.012):
    """내장 글꼴 글자를 (x,y) 평면 메시로. 가운데 정렬"""
    cu = bpy.data.curves.new(PREFIX + 'txt', 'FONT')
    cu.body = body
    cu.size = size
    cu.align_x = 'CENTER'
    cu.align_y = 'CENTER'
    cu.offset = size * bold
    cu.resolution_u = 4
    ob = bpy.data.objects.new(PREFIX + 'txt', cu)
    me = bpy.data.meshes.new_from_object(ob)
    V = np.array([v.co[:] for v in me.vertices])
    F = [list(p.vertices) for p in me.polygons]
    bpy.data.meshes.remove(me)
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    V[:, :2] -= (V[:, :2].max(0) + V[:, :2].min(0)) / 2
    return V, F


def _v_text(buf, surf, out, body, width, uc, vc, sgn, off, mat):
    """글자를 표면에 붙인다. sgn: 읽는 방향이 표면 좌표 u 의 + 인지 -"""
    V, F = _v_text_mesh(body, 0.2)
    k = width / (V[:, 0].max() - V[:, 0].min())
    pts = [surf(uc + sgn * x * k, vc + y * k, off) for x, y, _ in V]
    buf.add(pts, F, mat, closed=False, out=out)


def _v_envelope(D, sf, out, sgn, yc, zc, w, h, off, M):
    _v_patch(D, sf, out, yc - w / 2, yc + w / 2, zc - h / 2, zc + h / 2, 0.018, off, M['paper'], nu=6)

    def line(pts, r=0.0065):
        D.tube([sf(yc + sgn * u * w, zc + v * h, off + 0.004) for u, v in pts], r, M['ink'], n=6)

    _v_frame(D, sf, yc - w / 2, yc + w / 2, zc - h / 2, zc + h / 2, 0.018, off + 0.002, 0.0075, M['ink'], n=6)
    line([(-0.48, 0.45), (0.0, -0.06), (0.48, 0.45)])
    line([(-0.48, -0.45), (-0.14, -0.0)])
    line([(0.48, -0.45), (0.14, -0.0)])
    c = sf(yc, zc - 0.06 * h, off + 0.004)
    D.lathe([(0, -0.004), (h * 0.14, -0.002), (h * 0.11, 0.008), (0, 0.011)], c, out, M['ink'], 14)


def _v_decals(D, M):
    for s in (-1, 1):
        sf = _v_side(s)
        out = (s, 0, 0.12)
        sgn = s                                          # 오른쪽 면은 +y, 왼쪽 면은 -y 로 읽는다
        yc = -0.42
        _v_envelope(D, sf, out, sgn, yc - sgn * 0.41, 1.215, 0.21, 0.15, 0.007, M)
        _v_text(D, sf, out, '우돌이 배달', 0.78, yc + sgn * 0.125, 1.215, sgn, 0.008, M['text'])
        _v_frame(D, sf, yc - 0.56, yc + 0.56, 1.03, 1.405, 0.07, 0.004, 0.008, M['ink'], n=6)


def _v_rear_parts(B, G, T, D, M):
    out = (0, -1, 0.1)
    # 뒷문 홈
    _v_frame(B, _v_rear, -0.318, 0.318, 0.455, 1.535, 0.085, 0.001, 0.0085, M['dark'], n=6)
    # 뒷창
    _v_patch(G, _v_rear, out, -0.255, 0.255, 1.09, 1.43, 0.09, 0.006, M['glass'])
    _v_frame(B, _v_rear, -0.255, 0.255, 1.09, 1.43, 0.09, 0.009, 0.022, M['chrome'])
    _v_patch(G, _v_rear, out, -0.19, -0.135, 1.14, 1.37, 0.022, 0.009, M['shine'], nu=2)
    _v_patch(G, _v_rear, out, -0.115, -0.095, 1.16, 1.33, 0.009, 0.009, M['shine'], nu=2)
    # 창 아래 손잡이
    for x in (-0.07, 0.07):
        B.tube([_v_rear(x, 0.985, -0.005), _v_rear(x, 0.985, 0.034)], 0.012, M['chrome'])
    B.tube([_v_rear(-0.095, 0.985, 0.036), _v_rear(0.095, 0.985, 0.036)], 0.016, M['chrome'])
    # 경첩
    for z in (0.54, 1.25):
        B.box(_v_rear(-0.318, z, 0.008), (0.035, 0.024, 0.11), M['chrome'], 0.01, 2)
    # 봉투 문장
    _v_envelope(D, _v_rear, out, 1, 0.0, 0.755, 0.22, 0.15, 0.007, M)
    # 미등
    for s in (-1, 1):
        x = s * 0.39
        B.box(_v_rear(x, 0.70, 0.006), (0.105, 0.034, 0.235), M['chrome'], 0.016, 3)
        T.box(_v_rear(x, 0.678, 0.028), (0.074, 0.036, 0.135), M['tail'], 0.017, 3)
        T.box(_v_rear(x, 0.779, 0.027), (0.074, 0.032, 0.048), M['amber'], 0.014, 3)
    # 번호판
    B.box((0, -_V_L - 0.012, 0.548), (0.46, 0.026, 0.135), M['paper'], 0.012, 2)
    _v_text(D, lambda x, z, off: (x, -_V_L - off, z), (0, -1, 0), '우돌이 0815', 0.365, 0.0, 0.548, 1, 0.032, M['text'])
    for x in (-0.208, 0.208):
        B.lathe([(0, 0), (0.008, 0), (0.006, 0.006), (0, 0.007)], (x, -_V_L - 0.025, 0.55), (0, -1, 0), M['chrome'], 8)
    # 배기관
    B.tube([(-0.31, -0.98, 0.31), (-0.31, -1.19, 0.285), (-0.31, -1.27, 0.285)], 0.032, M['chrome'], n=10)
    B.lathe([(0, 0), (0.021, 0), (0.021, 0.003), (0, 0.003)], (-0.31, -1.269, 0.285), (0, -1, 0), M['dark'], 10)
    # 흙받이
    for s in (-1, 1):
        B.box((s * 0.485, -1.09, 0.265), (0.17, 0.022, 0.23), M['rubber'], 0.008, 2)
        B.box((s * 0.485, -1.104, 0.20), (0.09, 0.008, 0.035), M['bumper'], 0.003, 1)
    # 사다리 (지붕 랙까지)
    xa, xb = 0.35, 0.455

    def rail(x):
        zr = _V_TOP - _V_RE                              # 지붕 모서리를 타고 넘어간다
        return [_v_rear(x, 0.95, -0.005), _v_rear(x, 0.97, 0.058), _v_rear(x, 1.25, 0.058),
                _v_rear(x, 1.47, 0.058), (x * 0.95, -1.14, 1.65), (x * 0.92, -1.06, 1.715),
                (x * 0.92, -0.98, 1.70), (x * 0.92, -0.96, 1.66)]

    for x in (xa, xb):
        B.tube(rail(x), 0.015, M['chrome'])
        B.tube([_v_rear(x, 1.40, -0.02), _v_rear(x, 1.40, 0.058)], 0.011, M['chrome'])
    for z in (1.04, 1.18, 1.32, 1.46):
        B.tube([_v_rear(xa, z, 0.058), _v_rear(xb, z, 0.058)], 0.012, M['chrome'])


def _v_chassis(B, M):
    B.box((0, 0, 0.39), (0.50, 2.0, 0.34), M['dark'], 0.05, 2)
    for y in (-_V_WY, _V_WY):
        B.tube([(-_V_WX, y, _V_WR), (_V_WX, y, _V_WR)], 0.035, M['dark'])


# ------------------------------------------------------------------ 지붕 짐
_V_DECK = 1.765         # 짐이 얹히는 높이


def _v_rack(R, C, M):
    x0, y0, y1, z = 0.40, -0.93, 0.50, 1.735
    loop = []
    for u, v in _v_outline(-x0, x0, y0, y1, 0.11):
        loop.append((u, v, z))
    R.tube(loop, 0.022, M['chrome'], closed=True)
    for y in (-0.76, -0.50, -0.24, 0.02, 0.28):
        R.tube([(-x0, y, z + 0.008), (x0, y, z + 0.008)], 0.02, M['chrome'])
    for y in (-0.80, -0.22, 0.38):                       # 다리
        for s in (-1, 1):
            p = _v_section(y)
            top = float(np.interp(0.36, [q[0] for q in p[-12:]][::-1], [q[1] for q in p[-12:]][::-1]))
            R.tube([(s * 0.36, y, top - 0.015), (s * x0, y, z)], 0.017, M['chrome'])
            R.box((s * 0.36, y, top), (0.055, 0.075, 0.018), M['rubber'], 0.006, 2)
    d = _V_DECK - 0.006
    # 큰 소포 상자 (뒤 왼쪽)
    cx, cy, sx, sy, sz = -0.13, -0.60, 0.44, 0.40, 0.29
    C.box((cx, cy, d + sz / 2), (sx, sy, sz), M['card'], 0.022)
    C.box((cx, cy, d + sz / 2), (0.075, sy + 0.008, sz + 0.008), M['tape'], 0.008, 2)
    C.box((cx - 0.11, cy - sy / 2 - 0.004, d + 0.17), (0.13, 0.008, 0.085), M['paper'], 0.003, 1)
    C.box((cx - 0.065, cy - sy / 2 - 0.009, d + 0.19), (0.03, 0.006, 0.033), M['ink'], 0.002, 1)
    # 작은 소포 (상자 위, 끈 십자)
    cx2, cy2, z2 = -0.15, -0.58, d + sz
    C.box((cx2, cy2, z2 + 0.069), (0.24, 0.23, 0.14), M['mail'], 0.022, 3, rot=(0, 0, 0.28))
    for size in ((0.022, 0.238, 0.148), (0.248, 0.022, 0.148)):
        C.box((cx2, cy2, z2 + 0.069), size, M['twine'], 0.006, 2, rot=(0, 0, 0.28))
    for s in (-1, 1):
        C.tube([(cx2 + 0.035 * s * math.cos(t) + 0.035 * s, cy2 + 0.026 * math.sin(t), z2 + 0.147 + 0.022 * math.sin(t / 2) ** 2)
                for t in [math.pi + i * math.pi / 6 for i in range(13)]], 0.007, M['twine'], n=6, closed=True)
    # 가죽 가방 (뒤 오른쪽, 세워 둠)
    cx, cy = 0.225, -0.56
    C.box((cx, cy, d + 0.115), (0.22, 0.43, 0.23), M['leather'], 0.045, 4)
    for y in (cy - 0.12, cy + 0.12):
        C.box((cx, y, d + 0.117), (0.232, 0.038, 0.238), M['twine'], 0.014, 2)
        C.box((cx, y - 0.0, d + 0.236), (0.05, 0.05, 0.012), M['chrome'], 0.004, 1)
    C.tube([(cx, cy - 0.07, d + 0.222), (cx, cy - 0.055, d + 0.285), (cx, cy + 0.055, d + 0.285),
            (cx, cy + 0.07, d + 0.222)], 0.016, M['leather'])
    # 돌돌 만 담요 (가로로)
    cy, r = -0.135, 0.125
    c = (0, cy, d + r - 0.004)
    prof = [(0, -0.33), (0.035, -0.352), (0.06, -0.335), (0.08, -0.356), (0.10, -0.338), (r, -0.315),
            (r, -0.13), (r + 0.003, -0.10), (r + 0.003, -0.05), (r, -0.02), (r, 0.02),
            (r + 0.003, 0.05), (r + 0.003, 0.10), (r, 0.13),
            (r, 0.315), (0.10, 0.338), (0.08, 0.356), (0.06, 0.335), (0.035, 0.352), (0, 0.33)]
    mats = [M['green']] * (len(prof) - 1)
    mats[1] = mats[3] = M['stripe']
    mats[-2] = mats[-4] = M['stripe']
    mats[7] = mats[11] = M['stripe']
    C.lathe(prof, c, (1, 0, 0), mats, 24)
    for x in (-0.20, 0.20):                              # 담요 끈
        ring = [(x, cy + (r + 0.004) * math.sin(a), c[2] + (r + 0.004) * math.cos(a))
                for a in [i / 24 * 2 * math.pi for i in range(24)]]
        C.tube(ring, 0.012, M['leather'], n=6, closed=True)
    # 우편 자루
    C.lathe([(0, -0.002), (0.13, 0.0), (0.17, 0.05), (0.155, 0.13), (0.09, 0.19), (0.04, 0.215),
             (0.035, 0.232), (0.062, 0.268), (0.03, 0.262), (0, 0.255)], (0.10, 0.22, d), (0, 0, 1), M['sack'], 20)
    for dx, dy, a in ((-0.022, 0.0, -0.35), (0.026, 0.008, 0.3)):   # 삐져나온 편지
        C.box((0.10 + dx, 0.22 + dy, d + 0.285), (0.07, 0.008, 0.095), M['paper'], 0.002, 1, rot=(0, a, 0.2))
    C.tube([(0.10 + 0.043 * math.cos(a), 0.22 + 0.043 * math.sin(a), d + 0.218)
            for a in [i / 16 * 2 * math.pi for i in range(16)]], 0.011, M['ink'], n=6, closed=True)
    C.box((-0.20, 0.25, d + 0.066), (0.25, 0.27, 0.132), M['card'], 0.018, 3, rot=(0, 0, -0.15))
    C.box((-0.20, 0.25, d + 0.066), (0.045, 0.278, 0.14), M['tape'], 0.006, 2, rot=(0, 0, -0.15))


# ------------------------------------------------------------------ 바퀴
def _v_wheel(W, s, M):
    """축 = X, 바깥쪽 = s 방향"""
    ax = (s, 0, 0)
    tire = [(0, -0.07), (0.15, -0.072), (0.165, -0.092), (0.225, -0.098), (0.258, -0.078), (_V_WR, -0.045),
            (_V_WR, -0.028), (_V_WR - 0.012, -0.022), (_V_WR - 0.012, -0.008), (_V_WR, -0.002),
            (_V_WR, 0.045), (0.258, 0.078), (0.225, 0.098), (0.175, 0.094), (0.158, 0.075), (0, 0.075)]
    W.lathe(tire, (0, 0, 0), ax, M['tire'], 32)
    for k in range(18):                                  # 트레드 돌기
        a = k / 18 * 2 * math.pi
        for dx in (-0.04, 0.036):
            r = _V_WR - 0.008
            W.box((dx, r * math.sin(a), r * math.cos(a)), (0.055, 0.036, 0.016), M['tire'], 0.006, 1, rot=(-a, 0, 0))
    W.lathe([(0, 0.05), (0.166, 0.05), (0.166, 0.092), (0.148, 0.108), (0.128, 0.09), (0, 0.09)],
            (0, 0, 0), ax, M['hub'], 32)                 # 크림색 휠
    W.lathe([(0, 0.08), (0.078, 0.082), (0.074, 0.112), (0.05, 0.128), (0, 0.134)],
            (0, 0, 0), ax, M['chrome'], 24)              # 휠캡
    for k in range(5):                                   # 회전이 보이도록 볼트
        a = k / 5 * 2 * math.pi
        W.lathe([(0, 0.082), (0.017, 0.082), (0.014, 0.103), (0, 0.106)],
                (0, 0.104 * math.sin(a), 0.104 * math.cos(a)), ax, M['dark'], 8)


# ------------------------------------------------------------------ 조립
def _v_empty(ctx, name, parent=None, loc=(0, 0, 0)):
    ob = bpy.data.objects.new(PREFIX + name, None)
    ob.empty_display_size = 0.2
    ctx.coll.objects.link(ob)
    ob.parent = parent
    ob.location = loc
    return ob


def build_van(ctx):
    M = _v_materials()
    root = _v_empty(ctx, 'van_root')
    body = _v_empty(ctx, 'van_body', root)
    shell, trim, glass, lamps, tails, decal, rack, cargo, chassis = (_v_Buf() for _ in range(9))
    Y = _v_body_shell(shell, M)
    _v_trim(trim, M, Y)
    _v_windows(trim, glass, M)
    _v_front_parts(trim, lamps, decal, M)
    _v_bumpers(trim, M)
    _v_decals(decal, M)
    _v_rear_parts(trim, glass, tails, decal, M)
    _v_chassis(chassis, M)
    _v_rack(rack, cargo, M)
    for name, buf, sharp in (('van_shell', shell, 50), ('van_trim', trim, 40), ('van_glass', glass, 40),
                             ('van_lamps', lamps, 50), ('van_tails', tails, 40), ('van_decal', decal, 30),
                             ('van_rack', rack, 40), ('van_cargo', cargo, 40), ('van_chassis', chassis, 40)):
        buf.obj(ctx, name, body, sharp)

    pivots, wheels, pos = [], [], []
    meshes = {}
    for tag, s, f in (('FL', -1, 1), ('FR', 1, 1), ('RL', -1, -1), ('RR', 1, -1)):
        p = (s * _V_WX, f * _V_WY, _V_WR)
        piv = _v_empty(ctx, 'van_pivot_' + tag, root, p)
        if s not in meshes:
            buf = _v_Buf()
            _v_wheel(buf, s, M)
            ob = buf.obj(ctx, 'van_wheel_' + tag, piv, 40)
            meshes[s] = ob.data
        else:
            ob = bpy.data.objects.new(PREFIX + 'van_wheel_' + tag, meshes[s])
            ctx.coll.objects.link(ob)
            ob.parent = piv
        pivots.append(piv)
        wheels.append(ob)
        pos.append(p)

    lights = []
    for s in (-1, 1):
        ld = bpy.data.lights.new(PREFIX + 'van_headlight', 'SPOT')
        ld.color = (1.0, 0.78, 0.45)
        ld.energy = 45.0
        ld.spot_size = math.radians(62)
        ld.spot_blend = 0.7
        ld.shadow_soft_size = 0.08
        ld.use_shadow = False
        lo = bpy.data.objects.new(PREFIX + 'van_headlight', ld)
        ctx.coll.objects.link(lo)
        lo.parent = body
        lo.location = (s * 0.305, _V_L + 0.13, 0.69)
        lo.rotation_euler = (math.radians(81), 0, math.radians(-s * 2))
        lights.append(lo)

    strength = next(n for n in M['tail'].node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Emission Strength']

    def brake_mat_set(on):
        strength.default_value = 2.8 if on else 0.7

    if 'add_fog' in ctx.h:
        for m in M.values():
            ctx.h['add_fog'](m)

    ctx.h.update(van_root=root, van_body=body, wheel_pivots=pivots, wheel_meshes=wheels, wheel_pos=pos,
                 wheel_radius=_V_WR, headlights=lights, brake_mat_set=brake_mat_set)

# ================================================================== 게임 로직
def _clamp(v, a, b): return a if v < a else b if v > b else v
def _wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
def _ease(k, dt): return 1.0 - math.exp(-k * dt)
def _smooth(t): t = _clamp(t, 0.0, 1.0); return t * t * (3 - 2 * t)

class Sim:
    """밴 물리와 규칙(bpy 비의존). steer 는 +가 왼쪽(반시계), 길 위 단위는 미터"""
    CIRCLES = ((.74, .47), (0.0, .56), (-.74, .47))                    # (앞뒤 위치, 반지름) 충돌 원
    WHEELS = ((-.47, .78), (.47, .78), (-.47, -.78), (.47, -.78))       # FL FR RL RR
    VMAX, VREV, ACCEL, BRAKE = 7.9, 2.9, 4.4, 11.0
    LAT_SOFT, LAT_MAX = 3.6, 5.6                                       # 부드럽게 밀기 시작 / 한계
    COUNT = 3.0

    def __init__(self, track, start_s=None, time_limit=None, wheel_radius=.27):
        self.track = track; self.start_s = track.s_start if start_s is None else start_s
        self.limit = time_limit or TIME_LIMIT; self.wr = wheel_radius
        # 오두막 현관 계단과 우편함도 단단하게(위치는 오두막 중심 기준)
        cx, cy = track.cabin_pos; self.obs = track.obstacles + [dict(x=cx + x, y=cy + y, s=track.s_goal + 8, lat=x, r=r, kind='trunk', h=1.2) for x, y, r in ((2.05, -5.6, .14), (-1, -3.2, .6), (0, -3.2, .6), (1, -3.2, .6))]
        self.grid = {}                                                 # 장애물 격자(4m)
        for i, o in enumerate(self.obs):
            R = o['r'] + 1.3
            for cx in range(int((o['x'] - R) // 4), int((o['x'] + R) // 4) + 1):
                for cy in range(int((o['y'] - R) // 4), int((o['y'] + R) // 4) + 1):
                    self.grid.setdefault((cx, cy), []).append(i)
        self.reset()

    def reset(self):
        self.x, self.y, self.yaw = self.track.at(self.start_s)
        self.vx = self.vy = self.speed = self.vlat = self.yaw_rate = 0.0
        self.steer = self.steer_angle = 0.0; self.kick = 0.0           # kick: 충돌로 생긴 회전
        self.bounce = self.vb = self.roll = self.vr = self.pitch = self.vp = 0.0
        self.wheel_spin = [0.0] * 4; self.wheel_z = [0.0] * 4; self.wet = [0.0] * 4; self.wet_i = [None] * 4
        self.time = 0.0; self.hits = 0; self.events = []; self.count = 0.0; self.end_t = 0.0
        self.braking = False; self.shake = 0.0; self.dist = 0.0; self.stuck = 0.0; self.last_hit = -9.0; self.clock = 0.0; self.touch = {}
        self.s, self.lat, self.idx = self.track.locate(self.x, self.y); self.state = 'title'
        self._ground(None)

    def begin(self): self.reset(); self.state = 'count'; self.count = self.COUNT
    @property
    def left(self): return max(0.0, self.limit - self.time)
    @property
    def progress(self):
        t = self.track; return _clamp((self.s - t.s_start) / (t.s_goal - t.s_start), 0, 1)
    def stars(self):
        """제한 시간과 충돌 횟수로 매기는 별 1~3개"""
        if self.left > self.limit * .25 and self.hits <= 2: return 3
        return 2 if self.left > self.limit * .1 and self.hits <= 7 else 1

    def step(self, dt, throttle=0.0, steer=0.0, brake=False):
        n = max(1, int(round(dt * 120))); h = dt / n
        for _ in range(n): self._sub(h, throttle, steer, brake)

    # ---- 한 서브스텝
    def _sub(self, h, thr, st, brake):
        self.clock += h; tr = self.track
        if self.state == 'count':
            self.count -= h
            if self.count <= 0: self.state = 'play'; self.events.append(dict(kind='go'))
        if self.state == 'play': self.time += h
        elif self.state == 'win': thr, st, brake = self._park(); self.end_t += h
        elif self.state == 'fail': thr, st, brake = 0.0, 0.0, True; self.end_t += h
        else: thr, st, brake = 0.0, 0.0, True

        # 조향: 누르면 빠르게, 떼면 더 빨리 부드럽게 중앙으로. 고속일수록 완만
        v0 = abs(self.speed)
        k = (9.5 if st == 0 or st * self.steer < 0 else 7.5) / (1 + v0 * .045)
        self.steer += (st - self.steer) * _ease(k, h)
        if st == 0 and abs(self.steer) < .002: self.steer = 0.0

        fx, fy = -math.sin(self.yaw), math.cos(self.yaw); rx, ry = fy, -fx
        vf = self.vx * fx + self.vy * fy; vl = self.vx * rx + self.vy * ry
        old_vf = vf; wet = sum(1 for w in self.wet if w > 0) * .25
        off = _clamp((abs(self.lat) - tr.HALF_W) / 1.6, 0, 1)

        # 앞뒤 힘
        a = 0.0; self.braking = False
        if brake:
            self.braking = True
        elif thr > 0:
            if vf < -.1: a += 9.0 * thr
            else: a += self.ACCEL * thr * max(0.0, 1 - (vf / self.VMAX) ** 2)
        elif thr < 0:
            if vf > .25: a -= 9.0 * -thr; self.braking = True
            else: a -= 3.4 * -thr * max(0.0, 1 + vf / self.VREV)
        res = .10 * v0 + (0.9 if thr == 0 else 0.0)                    # 구름 저항
        res += wet * (.35 * v0 + .085 * v0 * v0)                       # 물의 저항
        res += off * (.55 * v0 + .10 * v0 * v0)                        # 풀숲
        if brake: res += self.BRAKE * (1 - .35 * wet)
        vf += a * h
        vf = math.copysign(max(0.0, abs(vf) - res * h), vf)
        grip = (4.0 if brake and v0 > 2 else 10.0) * (1 - .5 * wet) * (1 - .3 * off)
        vl *= math.exp(-grip * h)

        # 선회: 저속은 회전 반경 2m, 고속은 회전율 약 1.1rad/s 로 제한
        kappa = .5 / (1 + (vf / 4.9) ** 2) * self.steer
        self.yaw_rate += (vf * kappa - self.yaw_rate) * _ease(14, h)
        self.kick *= math.exp(-6 * h)
        self.yaw = _wrap(self.yaw + (self.yaw_rate + self.kick) * h)
        self.vx = fx * vf + rx * vl; self.vy = fy * vf + ry * vl

        self._edge(h)
        self._unstick(h, thr)
        self.x += self.vx * h; self.y += self.vy * h
        self._collide()
        self.s, self.lat, self.idx = tr.locate(self.x, self.y, self.idx, 14)

        fx, fy = -math.sin(self.yaw), math.cos(self.yaw)
        self.speed = self.vx * fx + self.vy * fy; self.vlat = self.vx * fy - self.vy * fx
        self.dist += abs(self.speed) * h
        lock = brake and abs(self.speed) > .5
        for i in range(4): self.wheel_spin[i] = (self.wheel_spin[i] - self.speed * h / self.wr * (.35 if lock else 1)) % (2 * math.pi)
        self.steer_angle = self.steer * (.52 - .024 * min(abs(self.speed), 8))
        self._ground(h, (self.speed - old_vf) / h, self.speed * self.yaw_rate)
        self.shake *= math.exp(-5 * h)

        if self.state == 'play':
            if self.s >= tr.s_goal and abs(self.lat) < tr.HALF_W + 2.6: self.state = 'win'; self.events.append(dict(kind='win'))
            elif self.time >= self.limit: self.time = self.limit; self.state = 'fail'; self.events.append(dict(kind='fail'))

    def _park(self):
        """도착 후 오두막 문 앞까지 스스로 굴러가 멈춘다"""
        tr = self.track; rest = tr.s_goal + 3.4 - self.s
        if rest < .12 or self.end_t > 6: return 0.0, 0.0, True
        want = min(3.6, math.sqrt(2 * 1.7 * rest)); v = self.speed
        tx, ty, _ = tr.at(self.s + 3.5); e = _wrap(math.atan2(-(tx - self.x), ty - self.y) - self.yaw)
        return _clamp((want - v) * .8, -.45 if v > .3 else 0, .6), _clamp(e * 1.8, -1, 1), False

    def _unstick(self, h, thr):
        """길 밖에서 느려진 채 가속하면 차머리를 길 쪽으로 돌려 주고, 계속 막히면 후진을 안내한다"""
        if self.state != 'play': self.stuck = 0.0; return
        if thr > 0 and abs(self.speed) < 2.5 and abs(self.lat) > self.track.HALF_W + .8:
            t = self.track.T[self.idx]; aim = math.atan2(-t[0], t[1]) + math.copysign(.6, self.lat)
            self.yaw = _wrap(self.yaw + _clamp(_wrap(aim - self.yaw), -1, 1) * 1.3 * h)
        if thr > 0 and abs(self.speed) < .6: self.stuck += h
        else: self.stuck = 0.0
        if self.stuck > 1.2: self.stuck = -3.0; self.events.append(dict(kind='stuck'))

    def _edge(self, h):
        """길에서 너무 멀어지면 안쪽으로 밀고, 한계선은 넘지 못하게 한다"""
        tr = self.track; n = tr.N[self.idx]; t = tr.T[self.idx]
        over = abs(self.lat) - self.LAT_SOFT; sg = 1 if self.lat > 0 else -1
        if over > 0:
            out = (self.vx * n[0] + self.vy * n[1]) * sg
            push = 3.2 * over + max(0.0, out) * 3.0 * over
            self.vx -= n[0] * sg * push * h; self.vy -= n[1] * sg * push * h
            if abs(self.lat) > self.LAT_MAX:
                out = (self.vx * n[0] + self.vy * n[1]) * sg; ex = abs(self.lat) - self.LAT_MAX
                if out > 0: self.vx -= n[0] * sg * out; self.vy -= n[1] * sg * out
                self.x -= n[0] * sg * ex; self.y -= n[1] * sg * ex
        lo, hi = tr.s_start - 6.0, tr.s_goal + 4.2
        ex = min(0.0, self.s - lo) + max(0.0, self.s - hi)
        if ex:
            vt = self.vx * t[0] + self.vy * t[1]
            if vt * ex > 0: self.vx -= t[0] * vt; self.vy -= t[1] * vt
            self.x -= t[0] * ex; self.y -= t[1] * ex

    def _collide(self):
        obs = self.obs
        near = self.grid.get((int(self.x // 4), int(self.y // 4)))
        if not near: return
        for _ in range(3):
            moved = False
            for i in near:
                o = obs[i]
                if (o['x'] - self.x) ** 2 + (o['y'] - self.y) ** 2 > (o['r'] + 1.25) ** 2: continue
                for ly, r in self.CIRCLES:
                    fx, fy = -math.sin(self.yaw), math.cos(self.yaw)
                    dx = self.x + fx * ly - o['x']; dy = self.y + fy * ly - o['y']
                    d = math.hypot(dx, dy); pen = r + o['r'] - d
                    if pen <= 0: continue
                    nx, ny = (dx / d, dy / d) if d > 1e-6 else (-fx, -fy); moved = True
                    self.x += nx * pen; self.y += ny * pen
                    lever = ly * (fx * ny - fy * nx)                   # 앞쪽이 밀리면 차체가 돌아간다
                    self.yaw += _clamp(lever * pen * .5, -.05, .05)
                    vn = self.vx * nx + self.vy * ny
                    if vn >= 0: continue
                    self._impact(i, o, nx, ny, -vn, lever)
            if not moved: break

    def _impact(self, i, o, nx, ny, vn, lever):
        fresh = self.clock - self.touch.get(i, -9) > .6 and self.clock - self.last_hit > .6 and vn > .7
        self.touch[i] = self.clock
        soft = 'mushroom' in o['kind']; e = .42 if fresh else .05
        self.vx += nx * vn * (1 + e); self.vy += ny * vn * (1 + e)
        if not fresh or self.state != 'play': return
        keep = .72 if soft else .58                                    # 스칠 때는 덜, 정면은 많이 잃는다
        keep = 1 - (1 - keep) * _clamp(vn / 3.5, .35, 1)
        self.vx *= keep; self.vy *= keep
        self.last_hit = self.clock; self.hits += 1; p = _clamp(vn / 6, .25, 1)
        self.kick += _clamp(lever * vn * .55, -1.6, 1.6)
        c, s = math.cos(self.yaw), math.sin(self.yaw); lx, ly = nx * c + ny * s, -nx * s + ny * c
        self.vb += .9 * p; self.vr += lx * 2.3 * p; self.vp += ly * 2.0 * p; self.shake = max(self.shake, p)
        self.events.append(dict(kind='hit', x=o['x'] + nx * o['r'], y=o['y'] + ny * o['r'], nx=nx, ny=ny, power=p, what=o['kind'], index=i))

    def _ground(self, h, acc=0.0, lat_acc=0.0):
        """바퀴 네 점의 지면으로 차대 자세를, 스프링-댐퍼로 차체 흔들림을 구한다"""
        tr = self.track; c, s = math.cos(self.yaw), math.sin(self.yaw); z = []
        for i, (lx, ly) in enumerate(self.WHEELS):
            wx, wy = self.x + lx * c - ly * s, self.y + lx * s + ly * c
            g = tr.height(wx, wy); z.append(g)
            pi, d = tr.puddle_at(wx, wy)
            if d > 0 and self.wet[i] <= 0 and abs(self.speed) > .8 and h:
                self.events.append(dict(kind='splash', wheel=i, x=wx, y=wy, z=tr.puddles[pi]['level'], speed=abs(self.speed), puddle=pi))
            self.wet[i] = max(0.0, d); self.wet_i[i] = pi if d > 0 else None
        self.wheel_z = z
        gz = sum(z) / 4; gp = math.atan(((z[0] + z[1]) - (z[2] + z[3])) / 2 / 1.56); gr = math.atan(((z[0] + z[2]) - (z[1] + z[3])) / 2 / .94)
        if h is None:
            self.z, self.gpitch, self.groll = gz, gp, gr; self.gvz = self.gvp = self.gvr = 0.0; self.zs = gz; return
        # 차대는 지면을 살짝 부드럽게 따라가고, 그 가속도가 차체를 흔든다
        k = _ease(38, h); nz = self.z + (gz - self.z) * k; np_ = self.gpitch + (gp - self.gpitch) * k; nr = self.groll + (gr - self.groll) * k
        az, ap, ar = (nz - self.z) / h - self.gvz, (np_ - self.gpitch) / h - self.gvp, (nr - self.groll) / h - self.gvr
        self.gvz += az; self.gvp += ap; self.gvr += ar; self.z, self.gpitch, self.groll = nz, np_, nr
        rough = min(1.0, abs(self.speed) / 6)                          # 잔돌: 거리의 함수라 정지하면 멎는다
        q = self.dist; jz = rough * (math.sin(q * 5.1) + math.sin(q * 8.3 + 1)) * 1.5; jr = rough * math.sin(q * 3.7 + 2) * 3.2
        acc = _clamp(acc, -12, 12)
        self.vb += -az * .9 + (-150 * self.bounce - 5.6 * self.vb + jz) * h
        self.vp += -ap * .75 + (-120 * (self.pitch - acc * .0062) - 5.4 * self.vp) * h
        self.vr += -ar * .75 + (-105 * (self.roll - lat_acc * .0085) - 4.8 * self.vr + jr) * h
        self.bounce = _clamp(self.bounce + self.vb * h, -.07, .22)
        self.pitch = _clamp(self.pitch + self.vp * h, -.14, .14); self.roll = _clamp(self.roll + self.vr * h, -.17, .17)

# ------------------------------------------------------------------ 물보라 · 부스러기
class Splash:
    """물방울·부스러기(메시 1개)와 부채꼴 물막·고리 파문(메시 1개)을 numpy 로 갱신"""
    NW, NC = 520, 110                                                  # 물방울, 부스러기 수
    COLS, ROWS, RINGS, SEG = 13, 8, 12, 28
    CHIP = dict(rock=((.20, .19, .15), (.12, .16, .06)), white_mushroom=((.80, .74, .60), (.55, .46, .33)),
                red_mushroom=((.62, .06, .03), (.80, .72, .58)), trunk=((.13, .08, .045), (.10, .15, .05)), mud=((.10, .06, .035), (.16, .10, .055)))

    def __init__(self, ctx):
        self.track = ctx.track; self.rng = np.random.default_rng(3); n = self.N = self.NW + self.NC
        self.p = np.zeros((n, 3)); self.v = np.zeros((n, 3)); self.life = np.zeros(n); self.size = np.zeros(n)
        self.col = np.ones((n, 3)); self.nw = self.nc = 0; self.acc = np.zeros(4); self.t = 0.0; self.live = True
        o = np.array([(0, 0, 1.3), (1, 0, -.1), (0, 1, -.1), (-1, 0, -.1), (0, -1, -.1), (0, 0, -.9)])
        f = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4)]); self.tpl = o
        faces = (f[None] + np.arange(n)[:, None, None] * 6).reshape(-1, 3)
        mi = (np.repeat(np.arange(n), 8) >= self.NW).astype(int)
        self.drops = new_mesh_obj(ctx, 'Drops', np.zeros((n * 6, 3)), faces, (self._mat_drop(ctx), self._mat_chip(ctx)), mi)
        self.drops.data.attributes.new('tint', 'FLOAT_COLOR', 'POINT')
        # 물막: 바퀴 4개 부채 + 고리
        q = []; C, R = self.COLS, self.ROWS
        for w in range(4):
            b = w * C * R
            q += [(b + i * R + j, b + (i + 1) * R + j, b + (i + 1) * R + j + 1, b + i * R + j + 1) for i in range(C - 1) for j in range(R - 1)]
        self.nf = 4 * C * R; S = self.SEG
        for k in range(self.RINGS):
            b = self.nf + k * S * 3
            for ring in (0, S): q += [(b + ring + i, b + ring + (i + 1) % S, b + ring + S + (i + 1) % S, b + ring + S + i) for i in range(S)]
        self.sv = np.zeros((self.nf + self.RINGS * S * 3, 3)); self.sa = np.zeros(len(self.sv))
        self.sheet = new_mesh_obj(ctx, 'WaterSheet', self.sv, np.array(q), (self._mat_sheet(),))
        self.sheet.data.attributes.new('fade', 'FLOAT', 'POINT'); self.sheet.visible_shadow = False
        self.amp = np.zeros(4); self.ring = [dict(t=9.0, x=0, y=0, z=0, r=1) for _ in range(self.RINGS)]; self.kr = 0; self.ring_wait = 0.0
        a = np.linspace(0, 2 * math.pi, S, endpoint=False); self.circ = np.stack([np.cos(a), np.sin(a)], 1)
        self._upload()

    @staticmethod
    def _principled(name, **kw):
        m = bpy.data.materials.new(PREFIX + name)
        if not m.node_tree: m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        for k, v in kw.items(): b.inputs[k.replace('_', ' ')].default_value = v
        return m, b
    def _mat_drop(self, ctx):
        m, b = self._principled('Drop', Base_Color=(.62, .74, .76, 1), Roughness=.08, Emission_Color=(.75, .9, .95, 1), Emission_Strength=.22)
        if 'add_fog' in ctx.h: ctx.h['add_fog'](m)
        return m
    def _mat_chip(self, ctx):
        m, b = self._principled('Chip', Roughness=.85); t = m.node_tree
        n = t.nodes.new('ShaderNodeAttribute'); n.attribute_name = 'tint'; t.links.new(n.outputs['Color'], b.inputs['Base Color'])
        if 'add_fog' in ctx.h: ctx.h['add_fog'](m)
        return m
    def _mat_sheet(self):
        m, b = self._principled('Sheet', Base_Color=(.70, .80, .80, 1), Roughness=.12, Emission_Color=(.8, .93, .95, 1), Emission_Strength=.16)
        t = m.node_tree; n = t.nodes.new('ShaderNodeAttribute'); n.attribute_name = 'fade'; t.links.new(n.outputs['Fac'], b.inputs['Alpha'])
        m.surface_render_method = 'DITHERED'; return m

    def clear(self):
        self.life[:] = 0; self.amp[:] = 0; self.live = True
        for r in self.ring: r['t'] = 9.0
    def _emit(self, k, pos, vel, spread, size, life, chip=None):
        """물방울(chip=None) 또는 부스러기를 k개 뿌린다"""
        k = int(k); g = self.rng
        if k <= 0: return
        if chip is None: i = (self.nw + np.arange(k)) % self.NW; self.nw = int(i[-1]) + 1
        else: i = self.NW + (self.nc + np.arange(k)) % self.NC; self.nc = int(i[-1]) - self.NW + 1
        self.p[i] = np.asarray(pos) + g.normal(0, .05, (k, 3)); self.v[i] = np.asarray(vel) + g.normal(0, 1, (k, 3)) * spread
        self.size[i] = size * g.uniform(.45, 1.25, k); self.life[i] = life * g.uniform(.7, 1.3, k)
        if chip is not None:
            c = np.array(self.CHIP[chip]); m = g.random((k, 1)); self.col[i] = c[0] * m + c[1] * (1 - m)
        self.live = True
    def add_ring(self, x, y, z, r):
        self.ring[self.kr].update(t=0.0, x=x, y=y, z=z + .015, r=r); self.kr = (self.kr + 1) % self.RINGS; self.live = True

    def update(self, dt, sim, events):
        self.t += dt; g = self.rng; tr = self.track; c, s = math.cos(sim.yaw), math.sin(sim.yaw); V = abs(sim.speed); vel = np.array((sim.vx, sim.vy, 0.0))
        for e in events:
            if e['kind'] == 'splash':
                sg = -1 if e['wheel'] % 2 == 0 else 1; f = min(1.0, e['speed'] / 6); out = np.array((c * sg, s * sg, 0))
                for q in (.3, .62, .95):                               # 낮고 멀리 ~ 높고 가깝게, 부채꼴로
                    self._emit(5 + 19 * f, (e['x'], e['y'], e['z'] + .05), out * e['speed'] * (.62 - .42 * q) + vel * .32 + np.array((0, 0, 1.3 + 3.6 * f * q)), .55 * f + .15, .023, 1.1)
                self.add_ring(e['x'], e['y'], e['z'], 1.0 + f)
            elif e['kind'] == 'hit':
                z = tr.height(e['x'], e['y']); k = 10 + 26 * e['power']; d = np.array((e['nx'], e['ny'], 0)) * 1.3
                self._emit(k, (e['x'], e['y'], z + .45), d + vel * .3 + np.array((0, 0, 2.0)), 1.0, .036, 1.2, e['what'])
                self._emit(6, (e['x'], e['y'], z + .1), d + np.array((0, 0, 1.4)), .8, .03, .9, 'mud')
        self.ring_wait -= dt
        for i, (lx, ly) in enumerate(sim.WHEELS):
            wx, wy = sim.x + lx * c - ly * s, sim.y + lx * s + ly * c; sg = -1 if lx < 0 else 1
            wet = sim.wet[i] > 0 and V > .8; self.acc[i] += dt * V * (15 if wet else (.7 if V > 4 else 0)); k = int(self.acc[i]); self.acc[i] -= k
            self.amp[i] += ((min(1.0, V / 5.5) * (.8 if ly < 0 else 1) if wet else 0) - self.amp[i]) * _ease(18 if wet else 9, dt)
            if wet:
                z = tr.puddles[sim.wet_i[i]]['level']; out = np.array((c * sg, s * sg, 0)); q = g.random()
                self._emit(k, (wx + out[0] * .12, wy + out[1] * .12, z + .05), out * V * (.6 - .38 * q) + vel * .28 + np.array((0, 0, .9 + V * .52 * (.25 + q))), .11 * V, .020, 1.0)
                if self.ring_wait <= 0 and i > 1: self.add_ring(wx, wy, z, .8 + V * .14); self.ring_wait = .16
            elif k and self.track.wet is not None:                     # 젖은 흙길에서 튀는 진흙
                if tr._bil(tr.wet, wx, wy) > .25 or g.random() < .3:
                    self._emit(k, (wx, wy, sim.wheel_z[i] + .05), vel * .35 + np.array((c * sg * .5, s * sg * .5, 1.5)), .45, .02, .7, 'mud')
        if not self.live: return
        a = self.life > 0
        if a.any():                                                    # 포물선 + 공기저항
            self.life[a] -= dt; self.v[a, 2] -= 9.8 * dt; self.v[a] *= math.exp(-.75 * dt); self.p[a] += self.v[a] * dt
            self.life[a & (self.p[:, 2] < tr.heights(self.p[:, 0], self.p[:, 1]) - .02)] = 0
        busy = a.any() or self.amp.max() > .01 or any(r['t'] < 1.5 for r in self.ring)
        self._fans(sim, c, s, vel); self._rings(dt); self._upload(); self.live = busy

    def _fans(self, sim, c, s, vel):
        C, R = self.COLS, self.ROWS; V = abs(sim.speed); q = np.linspace(0, 1, C)[:, None]; r = np.linspace(0, 1, R)[None]
        for i, (lx, ly) in enumerate(sim.WHEELS):
            b = i * C * R; A = self.amp[i]; sl = slice(b, b + C * R)
            if A < .02: self.sa[sl] = 0; self.sv[sl] = (sim.x, sim.y, sim.z - 1); continue
            sg = -1 if lx < 0 else 1; wx, wy = sim.x + lx * c - ly * s, sim.y + lx * s + ly * c
            el = .30 + q * .95; v0 = (1.5 + .50 * V) * A               # 열마다 다른 발사각 = 부채꼴
            rim = .72 + .5 * vnoise(q * 6 + i * 9, np.full_like(q, self.t * 9), 5)
            t = r * rim * .46 * A; out = np.cos(el) * v0 * t * sg; back = t * (.55 + .25 * (1 - q))
            zz = np.sin(el) * v0 * t - 4.9 * t * t + (sim.wheel_z[i] + .06)
            self.sv[sl, 0] = (wx + c * (out + sg * .1) - vel[0] * back).ravel(); self.sv[sl, 1] = (wy + s * (out + sg * .1) - vel[1] * back).ravel(); self.sv[sl, 2] = zz.ravel()
            stripe = .30 + .70 * vnoise(q * 11 + i * 5, r * 2.5 - self.t * 11, 8)
            self.sa[sl] = (A * .85 * stripe * (1 - r ** 1.6) * np.minimum(1, (q + .06) * 5) * np.minimum(1, (1.06 - q) * 4)).ravel()

    def _rings(self, dt):
        S = self.SEG
        for k, g in enumerate(self.ring):
            b = self.nf + k * S * 3; g['t'] += dt; f = g['t'] / 1.3
            if f >= 1: self.sa[b:b + S * 3] = 0; self.sv[b:b + S * 3] = (g['x'], g['y'], g['z'] - .6); continue
            R = .15 + g['r'] * (1 - (1 - f) ** 1.7); w = .05 + .07 * f
            for j, (rr, al, dz) in enumerate(((R - w, 0, 0), (R, .55 * (1 - f) ** 1.3, .02 * (1 - f)), (R + w, 0, 0))):
                sl = slice(b + j * S, b + (j + 1) * S)
                self.sv[sl, 0] = g['x'] + self.circ[:, 0] * rr; self.sv[sl, 1] = g['y'] + self.circ[:, 1] * rr; self.sv[sl, 2] = g['z'] + dz; self.sa[sl] = al

    def _upload(self):
        sp = np.linalg.norm(self.v, axis=1); d = self.v / np.maximum(sp, 1e-6)[:, None]; d[sp < 1e-4] = (0, 0, 1)
        e = np.cross(d, (.31, .95, .05)); e /= np.maximum(np.linalg.norm(e, axis=1), 1e-6)[:, None]; f = np.cross(d, e)
        sz = np.where(self.life > 0, self.size * np.clip(self.life * 5, 0, 1), 0); ln = sz * (1 + np.where(np.arange(self.N) < self.NW, .55, .05) * np.minimum(sp, 7))
        T = self.tpl; P = np.where(self.life > 0, 1.0, 0.0)[:, None] * self.p + (self.life <= 0)[:, None] * self._park_pos()
        co = P[:, None] + e[:, None] * (T[None, :, 0, None] * sz[:, None, None]) + f[:, None] * (T[None, :, 1, None] * sz[:, None, None]) + d[:, None] * (T[None, :, 2, None] * ln[:, None, None])
        me = self.drops.data; me.attributes['position'].data.foreach_set('vector', co.astype(np.float32).ravel())
        rgba = np.ones((self.N, 6, 4), np.float32); rgba[..., :3] = self.col[:, None]
        me.attributes['tint'].data.foreach_set('color', rgba.ravel()); me.update()
        me = self.sheet.data; me.attributes['position'].data.foreach_set('vector', self.sv.astype(np.float32).ravel())
        me.attributes['fade'].data.foreach_set('value', self.sa.astype(np.float32)); me.update()
    def _park_pos(self):
        """죽은 입자는 크기 0으로 살아 있는 입자 근처에 모아 경계 상자가 커지지 않게 한다"""
        a = self.life > 0; return self.p[a][0] if a.any() else self.p[0]

# ------------------------------------------------------------------ 카메라
class ChaseCam:
    def __init__(self, ctx, scene):
        cd = bpy.data.cameras.new(PREFIX + 'Camera'); self.ob = bpy.data.objects.new(PREFIX + 'Camera', cd); ctx.coll.objects.link(self.ob)
        cd.clip_start = .05; cd.clip_end = 160; cd.show_passepartout = False; cd.dof.use_dof = True; cd.dof.aperture_fstop = .3; cd.sensor_width = 36
        scene.camera = self.ob; ctx.h['camera'] = self.ob; self.track = ctx.track; self.obs = ctx.track.obstacles; self.t = 0.0; self.reset()
    def reset(self): self.ang = None; self.dist = 4.6; self.mix = 0.0; self.zoff = None; self.win = 0.0; self.pull = 1.0

    def update(self, dt, sim, aspect):
        self.t += dt; tr = self.track; st = sim.state; van = Vector((sim.x, sim.y, sim.z))
        if self.ang is None: self.ang = sim.yaw
        self.ang += _wrap(sim.yaw - self.ang) * _ease(3.4, dt); f = _clamp(abs(sim.speed) / 7.2, 0, 1)
        self.dist += (4.6 + 2.2 * f - self.dist) * _ease(1.8, dt)
        self.mix += ((0.0 if st == 'title' else 1.0) - self.mix) * _ease(60, dt) if st == 'title' else (1 - self.mix) and dt / 2.3
        self.mix = _clamp(self.mix, 0, 1); m = _smooth(self.mix)
        self.win = min(1.0, self.win + dt / 4.0) if st == 'win' else 0.0; w = _smooth(self.win)
        # 밴 중심 극좌표: 시작 화면(앞쪽에서 천천히 도는 샷) -> 추적 -> 도착 샷
        side = math.pi - (.62 + .42 * math.sin(self.t * .16)); a = side * (1 - m) + (.42 * w + .05) * m
        rad = 5.0 * (1 - m) + self.dist * self.pull * m + 5.2 * w; hgt = 1.15 * (1 - m) + (1.75 + .30 * f) * m + 2.7 * w + 5.0 * m * (1 - m)
        b = self.ang + a; p = Vector((van.x + math.sin(b) * rad, van.y - math.cos(b) * rad, 0))
        s, lat, k = tr.locate(p.x, p.y, sim.idx, 60); lim = 2.1 + 2.2 * w
        if abs(lat) > lim: d = _clamp(lat, -lim, lim) - lat; p.x += tr.N[k][0] * d; p.y += tr.N[k][1] * d
        g = max(tr.height(p.x + i, p.y + j) for i in (-.4, 0, .4) for j in (-.4, 0, .4))
        z = max(sim.z + hgt, g + .75); self.zoff = z if self.zoff is None else self.zoff + (z - self.zoff) * _ease(5, dt)
        p.z = max(self.zoff, g + .45)
        for o in self.obs:                                             # 카메라가 장애물 속에 들어가지 않게
            dx, dy = p.x - o['x'], p.y - o['y']; R = o['r'] * (2.0 if 'mush' in o['kind'] else 1.0) + .3
            if abs(dx) < R and abs(dy) < R and dx * dx + dy * dy < R * R and p.z < tr.height(o['x'], o['y']) + o['h'] + .25:
                q = R / max(.05, math.hypot(dx, dy)); p.x, p.y = o['x'] + dx * q, o['y'] + dy * q
        dx, dy = p.x - van.x, p.y - van.y; full = math.hypot(dx, dy) + 1e-6; want = 1.0   # 밴을 가리는 장애물이 있으면 그 앞으로 당긴다
        for o in self.obs if m > .9 and w == 0 else ():
            ox, oy = o['x'] - van.x, o['y'] - van.y; q = (ox * dx + oy * dy) / full
            if 1.2 < q < full + .6 and abs(ox * dy - oy * dx) / full < o['r'] * (1.9 if 'mush' in o['kind'] else 1.0) + .25:
                if tr.height(o['x'], o['y']) + o['h'] > sim.z + .9 + (p.z - sim.z - .9) * min(1, q / full): want = min(want, max(.52, (q - o['r'] - .5) / (self.dist or 1)))
        self.pull += (want - self.pull) * _ease(7 if want < self.pull else 1.5, dt)
        fw = Vector((-math.sin(self.ang), math.cos(self.ang), 0))
        look = van + Vector((0, 0, .75)) * (1 - m) + (fw * (1.5 + .9 * f) + Vector((0, 0, .85))) * m
        cx, cy = tr.cabin_pos; look = look.lerp(Vector((van.x * .45 + cx * .55, van.y * .45 + cy * .55, sim.z + 1.4)), w)
        if sim.shake > .01:
            e = sim.shake * .07; p += Vector((math.sin(self.t * 47), math.sin(self.t * 39 + 1), math.sin(self.t * 53 + 2))) * e
        ob = self.ob; ob.location = p; ob.rotation_euler = (look - p).to_track_quat('-Z', 'Y').to_euler()
        cd = ob.data; wide = _clamp(aspect / 1.78, .6, 1)              # 세로로 긴 창에서도 밴이 잘리지 않게
        mid = 4 * m * (1 - m); cd.lens = (31 * (1 - m) + (29.5 - 4 * f) * m - 11 * mid - 3 * w) * wide; cd.shift_x = -.17 * (1 - m) + (.17 * w if aspect > 1.3 else 0)   # 옆을 지날 때는 넓게
        fd = (van + Vector((0, 0, .8)) - p).length; cd.dof.focus_distance = max(.6, fd - .9); cd.dof.aperture_fstop = .42 + .6 * w + .35 * (1 - m)

# ------------------------------------------------------------------ 화면 표시(HUD)
CREAM, INK, RED, MOSS, GOLD = (.965, .93, .85), (.21, .15, .11), (.72, .20, .15), (.40, .47, .27), (.93, .68, .27)

class Hud:
    def __init__(self): self.sh = self.quad = None; self.flash = 0.0; self.toast = ''; self.toast_t = 0.0; self.cover = 1.0; self.best = None; self.go_t = 9.0
    def _init(self):
        I = gpu.types.GPUShaderCreateInfo(); io = gpu.types.GPUStageInterfaceInfo('fm_hud_io'); io.smooth('VEC2', 'p')
        I.push_constant('MAT4', 'mvp'); I.push_constant('VEC4', 'rect'); I.push_constant('VEC4', 'color'); I.push_constant('VEC4', 'edge'); I.push_constant('VEC4', 'style')
        I.vertex_in(0, 'VEC2', 'pos'); I.vertex_out(io); I.fragment_out(0, 'VEC4', 'frag')
        I.vertex_source('void main(){ p = pos * (rect.zw + vec2(style.y + 1.0)); gl_Position = mvp * vec4(rect.xy + p, 0.0, 1.0); }')
        I.fragment_source('''void main(){ vec2 q = abs(p) - rect.zw + style.x; float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - style.x;
            vec4 c = style.z > 0.0 ? mix(color, edge, smoothstep(-0.7, 0.7, d + style.z)) : color;
            c.a *= 1.0 - smoothstep(-style.y, style.y, d); frag = vec4(mix(c.rgb / 12.92, pow((c.rgb + 0.055) / 1.055, vec3(2.4)), step(0.04045, c.rgb)), c.a); }''')
        self.sh = gpu.shader.create_from_info(I); self.quad = batch_for_shader(self.sh, 'TRI_STRIP', {'pos': ((-1, -1), (1, -1), (-1, 1), (1, 1))})

    # ---- 그리기 도우미 (u = 화면 크기에 비례하는 단위)
    def box(self, x, y, w, h, col, a=1.0, r=0.0, soft=.75, edge=None, ew=0.0):
        """왼쪽 아래 (x,y) 크기 (w,h) 둥근 사각형. soft 가 크면 그림자·번짐"""
        s = self.sh; s.bind(); s.uniform_float('mvp', self.mvp); s.uniform_float('rect', (x + w / 2, y + h / 2, w / 2, h / 2)); s.uniform_float('color', (*col, a))
        s.uniform_float('edge', (*(edge or col), a)); s.uniform_float('style', (min(r, w / 2, h / 2), soft, ew if edge else 0, 0)); self.quad.draw(s)
    def width(self, t, size): blf.size(0, size); return blf.dimensions(0, t)[0]
    def text(self, t, x, y, size, col=INK, a=1.0, align=0, bold=0.0, shadow=0.0, track=0.0):
        """align 0 왼쪽 / 1 가운데 / 2 오른쪽. bold 는 덧그리기 폭(크기 비율), y 는 글자 밑선"""
        blf.size(0, size); w = blf.dimensions(0, t)[0] + track * max(0, len(t) - 1); x -= w * align / 2
        if shadow: blf.enable(0, blf.SHADOW); blf.shadow(0, 5, .05, .06, .04, shadow * a); blf.shadow_offset(0, 0, -max(1, int(size * .04)))
        blf.color(0, *col, a); o = size * bold
        for dx in ((-o, o, 0) if o else (0,)):
            cx = x + dx
            if track:
                for ch in t: blf.position(0, cx, y, 0); blf.draw(0, ch); cx += blf.dimensions(0, ch)[0] + track
            else: blf.position(0, cx, y, 0); blf.draw(0, t)
        if shadow: blf.disable(0, blf.SHADOW)
        gpu.state.blend_set('ALPHA'); return w
    def card(self, x, y, w, h, a=.93, r=14):
        u = self.u; self.box(x - 2 * u, y - 7 * u, w + 4 * u, h + 4 * u, (.06, .07, .04), .34 * a, r * u, 13 * u)
        self.box(x, y, w, h, CREAM, a, r * u, .75, (.80, .72, .58), 1.6 * u)
    def tri(self, pts, col, a=1.0):
        s = gpu.shader.from_builtin('UNIFORM_COLOR'); s.bind(); s.uniform_float('color', (*col, a)); batch_for_shader(s, 'TRIS', {'pos': [(*p, 0) for p in pts]}).draw(s)
    def key(self, x, y, label, h=30, minw=30):
        """키캡. 그린 폭을 돌려준다"""
        u = self.u; w = max(minw * u, self.width(label, 15 * u) + 18 * u)
        self.box(x, y - 3 * u, w, h * u, (.62, .52, .40), 1, 7 * u); self.box(x, y, w, h * u, (.99, .965, .90), 1, 7 * u, .75, (.74, .65, .52), 1.3 * u)
        self.text(label, x + w / 2, y + (h / 2 - 5.4) * u, 15 * u, INK, align=1); return w
    def keys(self, x, y, labels, desc, size=16, col=INK):
        u = self.u
        for l in labels: x += self.key(x, y, l) + 5 * u
        return x + 7 * u + self.text(desc, x + 7 * u, y + 9.5 * u, size * u, col)
    def house(self, x, y, s, a=1.0):
        """작은 오두막 표시 (x 가운데, y 바닥)"""
        self.box(x - s * .42, y, s * .84, s * .58, (.50, .32, .20), a, s * .06); self.tri([(x - s * .62, y + s * .52), (x + s * .62, y + s * .52), (x, y + s * 1.08)], RED, a)
        self.box(x - s * .13, y, s * .26, s * .36, (1, .80, .38), a, s * .05)

    # ---- 전체 화면
    def draw(self, g, W, H):
        if self.sh is None: self._init()
        self.mvp = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
        u = self.u = _clamp(min(W / 1000, H / 720), .45, 4.0); self.W, self.H = W, H; gpu.state.blend_set('ALPHA'); gpu.state.depth_test_set('NONE')
        sim = g.sim
        if sim:
            st = sim.state
            if g.paused: self.play(sim); self.pause()
            elif st == 'title': self.title()
            else:
                a = 1.0 if st in ('count', 'play') else 1 - _smooth(sim.end_t / .5)
                if a > 0 and st != 'count': self.play(sim, a)
                elif st == 'count': self.play(sim, _smooth((sim.COUNT - sim.count - 1.2) / .8))
                if st == 'count' or (st == 'play' and sim.time < .9): self.countdown(sim)
                if st in ('win', 'fail'): self.result(sim)
        if self.toast_t > 0:
            a = min(1.0, self.toast_t * 2); w = self.width(self.toast, 15 * u) + 34 * u
            self.box(W / 2 - w / 2, 26 * u, w, 34 * u, (.13, .13, .09), .62 * a, 17 * u); self.text(self.toast, W / 2, 37 * u, 15 * u, CREAM, a, 1)
        if self.cover > 0:                                             # 준비 중 가림막
            a = _smooth(self.cover); self.box(-2, -2, W + 4, H + 4, (.105, .14, .10), a); a = _smooth((self.cover - .55) / .45)
            self.text('우돌이 배달', W / 2, H / 2 + 4 * u, 46 * u, CREAM, a, 1, .012); self.text('숲을 준비하는 중…  처음에는 조금 걸릴 수 있어요', W / 2, H / 2 - 36 * u, 17 * u, (.80, .80, .66), a, 1)
        gpu.state.blend_set('NONE')

    def play(self, sim, a=1.0):
        if a <= 0: return
        u, W, H = self.u, self.W, self.H; m = 24 * u; T = 72 * u; y = H - m - T
        # 남은 시간
        left = sim.left; low = left < 15 and sim.state == 'play'; pulse = .5 + .5 * math.sin(sim.clock * 7) if low else 0
        w = 156 * u; self.card(m, y, w, T, .92 * a); self.text('남은 시간', m + 18 * u, y + 47 * u, 14 * u, (.45, .36, .28), a)
        c = tuple(i * (1 - pulse * .8) + r * pulse * .8 for i, r in zip(INK, (.86, .16, .10))) if low else INK
        t = math.ceil(left * 10 - 1e-6); self.text(f'{t // 600}:{t % 600 // 10:02d}', m + 17 * u, y + 13 * u, 31 * u, c, a, bold=.012)
        self.text(f'.{t % 10}', m + 17 * u + self.width(f'{t // 600}:{t % 600 // 10:02d}', 31 * u) + 2 * u, y + 13 * u, 19 * u, c, a)
        # 부딪힘
        w = 128 * u; x = W - m - w; k = self.flash; self.card(x, y, w, T, .92 * a)
        if k > 0: self.box(x, y, w, T, RED, .38 * k * a, 14 * u)
        self.text('부딪힘', x + w - 18 * u, y + 47 * u, 14 * u, (.45, .36, .28), a, 2)
        cw = self.width('회', 16 * u); self.text('회', x + w - 18 * u, y + 14 * u, 16 * u, INK, a, 2); self.text(str(sim.hits), x + w - 24 * u - cw, y + 13 * u, 31 * u, INK, a, 2, .012)
        # 진행 막대: 가운데, 양쪽 카드와 겹치지 않는 폭
        w = min(560 * u, W - 2 * (m + 156 * u + 28 * u)); x = W / 2 - w / 2; yb = H - m - 40 * u; tr = sim.track; L = tr.s_goal - tr.s_start
        self.box(x - 20 * u, yb - 15 * u, w + 48 * u, 38 * u, (.10, .11, .07), .50 * a, 19 * u)
        self.box(x, yb, w, 7 * u, (.93, .88, .76), .42 * a, 3.5 * u); self.box(x, yb, max(7 * u, w * sim.progress), 7 * u, (.93, .72, .40), a, 3.5 * u)
        for p in tr.puddles:
            q = (p['s'] - tr.s_start) / L; self.box(x + w * q - 5 * u, yb - .5 * u, 10 * u, 8 * u, (.47, .70, .76), a, 4 * u)
        self.house(x + w + 8 * u, yb - 6 * u, 20 * u, a); vx = x + w * sim.progress          # 밴 표시
        self.box(vx - 12 * u, yb - 4 * u, 24 * u, 15 * u, CREAM, a, 5 * u, .75, (.30, .2, .14), 1.2 * u); self.box(vx - 11 * u, yb - 3 * u, 22 * u, 6.5 * u, RED, a, 2.5 * u)
        for d in (-6, 6): self.box(vx + (d - 3) * u, yb - 7 * u, 6 * u, 6 * u, (.16, .12, .1), a, 3 * u)
        # 속도
        w = 138 * u; x = W - m - w; h = 62 * u; self.card(x, m, w, h, .92 * a); kmh = abs(sim.speed) * 3.6
        cw = self.width('km/h', 14 * u); self.text('km/h', x + w - 16 * u, m + 25 * u, 14 * u, (.45, .36, .28), a, 2)
        self.text(f'{kmh:.0f}', x + w - 24 * u - cw, m + 24 * u, 29 * u, RED if sim.speed < -.3 else INK, a, 2, .012)
        self.box(x + 16 * u, m + 12 * u, w - 32 * u, 4 * u, (.80, .73, .60), a, 2 * u); self.box(x + 16 * u, m + 12 * u, max(4 * u, (w - 32 * u) * min(1, kmh / 27)), 4 * u, MOSS, a, 2 * u)
        if sim.state == 'play' and sim.time < 6:
            b = a * min(1.0, (6 - sim.time)); t = '방향키 · WASD 운전    Space 브레이크    P 잠시 멈춤    R 다시 시작'
            self.box(m, m, self.width(t, 15 * u) + 32 * u, 34 * u, (.10, .11, .07), .55 * b, 17 * u); self.text(t, m + 16 * u, m + 11 * u, 15 * u, CREAM, b)

    def shade(self, a, x=None, w=None):
        """글자를 받치는 부드러운 어둠"""
        W, H = self.W, self.H; self.box(-60 if x is None else x, -H * .4, W + 120 if w is None else w, H * 1.8, (.05, .07, .045), a, 0, .75 if w is None else W * .16)

    def title(self):
        u, W, H = self.u, self.W, self.H; narrow = W < H * 1.15; self.shade(.72, -W * .3, W * (.62 if not narrow else 1.6)); x = 78 * u; y = H / 2 + 118 * u
        self.text('작은 우편 밴의 아침 배달', x + 3 * u, y + 92 * u, 18 * u, (.93, .80, .56), shadow=.5)
        self.text('우돌이 배달', x, y, 82 * u, CREAM, bold=.012, shadow=.6); self.box(x + 4 * u, y - 25 * u, 54 * u, 4 * u, RED, 1, 2 * u)
        self.text('안개 낀 숲길을 달려 불 켜진 오두막까지', x + 3 * u, y - 60 * u, 18 * u, CREAM, shadow=.6); self.text(f'{TIME_LIMIT:.0f}초 안에 편지를 전해 주세요.', x + 3 * u, y - 87 * u, 18 * u, CREAM, shadow=.6)
        y -= 146 * u; c = (.93, .90, .82)
        x1 = self.keys(x, y, 'WASD', '또는', 15, c) + 12 * u; self.keys(x1, y, '↑←↓→', '운전', 15, c)
        x1 = self.keys(x, y - 44 * u, ('Space',), '브레이크', 15, c) + 24 * u; x1 = self.keys(x1, y - 44 * u, 'P', '멈춤', 15, c) + 24 * u; self.keys(x1, y - 44 * u, 'R', '다시', 15, c)
        x1 = self.keys(x, y - 88 * u, '123', '화질', 15, c) + 24 * u; x1 = self.keys(x1, y - 88 * u, '0', '자동', 15, c) + 24 * u; self.keys(x1, y - 88 * u, ('Esc',), '끝내기', 15, c)
        a = .80 + .20 * math.sin(time.time() * 2.6); t = 'Enter를 눌러 출발'; w = self.width(t, 20 * u) + 60 * u; yb = y - 162 * u
        self.box(x, yb, w, 48 * u, RED, a, 24 * u, .75, (.86, .42, .33), 1.4 * u); self.text(t, x + w / 2, yb + 16.5 * u, 20 * u, (1, .97, .9), 1, 1, .008)

    def countdown(self, sim):
        u, W, H = self.u, self.W, self.H; go = sim.state == 'play'; f = sim.time / .9 if go else 1 - (sim.count % 1.0 or 1.0)
        t = '출발!' if go else str(max(1, math.ceil(sim.count))); a = (1 - _smooth((f - .45) / .55)) if go else 1 - .75 * _smooth((f - .7) / .3)
        s = 1.0 + .28 * (1 - _smooth(f / .28)); y = H * .69; R = 66 * u * s
        if not go: self.box(W / 2 - R, y - R, 2 * R, 2 * R, CREAM, .90 * a, R, .75, RED, 4 * u); self.text(t, W / 2, y - 27.5 * u * s, 76 * u * s, INK, a, 1, .014)
        else: w, h = 214 * u * s, 92 * u * s; self.box(W / 2 - w / 2, y - h / 2, w, h, RED, .94 * a, h / 2, .75, CREAM, 3 * u); self.text(t, W / 2, y - 18 * u * s, 52 * u * s, CREAM, a, 1, .014)

    def pause(self):
        u, W, H = self.u, self.W, self.H; self.shade(.45); w, h = 400 * u, 196 * u; x, y = W / 2 - w / 2, H / 2 - h / 2; self.card(x, y, w, h, .97, 20)
        self.text('잠시 멈춤', W / 2, y + h - 62 * u, 32 * u, INK, 1, 1, .012); self.box(W / 2 - 22 * u, y + h - 82 * u, 44 * u, 3 * u, RED, 1, 1.5 * u)
        self.row(W / 2, y + 34 * u, (('P', '계속'), ('R', '다시 시작'), ('Esc', '끝내기')))
    def row(self, cx, y, items):
        """키캡+설명을 한 줄로 가운데 정렬"""
        u = self.u; kw = lambda k: max(30 * u, self.width(k, 15 * u) + 18 * u); ws = [kw(k) + 8 * u + self.width(d, 15 * u) for k, d in items]; x = cx - (sum(ws) + 24 * u * (len(ws) - 1)) / 2
        for (k, d), w in zip(items, ws): self.key(x, y, k); self.text(d, x + kw(k) + 8 * u, y + 9.5 * u, 15 * u); x += w + 24 * u

    def result(self, sim):
        u, W, H = self.u, self.W, self.H; win = sim.state == 'win'; a = _smooth((sim.end_t - (1.3 if win else .3)) / .7)
        if a <= 0: return
        if not win: self.shade(.50 * a)
        w, h = 430 * u, (330 if win else 292) * u; x = (W - w - 56 * u if win and W > H * 1.3 else W / 2 - w / 2); y = H / 2 - h / 2 - (1 - a) * 26 * u; cx = x + w / 2
        self.card(x, y, w, h, .96 * a, 22)
        n = max(3, int(w / (26 * u))); sw = (w - 44 * u) / n                               # 항공우편 줄무늬
        for i in range(n): self.box(x + 22 * u + i * sw + sw * .14, y + h - 17 * u, sw * .72, 6 * u, (RED, (.30, .44, .50))[i % 2], a, 2 * u)
        if a < .35: return
        lab = (.45, .36, .28)
        def cell(cx, y, name, val, col=INK): self.text(name, cx, y + 38 * u, 14 * u, lab, a, 1); self.text(val, cx, y, 27 * u, col, a, 1, .01)
        if win:
            self.text('배달 완료!', cx, y + h - 72 * u, 37 * u, INK, a, 1, .013)
            for i in range(3):
                q = _smooth((sim.end_t - 2.0 - i * .35) / .3); on = i < sim.stars(); px = cx + (i - 1) * 52 * u
                self.text('★', px, y + h - 127 * u, 42 * u, (.84, .78, .66), a, 1)
                if on and q > 0: s = 42 * (1 + .5 * (1 - q)) * u; self.text('★', px, y + h - 127 * u - (s - 42 * u) * .35, s, GOLD, q, 1)
            cell(x + w * .28, y + 116 * u, '도착 시간', f'{sim.time:.1f}초'); cell(x + w * .72, y + 116 * u, '부딪힌 횟수', f'{sim.hits}회')
            self.box(cx - .6 * u, y + 114 * u, 1.2 * u, 50 * u, (.78, .70, .57), a)
            self.text('이번 최고 기록이에요' if self.best is not None and sim.time <= self.best + 1e-6 else f'최고 기록 {self.best or sim.time:.1f}초', cx, y + 80 * u, 14 * u, MOSS, a, 1)
        else:
            self.text('시간이 다 됐어요', cx, y + h - 74 * u, 33 * u, INK, a, 1, .013); self.text('안개가 걷히기 전에 다시 달려 볼까요?', cx, y + h - 106 * u, 15 * u, lab, a, 1)
            cell(x + w * .28, y + 94 * u, '달려온 길', f'{sim.progress * 100:.0f}%'); cell(x + w * .72, y + 94 * u, '부딪힌 횟수', f'{sim.hits}회')
            self.box(cx - .6 * u, y + 92 * u, 1.2 * u, 50 * u, (.78, .70, .57), a)
        self.row(cx, y + 27 * u, (('R', '다시 배달하기'), ('Esc', '끝내기')))

# ------------------------------------------------------------------ 화질 자동 조절
class Quality:
    """단계 = (장면 품질 0~2, 픽셀 배율). 느리면 내리고, 여유가 이어지면 올린다"""
    STEPS = ((0, '4'), (0, '2'), (1, '2'), (1, '1'), (2, '1')); MANUAL = (1, 3, 4); NAMES = ('가볍게', '보통', '곱게'); WAIT = 25.0
    def __init__(self, ctx, scene): self.ctx = ctx; self.scene = scene; self.auto = True; self.cap = len(self.STEPS) - 1; self.lv = -1; self.up_t = -99.0; self.wait = 0.0; self.set(2)
    def set(self, lv):
        self.t = 0.0; self.sum = 0.0; self.n = 0; self.fast = 0
        if lv == self.lv: return
        old = self.STEPS[self.lv][0] if self.lv >= 0 else None; self.lv = lv; q, px = self.STEPS[lv]; sc = self.scene; ee = sc.eevee; sc.render.preview_pixel_size = px
        if q == old: return
        self.wait = self.WAIT                                           # 새 셰이더가 준비될 때까지 게임을 멈춘다(최대 초)
        ee.use_shadows = True; ee.shadow_ray_count = 1; ee.shadow_step_count = (2, 4, 6)[q]; ee.shadow_resolution_scale = (.25, .5, 1.0)[q]; ee.use_raytracing = q == 2
        ee.taa_samples = (1, 4, 8)[q]; ee.bokeh_max_size = (40, 80, 100)[q]
        if 'fog_quality' in self.ctx.h: self.ctx.h['fog_quality'](q)
    def ready(self): self.wait = self.t = self.sum = 0.0; self.n = 0
    def manual(self, k): self.auto = False; self.set(self.MANUAL[k]); return f'화질 {k + 1} · {self.NAMES[k]}'
    def automatic(self): self.auto = True; self.cap = len(self.STEPS) - 1; self.set(self.lv); return '화질 자동 조절'
    def tick(self, now, dt, driving):
        """dt: 실제 프레임 간격(초)"""
        self.t += dt
        if not self.auto or self.t < 1.2 or dt > 3: return               # 단계 변경 직후의 셰이더 준비 시간은 제외
        self.sum += dt; self.n += 1
        if self.sum < 1.5 or self.n < 3: return
        ms = self.sum / self.n * 1000; self.sum = 0.0; self.n = 0
        if ms > 38 and self.lv > 0:
            if now - self.up_t < 12: self.cap = self.lv - 1              # 올렸다가 바로 느려진 단계는 다시 쓰지 않는다
            self.set(self.lv - (2 if ms > 110 and self.lv > 1 else 1))
            if driving: self.cap = min(self.cap, self.lv)                # 달리다 내려간 단계는 다시 올리지 않는다
        elif ms < 20.5 and self.lv < self.cap and not (driving and self.STEPS[self.lv + 1][0] != self.STEPS[self.lv][0]):
            self.fast += 1
            if self.fast >= 3: self.up_t = now; self.set(self.lv + 1)
        else: self.fast = 0

# ------------------------------------------------------------------ 창 준비와 복원
class Stage:
    """블렌더 창을 게임 화면으로 바꾸고, 끝나면 원래대로 돌린다"""
    SHADE = ('type', 'use_scene_lights_render', 'use_scene_world_render', 'use_compositor', 'render_pass')
    SPACE = ('show_gizmo', 'camera', 'use_local_camera', 'lock_camera', 'lens', 'clip_start', 'clip_end')
    REG = ('show_region_header', 'show_region_tool_header', 'show_region_toolbar', 'show_region_ui', 'show_region_asset_shelf')
    VIEW = ('view_perspective', 'view_distance', 'view_camera_zoom')
    def __init__(self, win):
        self.win = win; self.scene = win.scene; self.layer = win.view_layer.name; self.old_type = None; self.full = False; self.saved = None; self.entered = False
        self.workspace = win.workspace; ob = win.view_layer.objects.active; self.edit = (ob, ob.mode) if ob and ob.mode != 'OBJECT' else None
    def area(self):
        try: v = [a for a in self.win.screen.areas if a.type == 'VIEW_3D']
        except ReferenceError: return None
        return max(v, key=lambda a: a.width * a.height) if v else None
    @staticmethod
    def region(area): return next((r for r in area.regions if r.type == 'WINDOW' and r.width > 1), None)
    def over(self): a = self.area(); return bpy.context.temp_override(window=self.win, area=a, region=self.region(a))
    def enter(self):
        scr = self.win.screen; a = self.area()
        if a is None: a = max(scr.areas, key=lambda q: q.width * q.height); self.old_type = a.ui_type; a.type = 'VIEW_3D'
        self.entered = True; sp = a.spaces.active; r = sp.region_3d
        if self.edit:
            try:
                with self.over(): bpy.ops.object.mode_set(mode='OBJECT')
            except RuntimeError: self.edit = None
        if sp.local_view:
            with self.over(): bpy.ops.view3d.localview()
        get = lambda o, ks: {k: getattr(o, k) for k in ks if hasattr(o, k)}
        self.saved = dict(space=get(sp, self.SPACE), reg=get(sp, self.REG), shade=get(sp.shading, self.SHADE), view=get(r, self.VIEW), over=sp.overlay.show_overlays,
                          loc=r.view_location.copy(), rot=r.view_rotation.copy(), off=tuple(r.view_camera_offset))
        if not scr.show_fullscreen:
            with self.over(): self.full = 'FINISHED' in bpy.ops.screen.screen_full_area(use_hide_panels=True)
    def show(self, scene, cam):
        """새 장면으로 전환하고 카메라 시점·렌더 표시로 맞춘다"""
        self.win.scene = scene; a = self.area(); sp = a.spaces.active; r = sp.region_3d
        for k in self.REG:
            if getattr(sp, k, False): setattr(sp, k, False)
        sp.overlay.show_overlays = False; sp.show_gizmo = False; sp.lock_camera = False; sp.use_local_camera = False; sp.camera = cam
        sh = sp.shading; sh.type = 'RENDERED'; sh.use_scene_lights_render = True; sh.use_scene_world_render = True; sh.use_compositor = 'DISABLED'; sh.render_pass = 'COMBINED'
        r.view_perspective = 'CAMERA'; r.view_camera_offset = (0, 0); r.view_camera_zoom = 50 * (2 - math.sqrt(2))   # 테두리 = 화면
    def leave(self):
        if not self.entered: return
        self.entered = False
        try: self.win.scene = self.scene
        except (ReferenceError, TypeError): pass
        else:
            vl = self.scene.view_layers.get(self.layer)
            if vl: self.win.view_layer = vl
        a = self.area()
        if a is None: return
        sp = a.spaces.active; r = sp.region_3d; s = self.saved
        def put(o, d):
            for k, v in d.items():
                try: setattr(o, k, v)
                except (TypeError, AttributeError, ReferenceError, RuntimeError): pass
        if s:
            put(sp.shading, s['shade']); put(sp, s['space']); sp.overlay.show_overlays = s['over']; put(r, s['view'])
            r.view_location = s['loc']; r.view_rotation = s['rot']; r.view_camera_offset = s['off']
        if self.full and self.win.screen.show_fullscreen:
            with self.over(): bpy.ops.screen.screen_full_area(use_hide_panels=True)
        if self.edit:
            try:
                if bpy.context.view_layer.objects.active == self.edit[0] and self.area():
                    with self.over(): bpy.ops.object.mode_set(mode=self.edit[1])
            except (RuntimeError, ReferenceError): pass
        a = self.area()
        if a and s: put(a.spaces.active, s['reg'])
        if a and self.old_type: a.ui_type = self.old_type

# ------------------------------------------------------------------ 게임 진행
RUN_KEY = PREFIX + 'running'

class Game:
    KEYS = dict(W='up', UP_ARROW='up', S='down', DOWN_ARROW='down', A='left', LEFT_ARROW='left', D='right', RIGHT_ARROW='right', SPACE='brake')
    def __init__(self, win):
        self.stage = Stage(win); self.hud = Hud(); self.sim = None; self.down = set(); self.paused = False; self.draw_h = None; self.timer = None
        self.error = None; self.closed = False; self.beat = time.time(); self.last = None; self.brake_on = None; self.draws = self.seen = 0; self.scene = None; self.size = None

    # ---- 준비
    def open(self):
        self.stage.enter(); self.draw_h = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), 'WINDOW', 'POST_PIXEL'); self.redraw()
    def build(self):
        purge_previous(); sc = self.scene = bpy.data.scenes.new(PREFIX + 'ForestMail'); r = sc.render
        r.engine = 'BLENDER_EEVEE'; r.resolution_percentage = 100; r.film_transparent = False; sc.eevee.use_taa_reprojection = True
        track = Track(); ctx = self.ctx = Ctx(sc, track); build_environment(ctx); build_van(ctx); h = ctx.h
        self.sim = Sim(track, wheel_radius=h.get('wheel_radius', .27))
        self.fx = Splash(ctx); self.cam = ChaseCam(ctx, sc); self.quality = Quality(ctx, sc); self.wheel_pos = [tuple(p) for p in h.get('wheel_pos', ())]
        self.apply(1 / 60); self.stage.show(sc, self.cam.ob); self.fit()

    def redraw(self):
        a = self.stage.area()
        if a: a.tag_redraw()
    def fit(self):
        """카메라 가로세로비를 화면 영역에 맞춘다"""
        a = self.stage.area(); r = a and self.stage.region(a)
        if r and self.size != (r.width, r.height):
            self.size = (r.width, r.height); self.scene.render.resolution_x = max(4, r.width); self.scene.render.resolution_y = max(4, r.height)
    def draw(self):
        try:
            c = bpy.context
            if self.closed or c.window != self.stage.win or c.region is None or (self.scene and c.scene != self.scene): return
            self.draws += 1
            if self.scene and self.quality.wait > 0:
                try: ok = self.visible(c.region.width, c.region.height)
                except Exception: ok = self.quality.wait < self.quality.WAIT - 1.5   # 깊이를 읽을 수 없는 환경에서는 시간으로 판단
                self.seen = self.seen + 1 if ok else 0
                if self.seen >= 3: self.quality.ready(); self.seen = 0
            self.hud.draw(self, c.region.width, c.region.height)
        except Exception as e: self.error = self.error or e

    @staticmethod
    def visible(W, H):
        """셰이더 준비 중에는 깊이가 모두 1.0 이다. 한 점이라도 가까우면 장면이 보이는 것"""
        fb = gpu.state.active_framebuffer_get(); x0, y0 = gpu.state.viewport_get()[:2]
        d = [fb.read_depth(x0 + int(W * (.08 + .076 * i)), y0 + int(H * (.12 + .5 * ((i * 5) % 12) / 12)), 1, 1).to_list()[0][0] for i in range(12)]
        return min(d) < 1 - 1e-5

    # ---- 매 프레임
    def tick(self):
        now = time.perf_counter(); self.beat = time.time()
        if self.last is None: self.last = now; return
        real = now - self.last
        if real < .004: return
        self.last = now; dt = min(real, .1); hud = self.hud; ql = self.quality; wait = ql.wait > 0
        if wait: ql.wait -= real; hud.cover = min(1.0, hud.cover + real * 6)
        else: ql.tick(now, real, self.sim.state != 'title'); hud.cover = max(0.0, hud.cover - min(real, .4) / .8)
        hud.flash = max(0.0, hud.flash - dt * 2.2); hud.toast_t = max(0.0, hud.toast_t - dt)
        if not self.paused and not wait:
            k = self.down; self.sim.step(dt, ('up' in k) - ('down' in k), ('left' in k) - ('right' in k), 'brake' in k); self.apply(dt)
        self.fit(); self.redraw()
    def apply(self, dt):
        """물리 상태를 장면 오브젝트에 옮긴다"""
        s = self.sim; h = self.ctx.h; ev, s.events = s.events, []
        for e in ev:
            if e['kind'] == 'hit': self.hud.flash = 1.0
            elif e['kind'] == 'stuck': self.say('S 또는 ↓ 키로 잠깐 후진해 보세요')
            elif e['kind'] == 'win': self.hud.best = min(self.hud.best or 1e9, s.time)
        root = h['van_root']; root.location = (s.x, s.y, s.z); root.rotation_euler = (s.gpitch, s.groll, s.yaw)
        body = h['van_body']; idle = .0025 * math.sin(s.clock * 43); body.location = (0, 0, s.bounce + idle); body.rotation_euler = (s.pitch, s.roll, 0)
        tp, trl = math.tan(s.gpitch), math.tan(s.groll)
        for i, (pv, wm) in enumerate(zip(h.get('wheel_pivots', ()), h.get('wheel_meshes', ()))):
            x, y, z = self.wheel_pos[i]; lx, ly = s.WHEELS[i]; dz = _clamp(s.wheel_z[i] - (s.z + ly * tp - lx * trl), -.06, .10)
            pv.location = (x, y, z + dz); pv.rotation_euler = (0, 0, s.steer_angle if i < 2 else 0); wm.rotation_euler[0] = s.wheel_spin[i]
        b = s.braking and s.state != 'title'
        if b != self.brake_on and 'brake_mat_set' in h: h['brake_mat_set'](b)
        self.brake_on = b; self.fx.update(dt, s, ev); a = self.size or (16, 9); self.cam.update(dt, s, a[0] / a[1])
        if 'ripple_time' in h: h['ripple_time'](self.cam.t)

    # ---- 입력. True 를 돌려주면 게임 종료
    def restart(self): self.sim.begin(); self.fx.clear(); self.paused = False; self.cam.ang = None
    def say(self, t): self.hud.toast = t; self.hud.toast_t = 2.0
    def on_key(self, typ, press, repeat):
        k = self.KEYS.get(typ)
        if k: (self.down.add if press else self.down.discard)(k)
        if not press or repeat: return False
        st = self.sim.state
        if typ == 'ESC':
            if st in ('play', 'count') and not self.paused: self.paused = True
            else: return True
        elif typ in ('RET', 'NUMPAD_ENTER'):
            if self.paused: self.paused = False
            elif st == 'title': self.restart()
            elif st in ('win', 'fail') and self.sim.end_t > 1.2: self.restart()
        elif typ == 'R' and st != 'title': self.restart(); self.cam.zoff = None
        elif typ == 'P' and st in ('play', 'count'): self.paused = not self.paused
        elif typ in ('ONE', 'TWO', 'THREE', 'NUMPAD_1', 'NUMPAD_2', 'NUMPAD_3'): self.say(self.quality.manual(dict(ONE=0, TWO=1, THREE=2, NUMPAD_1=0, NUMPAD_2=1, NUMPAD_3=2)[typ]))
        elif typ in ('ZERO', 'NUMPAD_0'): self.say(self.quality.automatic())
        return False

    # ---- 정리: 어떤 경우에도 끝까지 시도한다
    def close(self, undo=True):
        if self.closed: return
        self.closed = True; bpy.app.driver_namespace.pop(RUN_KEY, None)
        def hide(): bpy.types.SpaceView3D.draw_handler_remove(self.draw_h, 'WINDOW') if self.draw_h else None
        def stop(): bpy.context.window_manager.event_timer_remove(self.timer) if self.timer else None
        for f in (hide, stop, self.stage.leave, purge_previous):
            try: f()
            except Exception: import traceback; traceback.print_exc()
        if undo:                                                        # 실행 취소로 게임 중간 상태가 되살아나지 않게 기록을 남긴다
            try: bpy.ops.ed.undo_push(message='우돌이 배달 종료')
            except RuntimeError: pass
        self.draw_h = self.timer = self.sim = self.scene = self.ctx = None

class FM_OT_play(bpy.types.Operator):
    """우돌이 배달: 작은 우편 밴으로 숲길을 달려 오두막까지 배달합니다"""
    bl_idname = 'fm.play'; bl_label = '우돌이 배달'; bl_options = {'INTERNAL'}
    def invoke(self, context, event):
        self.g = bpy.app.driver_namespace.get(RUN_KEY)
        if self.g is None: return {'CANCELLED'}
        self.g.timer = context.window_manager.event_timer_add(1 / 60, window=context.window)
        context.window_manager.modal_handler_add(self); return {'RUNNING_MODAL'}
    def finish(self): self.g.close(); return {'FINISHED'}
    def modal(self, context, event):
        g = self.g
        try:
            if g.closed: return {'FINISHED'}
            if g.error: raise g.error
            t = event.type
            if t == 'TIMER':
                if g.stage.win.scene != g.scene or g.stage.area() is None: return self.finish()
                g.tick(); return {'PASS_THROUGH'}
            if t == 'WINDOW_DEACTIVATE': g.down.clear(); return {'PASS_THROUGH'}
            if event.value in ('PRESS', 'RELEASE'):
                if g.on_key(t, event.value == 'PRESS', event.is_repeat): return self.finish()
                return {'RUNNING_MODAL'}                               # 단축키·마우스가 블렌더로 새지 않게
            return {'RUNNING_MODAL'} if t in ('MOUSEMOVE', 'INBETWEEN_MOUSEMOVE') else {'PASS_THROUGH'}
        except Exception:
            import traceback; traceback.print_exc(); print('[우돌이 배달] 오류가 나서 게임을 끝내고 화면을 되돌립니다.'); g.close(); return {'CANCELLED'}
    def cancel(self, context): self.g.close(undo=False)

def start_game():
    """창 전환 -> 숲 만들기 -> 게임 시작을 타이머로 나누어 진행(그 사이 준비 화면이 그려진다)"""
    ns = bpy.app.driver_namespace; old = ns.get(RUN_KEY)
    if old is not None:
        if time.time() - old.beat < 5: print('[우돌이 배달] 이미 실행 중입니다.'); return
        old.close()
    cls = getattr(bpy.types, 'FM_OT_play', None)
    if cls: bpy.utils.unregister_class(cls)
    bpy.utils.register_class(FM_OT_play); step = [0]; game = [None]
    def run():
        try:
            wm = bpy.context.window_manager; win = bpy.context.window or (wm.windows[0] if wm and wm.windows else None)
            if win is None: return .2
            if step[0] == 0: game[0] = Game(win); ns[RUN_KEY] = game[0]; game[0].open()
            elif game[0].closed: return None
            elif step[0] == 1:
                if game[0].draws == 0 and time.time() - game[0].beat < 3: game[0].redraw(); return .05
                t = time.time(); game[0].build(); print('[우돌이 배달] 준비 완료 (%.1f초). Enter 로 시작하세요.' % (time.time() - t), flush=True)
            else:
                with game[0].stage.over(): bpy.ops.fm.play('INVOKE_DEFAULT')
                return None
            step[0] += 1; game[0].beat = time.time(); return .08
        except Exception:
            import traceback; traceback.print_exc()
            if game[0]: game[0].close()
            return None
    bpy.app.timers.register(run, first_interval=.3)

if not os.environ.get('FM_NOSTART'):
    if bpy.app.background: print('[우돌이 배달] 화면이 필요한 게임입니다. -b 없이 실행하세요: blender -P forest_mail.py')
    else: start_game()
