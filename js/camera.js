// 추적 카메라. 계산은 블렌더 좌표(Z 위)로 하고 마지막에 three 좌표로 옮긴다.
import * as THREE from 'three';
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const wrap = (a) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));
const ease = (k, dt) => 1 - Math.exp(-k * dt);
const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;
const mush = (o) => o.kind.includes('mush');

export class ChaseCam {
  constructor(track) {
    this.track = track; this.obs = track.obstacles; this.cam = new THREE.PerspectiveCamera(35, 16 / 9, .05, 160);
    this.focus = { dist: 4, fstop: .5, lens: 30 }; this.t = 0; this.reset();
  }
  reset() { this.ang = null; this.dist = 4.6; this.mix = 0; this.zoff = null; this.win = 0; this.pull = 1; }

  /** v: 화면용으로 보간된 밴 상태 */
  update(dt, v, aspect) {
    this.t += dt; const tr = this.track, st = v.state;
    if (this.ang === null) this.ang = v.yaw;
    this.ang += wrap(v.yaw - this.ang) * ease(3.4, dt); const f = clamp(Math.abs(v.speed) / 7.2, 0, 1);
    this.dist += (4.6 + 2.2 * f - this.dist) * ease(1.8, dt);
    this.mix = clamp(this.mix + (st === 'title' ? -this.mix * ease(60, dt) : dt / 2.3), 0, 1); const m = smooth(this.mix);
    this.win = st === 'win' ? Math.min(1, this.win + dt / 4) : 0; const w = smooth(this.win);
    // 밴 중심 극좌표: 시작 화면(앞쪽에서 천천히 도는 샷) -> 추적 -> 도착 샷
    const tall = aspect < 1, side = Math.PI - (.62 + .42 * Math.sin(this.t * .16)), a = side * (1 - m) + (.42 * w + .05) * m;
    const rad = 5 * (1 - m) + this.dist * this.pull * m + 5.2 * w, hgt = 1.15 * (1 - m) + (1.75 + .30 * f) * m + 2.7 * w + 5 * m * (1 - m);
    const b = this.ang + a; let x = v.x + Math.sin(b) * rad, y = v.y - Math.cos(b) * rad;
    const L = tr.locate(x, y, v.idx, 60), lim = 2.1 + 2.2 * w;
    if (Math.abs(L.lat) > lim) { const d = clamp(L.lat, -lim, lim) - L.lat, n = tr.N[L.i]; x += n[0] * d; y += n[1] * d; }
    let g = -1e9; for (const i of [-.4, 0, .4]) for (const j of [-.4, 0, .4]) g = Math.max(g, tr.height(x + i, y + j));
    const zt = Math.max(v.z + hgt, g + .75); this.zoff = this.zoff === null ? zt : this.zoff + (zt - this.zoff) * ease(5, dt);
    let z = Math.max(this.zoff, g + .45);
    for (const o of this.obs) {                                           // 장애물 속에 들어가지 않게
      const dx = x - o.x, dy = y - o.y, R = o.r * (mush(o) ? 2 : 1) + .3;
      if (Math.abs(dx) < R && Math.abs(dy) < R && dx * dx + dy * dy < R * R && z < tr.height(o.x, o.y) + o.h + .25) { const q = R / Math.max(.05, Math.hypot(dx, dy)); x = o.x + dx * q; y = o.y + dy * q; }
    }
    const dx = x - v.x, dy = y - v.y, full = Math.hypot(dx, dy) + 1e-6; let want = 1;   // 밴을 가리는 것이 있으면 그 앞으로 당긴다
    if (m > .9 && w === 0) for (const o of this.obs) {
      const ox = o.x - v.x, oy = o.y - v.y, q = (ox * dx + oy * dy) / full;
      if (q > 1.2 && q < full + .6 && Math.abs(ox * dy - oy * dx) / full < o.r * (mush(o) ? 1.9 : 1) + .25
        && tr.height(o.x, o.y) + o.h > v.z + .9 + (z - v.z - .9) * Math.min(1, q / full)) want = Math.min(want, Math.max(.52, (q - o.r - .5) / (this.dist || 1)));
    }
    this.pull += (want - this.pull) * ease(want < this.pull ? 7 : 1.5, dt);
    const fw = 1.5 + .9 * f; let lx = v.x - Math.sin(this.ang) * fw * m, ly = v.y + Math.cos(this.ang) * fw * m, lz = v.z + .75 * (1 - m) + .85 * m;
    const [cx, cy] = tr.cabin_pos; lx = lerp(lx, v.x * .45 + cx * .55, w); ly = lerp(ly, v.y * .45 + cy * .55, w); lz = lerp(lz, v.z + 1.4, w);
    if (v.shake > .01) { const e = v.shake * .07; x += Math.sin(this.t * 47) * e; y += Math.sin(this.t * 39 + 1) * e; z += Math.sin(this.t * 53 + 2) * e; }

    const c = this.cam; c.position.set(x, z, -y); c.up.set(0, 1, 0); c.lookAt(lx, lz, -ly);
    // 렌즈(36mm 센서, 긴 변 기준). 세로 화면과 아주 넓은 화면에서도 밴이 잘리지 않게
    const mid = 4 * m * (1 - m), wide = clamp(aspect / 1.78, .6, 1) * (aspect > 1.78 ? 1.78 / aspect : 1);
    const lens = (31 * (1 - m) + (29.5 - 4 * f) * m - 11 * mid - 3 * w) * wide, half = 18 / lens;
    c.aspect = aspect; c.fov = 2 * Math.atan(aspect >= 1 ? half / aspect : half) * 180 / Math.PI; c.updateProjectionMatrix();
    const sx = tall ? 0 : -.17 * (1 - m) + (aspect > 1.3 ? .17 * w : 0), sy = tall ? .17 * (1 - m) - .1 * w : 0;
    c.projectionMatrix.elements[8] = 2 * sx; c.projectionMatrix.elements[9] = 2 * sy; c.projectionMatrixInverse.copy(c.projectionMatrix).invert(); c.updateMatrixWorld();
    const fd = Math.hypot(v.x - x, v.y - y, v.z + .8 - z);
    this.focus.dist = Math.max(.6, fd - .9); this.focus.fstop = .42 + .6 * w + .35 * (1 - m); this.focus.lens = lens;
  }
}
