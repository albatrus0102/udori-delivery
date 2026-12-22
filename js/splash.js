// 물방울·부스러기(인스턴스 1개)와 부채꼴 물막·고리 파문(메시 1개). root 아래에서 블렌더 좌표를 쓴다.
import * as THREE from 'three';
import { vnoise } from './track.js';
const NW = 520, NC = 110, N = NW + NC, COLS = 13, ROWS = 8, RINGS = 12, SEG = 28, NF = 4 * COLS * ROWS;
const CHIP = {
  rock: [[.20, .19, .15], [.12, .16, .06]], white_mushroom: [[.80, .74, .60], [.55, .46, .33]], red_mushroom: [[.62, .06, .03], [.80, .72, .58]],
  trunk: [[.13, .08, .045], [.10, .15, .05]], mud: [[.10, .06, .035], [.16, .10, .055]] };
const ease = (k, dt) => 1 - Math.exp(-k * dt);
const rand = (a, b) => a + (b - a) * Math.random();
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(6.2831853 * Math.random());

export class Splash {
  constructor(root, track, wheels) {
    this.track = track; this.wheels = wheels; this.t = 0;
    this.p = new Float32Array(N * 3); this.v = new Float32Array(N * 3); this.life = new Float32Array(N); this.size = new Float32Array(N); this.col = new Float32Array(N * 3).fill(1);
    this.nw = this.nc = 0; this.acc = [0, 0, 0, 0]; this.amp = [0, 0, 0, 0]; this.live = true;
    const g = new THREE.BufferGeometry(), o = [[0, 0, 1.3], [1, 0, -.1], [0, 1, -.1], [-1, 0, -.1], [0, -1, -.1], [0, 0, -.9]];
    g.setAttribute('position', new THREE.Float32BufferAttribute(o.flat(), 3)); g.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1, 5, 2, 1, 5, 3, 2, 5, 4, 3, 5, 1, 4]); g.computeVertexNormals();
    const drop = new THREE.MeshStandardMaterial({ color: new THREE.Color(.62, .74, .76), roughness: .12, emissive: new THREE.Color(.75, .9, .95), emissiveIntensity: .22 });
    const chip = new THREE.MeshStandardMaterial({ roughness: .85 });
    this.drops = new THREE.InstancedMesh(g, drop, NW); this.chips = new THREE.InstancedMesh(g, chip, NC);
    this.chips.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(NC * 3).fill(1), 3);
    for (const m of [this.drops, this.chips]) { m.count = 0; m.frustumCulled = false; m.instanceMatrix.setUsage(THREE.DynamicDrawUsage); m.castShadow = false; m.receiveShadow = false; root.add(m); }

    // 물막: 바퀴 4개 부채 + 고리
    const q = [], quad = (a, b, c, d) => q.push(a, b, c, a, c, d);
    for (let w = 0; w < 4; w++) for (let i = 0; i < COLS - 1; i++) for (let j = 0; j < ROWS - 1; j++) { const b = w * COLS * ROWS + i * ROWS + j; quad(b, b + ROWS, b + ROWS + 1, b + 1); }
    for (let k = 0; k < RINGS; k++) for (const r of [0, SEG]) for (let i = 0; i < SEG; i++) { const b = NF + k * SEG * 3 + r, n = (i + 1) % SEG; quad(b + i, b + n, b + SEG + n, b + SEG + i); }
    const nv = NF + RINGS * SEG * 3; this.sv = new Float32Array(nv * 3); this.sa = new Float32Array(nv * 4).fill(1); for (let i = 0; i < nv; i++) this.sa[i * 4 + 3] = 0;
    const s = this.sg = new THREE.BufferGeometry(); s.setIndex(q);
    s.setAttribute('position', new THREE.BufferAttribute(this.sv, 3).setUsage(THREE.DynamicDrawUsage)); s.setAttribute('color', new THREE.BufferAttribute(this.sa, 4).setUsage(THREE.DynamicDrawUsage));
    const nn = new Float32Array(nv * 3); for (let i = 0; i < nv; i++) nn[i * 3 + 2] = 1; s.setAttribute('normal', new THREE.BufferAttribute(nn, 3));   // 위쪽 법선이면 충분하다
    this.sheet = new THREE.Mesh(s, new THREE.MeshStandardMaterial({ color: new THREE.Color(.70, .80, .80), roughness: .3, emissive: new THREE.Color(.8, .93, .95), emissiveIntensity: .16, vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
    this.sheet.frustumCulled = false; this.sheet.visible = false; this.sheet.renderOrder = 5; root.add(this.sheet);
    this.ring = Array.from({ length: RINGS }, () => ({ t: 9, x: 0, y: 0, z: 0, r: 1 })); this.kr = 0; this.wait = 0;
    this.circ = Array.from({ length: SEG }, (_, i) => [Math.cos(i / SEG * 2 * Math.PI), Math.sin(i / SEG * 2 * Math.PI)]);
  }
  /** 셰이더를 미리 준비할 때 쓰는 메시와 재질 */
  get meshes() { return [this.drops, this.chips, this.sheet]; }
  clear() { this.life.fill(0); this.amp.fill(0); this.acc.fill(0); this.live = true; for (const r of this.ring) r.t = 9; }

  emit(k, pos, vel, spread, size, life, chip = null) {
    for (k = Math.floor(k); k > 0; k--) {
      let i; if (chip === null) { i = this.nw; this.nw = (this.nw + 1) % NW; } else { i = NW + this.nc; this.nc = (this.nc + 1) % NC; }
      for (let c = 0; c < 3; c++) { this.p[i * 3 + c] = pos[c] + gauss() * .05; this.v[i * 3 + c] = vel[c] + gauss() * spread; }
      this.size[i] = size * rand(.45, 1.25); this.life[i] = life * rand(.7, 1.3);
      if (chip !== null) { const [a, b] = CHIP[chip] || CHIP.mud, m = Math.random(); for (let c = 0; c < 3; c++) this.col[i * 3 + c] = a[c] * m + b[c] * (1 - m); }
    }
    this.live = true;
  }
  addRing(x, y, z, r) { Object.assign(this.ring[this.kr], { t: 0, x, y, z: z + .015, r }); this.kr = (this.kr + 1) % RINGS; this.live = true; }

  update(dt, s, events) {
    this.t += dt; const tr = this.track, c = Math.cos(s.yaw), sn = Math.sin(s.yaw), V = Math.abs(s.speed), vx = s.vx, vy = s.vy;
    for (const e of events) {
      if (e.kind === 'splash') {
        const sg = e.wheel % 2 === 0 ? -1 : 1, f = Math.min(1, e.speed / 6), ox = c * sg, oy = sn * sg;
        for (const q of [.3, .62, .95]) { const k = e.speed * (.62 - .42 * q); this.emit(5 + 19 * f, [e.x, e.y, e.z + .05], [ox * k + vx * .32, oy * k + vy * .32, 1.3 + 3.6 * f * q], .55 * f + .15, .023, 1.1); }
        this.addRing(e.x, e.y, e.z, 1 + f);
      } else if (e.kind === 'hit') {
        const z = tr.height(e.x, e.y);
        this.emit(10 + 26 * e.power, [e.x, e.y, z + .45], [e.nx * 1.3 + vx * .3, e.ny * 1.3 + vy * .3, 2], 1, .036, 1.2, e.what);
        this.emit(6, [e.x, e.y, z + .1], [e.nx * 1.3, e.ny * 1.3, 1.4], .8, .03, .9, 'mud');
      }
    }
    this.wait -= dt;
    this.wheels.forEach(([lx, ly], i) => {
      const wx = s.x + lx * c - ly * sn, wy = s.y + lx * sn + ly * c, sg = lx < 0 ? -1 : 1, wet = s.wet[i] > 0 && V > .8;
      this.acc[i] += dt * V * (wet ? 15 : V > 4 ? .7 : 0); const k = Math.floor(this.acc[i]); this.acc[i] -= k;
      this.amp[i] += ((wet ? Math.min(1, V / 5.5) * (ly < 0 ? .8 : 1) : 0) - this.amp[i]) * ease(wet ? 18 : 9, dt);
      if (wet) {
        const z = tr.puddles[s.wet_i[i]].level, ox = c * sg, oy = sn * sg, q = Math.random(), o = V * (.6 - .38 * q);
        this.emit(k, [wx + ox * .12, wy + oy * .12, z + .05], [ox * o + vx * .28, oy * o + vy * .28, .9 + V * .52 * (.25 + q)], .11 * V, .020, 1);
        if (this.wait <= 0 && i > 1) { this.addRing(wx, wy, z, .8 + V * .14); this.wait = .16; }
      } else if (k && (tr.sample(tr.wet, wx, wy) > .25 || Math.random() < .3)) {
        this.emit(k, [wx, wy, s.wheel_z[i] + .05], [vx * .35 + c * sg * .5, vy * .35 + sn * sg * .5, 1.5], .45, .02, .7, 'mud');
      }
    });
    if (!this.live) return;
    const drag = Math.exp(-.75 * dt), P = this.p, W = this.v; let any = false;                // 포물선 + 공기저항
    for (let i = 0; i < N; i++) {
      if (this.life[i] <= 0) continue;
      const j = i * 3; any = true; this.life[i] -= dt; W[j + 2] -= 9.8 * dt;
      for (let q = 0; q < 3; q++) { W[j + q] *= drag; P[j + q] += W[j + q] * dt; }
      if (P[j + 2] < tr.height(P[j], P[j + 1]) - .02) this.life[i] = 0;
    }
    this.fans(s, c, sn); this.rings(dt); this.instances();
    this.live = any || Math.max(...this.amp) > .01 || this.ring.some((r) => r.t < 1.5); this.sheet.visible = this.live;
    this.sg.attributes.position.needsUpdate = this.sg.attributes.color.needsUpdate = true;
  }

  fans(s, c, sn) {
    const V = Math.abs(s.speed), P = this.sv, A4 = this.sa;
    this.wheels.forEach(([lx, ly], i) => {
      const A = this.amp[i], sg = lx < 0 ? -1 : 1, wx = s.x + lx * c - ly * sn, wy = s.y + lx * sn + ly * c, v0 = (1.5 + .5 * V) * A;
      for (let a = 0, k = i * COLS * ROWS; a < COLS; a++) {
        const q = a / (COLS - 1), el = .30 + q * .95, rim = A < .02 ? 0 : .72 + .5 * vnoise(q * 6 + i * 9, this.t * 9, 5);          // 열마다 다른 발사각 = 부채꼴
        for (let b = 0; b < ROWS; b++, k++) {
          if (A < .02) { A4[k * 4 + 3] = 0; P[k * 3] = s.x; P[k * 3 + 1] = s.y; P[k * 3 + 2] = s.z - 1; continue; }
          const r = b / (ROWS - 1), t = r * rim * .46 * A, out = Math.cos(el) * v0 * t * sg + sg * .1, back = t * (.55 + .25 * (1 - q));
          P[k * 3] = wx + c * out - s.vx * back; P[k * 3 + 1] = wy + sn * out - s.vy * back; P[k * 3 + 2] = Math.sin(el) * v0 * t - 4.9 * t * t + s.wheel_z[i] + .06;
          const stripe = Math.max(0, .25 + .95 * vnoise(q * 11 + i * 5, r * 2.5 - this.t * 11, 8) - .6 * r);
          A4[k * 4 + 3] = Math.max(0, A * .62 * stripe * (1 - r ** 1.6) * Math.min(1, (q + .06) * 5) * Math.min(1, (1.06 - q) * 4));
        }
      }
    });
  }
  rings(dt) {
    const P = this.sv, A4 = this.sa;
    this.ring.forEach((g, k) => {
      const b = NF + k * SEG * 3; g.t += dt; const f = Math.min(1, g.t / 1.3), R = .15 + g.r * (1 - (1 - f) ** 1.7), w = .05 + .07 * f, dead = f >= 1;
      for (let j = 0; j < 3; j++) {
        const rr = dead ? 0 : R + (j - 1) * w, al = dead || j !== 1 ? 0 : .55 * (1 - f) ** 1.3, z = g.z + (dead ? -.6 : j === 1 ? .02 * (1 - f) : 0);
        for (let i = 0; i < SEG; i++) { const n = b + j * SEG + i; P[n * 3] = g.x + this.circ[i][0] * rr; P[n * 3 + 1] = g.y + this.circ[i][1] * rr; P[n * 3 + 2] = z; A4[n * 4 + 3] = al; }
      }
    });
  }
  instances() {
    for (const [mesh, from, to] of [[this.drops, 0, NW], [this.chips, NW, N]]) {
      const M = mesh.instanceMatrix.array, chip = mesh === this.chips; let n = 0;
      for (let i = from; i < to; i++) {
        if (this.life[i] <= 0) continue;
        const j = i * 3, sp = Math.hypot(this.v[j], this.v[j + 1], this.v[j + 2]); let a = 0, b = 0, d = 1;            // 속도 방향으로 길쭉하게
        if (sp > 1e-4) { a = this.v[j] / sp; b = this.v[j + 1] / sp; d = this.v[j + 2] / sp; }
        let ex = b * .05 - d * .95, ey = d * .31 - a * .05, ez = a * .95 - b * .31; const el = Math.max(Math.hypot(ex, ey, ez), 1e-6); ex /= el; ey /= el; ez /= el;
        const sz = this.size[i] * Math.min(1, this.life[i] * 5), ln = sz * (1 + (chip ? .05 : .55) * Math.min(sp, 7)), o = n * 16;
        M[o] = ex * sz; M[o + 1] = ey * sz; M[o + 2] = ez * sz; M[o + 3] = 0;
        M[o + 4] = (b * ez - d * ey) * sz; M[o + 5] = (d * ex - a * ez) * sz; M[o + 6] = (a * ey - b * ex) * sz; M[o + 7] = 0;
        M[o + 8] = a * ln; M[o + 9] = b * ln; M[o + 10] = d * ln; M[o + 11] = 0;
        M[o + 12] = this.p[j]; M[o + 13] = this.p[j + 1]; M[o + 14] = this.p[j + 2]; M[o + 15] = 1;
        if (chip) mesh.instanceColor.array.set(this.col.subarray(j, j + 3), n * 3);
        n++;
      }
      mesh.count = n; mesh.instanceMatrix.needsUpdate = true; if (chip) mesh.instanceColor.needsUpdate = true;
    }
  }
}
