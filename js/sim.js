// 밴 물리와 규칙. steer 는 +가 왼쪽(반시계), 길 위 단위는 미터
// 원본과 같은 결과가 나오도록 계산 순서를 바꾸지 않는다

const TIME_LIMIT = 80;
const TAU = 2 * Math.PI;
const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const mod = (a, m) => { const r = a % m; return r < 0 ? r + m : r; };     // 나머지는 항상 0 이상
const wrap = a => mod(a + Math.PI, TAU) - Math.PI;
const ease = (k, dt) => 1 - Math.exp(-k * dt);
const copysign = (x, y) => (y < 0 || Object.is(y, -0)) ? -Math.abs(x) : Math.abs(x);
const roundEven = v => { const f = Math.floor(v), d = v - f; return d > .5 ? f + 1 : d < .5 ? f : f + (f & 1); };
const cellKey = (cx, cy) => (cx + 512) * 4096 + (cy + 512);

export class Sim {
  // startS, timeLimit, wheelRadius 는 순서대로 주거나 {startS, timeLimit, wheelRadius} 로 준다
  constructor(track, startS = null, timeLimit = null, wheelRadius = .27) {
    if (startS !== null && typeof startS === 'object') ({ startS = null, timeLimit = null, wheelRadius = .27 } = startS);
    this.track = track;
    this.start_s = startS ?? track.s_start;
    this.limit = timeLimit || track.time_limit || TIME_LIMIT;
    this.wr = wheelRadius;
    // 오두막 현관 계단과 우편함도 단단하게(위치는 오두막 중심 기준)
    const [cx, cy] = track.cabin_pos;
    this.obs = track.obstacles.concat([[2.05, -5.6, .14], [-1, -3.2, .6], [0, -3.2, .6], [1, -3.2, .6]].map(
      ([x, y, r]) => ({ x: cx + x, y: cy + y, s: track.s_goal + 8, lat: x, r, kind: 'trunk', h: 1.2 })));
    this.grid = new Map();                                             // 장애물 격자(4m)
    this.obs.forEach((o, i) => {
      const R = o.r + 1.3;
      for (let gx = Math.floor((o.x - R) / 4); gx <= Math.floor((o.x + R) / 4); gx++) {
        for (let gy = Math.floor((o.y - R) / 4); gy <= Math.floor((o.y + R) / 4); gy++) {
          const k = cellKey(gx, gy);
          if (!this.grid.has(k)) this.grid.set(k, []);
          this.grid.get(k).push(i);
        }
      }
    });
    this.reset();
  }

  reset() {
    const p = this.track.at(this.start_s);
    this.x = p.x; this.y = p.y; this.yaw = p.a;
    this.vx = this.vy = this.speed = this.vlat = this.yaw_rate = 0;
    this.steer = this.steer_angle = 0; this.kick = 0;                  // kick: 충돌로 생긴 회전
    this.bounce = this.vb = this.roll = this.vr = this.pitch = this.vp = 0;
    this.wheel_spin = [0, 0, 0, 0]; this.wheel_z = [0, 0, 0, 0]; this.wet = [0, 0, 0, 0]; this.wet_i = [null, null, null, null];
    this.time = 0; this.hits = 0; this.events = []; this.count = 0; this.end_t = 0;
    this.braking = false; this.shake = 0; this.dist = 0; this.stuck = 0; this.last_hit = -9; this.clock = 0; this.touch = new Map();
    const l = this.track.locate(this.x, this.y);
    this.s = l.s; this.lat = l.lat; this.idx = l.i; this.state = 'title';
    this._ground(null);
  }

  begin() { this.reset(); this.state = 'count'; this.count = this.COUNT; }

  get left() { return Math.max(0, this.limit - this.time); }
  get progress() { const t = this.track; return clamp((this.s - t.s_start) / (t.s_goal - t.s_start), 0, 1); }

  // 제한 시간과 충돌 횟수로 매기는 별 1~3개
  stars() {
    if (this.left > this.limit * .25 && this.hits <= 2) return 3;
    return this.left > this.limit * .1 && this.hits <= 7 ? 2 : 1;
  }

  // throttle·steer 는 -1..1, brake 는 불리언
  step(dt, throttle = 0, steer = 0, brake = false) {
    const n = Math.max(1, roundEven(dt * 120)), h = dt / n;
    for (let i = 0; i < n; i++) this._sub(h, +throttle, +steer, !!brake);
  }

  // ---- 한 서브스텝
  _sub(h, thr, st, brake) {
    this.clock += h;
    const tr = this.track;
    if (this.state === 'count') {
      this.count -= h;
      if (this.count <= 0) { this.state = 'play'; this.events.push({ kind: 'go' }); }
    }
    if (this.state === 'play') this.time += h;
    else if (this.state === 'win') { [thr, st, brake] = this._park(); this.end_t += h; }
    else if (this.state === 'fail') { thr = 0; st = 0; brake = true; this.end_t += h; }
    else { thr = 0; st = 0; brake = true; }

    // 조향: 누르면 빠르게, 떼면 더 빨리 부드럽게 중앙으로. 고속일수록 완만
    const v0 = Math.abs(this.speed);
    const k = (st === 0 || st * this.steer < 0 ? 9.5 : 7.5) / (1 + v0 * .045);
    this.steer += (st - this.steer) * ease(k, h);
    if (st === 0 && Math.abs(this.steer) < .002) this.steer = 0;

    let fx = -Math.sin(this.yaw), fy = Math.cos(this.yaw);
    const rx = fy, ry = -fx;
    let vf = this.vx * fx + this.vy * fy, vl = this.vx * rx + this.vy * ry;
    const oldVf = vf;
    let nw = 0;
    for (let i = 0; i < 4; i++) if (this.wet[i] > 0) nw++;
    const wet = nw * .25;
    const off = clamp((Math.abs(this.lat) - tr.HALF_W) / 1.6, 0, 1);

    // 앞뒤 힘
    let a = 0;
    this.braking = false;
    if (brake) this.braking = true;
    else if (thr > 0) {
      if (vf < -.1) a += 9 * thr;
      else a += this.ACCEL * thr * Math.max(0, 1 - (vf / this.VMAX) ** 2);
    } else if (thr < 0) {
      if (vf > .25) { a -= 9 * -thr; this.braking = true; }
      else a -= 3.4 * -thr * Math.max(0, 1 + vf / this.VREV);
    }
    let res = .10 * v0 + (thr === 0 ? 0.9 : 0);                        // 구름 저항
    res += wet * (.35 * v0 + .085 * v0 * v0);                          // 물의 저항
    res += off * (.55 * v0 + .10 * v0 * v0);                           // 풀숲
    if (brake) res += this.BRAKE * (1 - .35 * wet);
    vf += a * h;
    vf = copysign(Math.max(0, Math.abs(vf) - res * h), vf);
    const grip = (brake && v0 > 2 ? 4 : 10) * (1 - .5 * wet) * (1 - .3 * off);
    vl *= Math.exp(-grip * h);

    // 선회: 저속은 회전 반경 2m, 고속은 회전율 약 1.1rad/s 로 제한
    const kappa = .5 / (1 + (vf / 4.9) ** 2) * this.steer;
    this.yaw_rate += (vf * kappa - this.yaw_rate) * ease(14, h);
    this.kick *= Math.exp(-6 * h);
    this.yaw = wrap(this.yaw + (this.yaw_rate + this.kick) * h);
    this.vx = fx * vf + rx * vl; this.vy = fy * vf + ry * vl;

    this._edge(h);
    this._unstick(h, thr);
    this.x += this.vx * h; this.y += this.vy * h;
    this._collide();
    const l = tr.locate(this.x, this.y, this.idx, 14);
    this.s = l.s; this.lat = l.lat; this.idx = l.i;

    fx = -Math.sin(this.yaw); fy = Math.cos(this.yaw);
    this.speed = this.vx * fx + this.vy * fy; this.vlat = this.vx * fy - this.vy * fx;
    this.dist += Math.abs(this.speed) * h;
    const lock = brake && Math.abs(this.speed) > .5;
    for (let i = 0; i < 4; i++) this.wheel_spin[i] = mod(this.wheel_spin[i] - this.speed * h / this.wr * (lock ? .35 : 1), TAU);
    this.steer_angle = this.steer * (.52 - .024 * Math.min(Math.abs(this.speed), 8));
    this._ground(h, (this.speed - oldVf) / h, this.speed * this.yaw_rate);
    this.shake *= Math.exp(-5 * h);

    if (this.state === 'play') {
      if (this.s >= tr.s_goal && Math.abs(this.lat) < tr.HALF_W + 2.6) { this.state = 'win'; this.events.push({ kind: 'win' }); }
      else if (this.time >= this.limit) { this.time = this.limit; this.state = 'fail'; this.events.push({ kind: 'fail' }); }
    }
  }

  // 도착 후 오두막 문 앞까지 스스로 굴러가 멈춘다 -> [throttle, steer, brake]
  _park() {
    const tr = this.track, rest = tr.s_goal + 3.4 - this.s;
    if (rest < .12 || this.end_t > 6) return [0, 0, true];
    const want = Math.min(3.6, Math.sqrt(2 * 1.7 * rest)), v = this.speed;
    const t = tr.at(this.s + 3.5);
    const e = wrap(Math.atan2(-(t.x - this.x), t.y - this.y) - this.yaw);
    return [clamp((want - v) * .8, v > .3 ? -.45 : 0, .6), clamp(e * 1.8, -1, 1), false];
  }

  // 길 밖에서 느려진 채 가속하면 차머리를 길 쪽으로 돌려 주고, 계속 막히면 후진을 안내한다
  _unstick(h, thr) {
    if (this.state !== 'play') { this.stuck = 0; return; }
    if (thr > 0 && Math.abs(this.speed) < 2.5 && Math.abs(this.lat) > this.track.HALF_W + .8) {
      const t = this.track.T[this.idx], aim = Math.atan2(-t[0], t[1]) + copysign(.6, this.lat);
      this.yaw = wrap(this.yaw + clamp(wrap(aim - this.yaw), -1, 1) * 1.3 * h);
    }
    if (thr > 0 && Math.abs(this.speed) < .6) this.stuck += h;
    else this.stuck = 0;
    if (this.stuck > 1.2) { this.stuck = -3; this.events.push({ kind: 'stuck' }); }
  }

  // 길에서 너무 멀어지면 안쪽으로 밀고, 한계선은 넘지 못하게 한다
  _edge(h) {
    const tr = this.track, n = tr.N[this.idx], t = tr.T[this.idx];
    const over = Math.abs(this.lat) - this.LAT_SOFT, sg = this.lat > 0 ? 1 : -1;
    if (over > 0) {
      let out = (this.vx * n[0] + this.vy * n[1]) * sg;
      const push = 3.2 * over + Math.max(0, out) * 3 * over;
      this.vx -= n[0] * sg * push * h; this.vy -= n[1] * sg * push * h;
      if (Math.abs(this.lat) > this.LAT_MAX) {
        out = (this.vx * n[0] + this.vy * n[1]) * sg;
        const ex = Math.abs(this.lat) - this.LAT_MAX;
        if (out > 0) { this.vx -= n[0] * sg * out; this.vy -= n[1] * sg * out; }
        this.x -= n[0] * sg * ex; this.y -= n[1] * sg * ex;
      }
    }
    const lo = tr.s_start - 6, hi = tr.s_goal + 4.2;
    const ex = Math.min(0, this.s - lo) + Math.max(0, this.s - hi);
    if (ex) {
      const vt = this.vx * t[0] + this.vy * t[1];
      if (vt * ex > 0) { this.vx -= t[0] * vt; this.vy -= t[1] * vt; }
      this.x -= t[0] * ex; this.y -= t[1] * ex;
    }
  }

  _collide() {
    const obs = this.obs;
    const near = this.grid.get(cellKey(Math.floor(this.x / 4), Math.floor(this.y / 4)));
    if (!near) return;
    for (let it = 0; it < 3; it++) {
      let moved = false;
      for (const i of near) {
        const o = obs[i];
        if ((o.x - this.x) ** 2 + (o.y - this.y) ** 2 > (o.r + 1.25) ** 2) continue;
        for (const [ly, r] of this.CIRCLES) {
          const fx = -Math.sin(this.yaw), fy = Math.cos(this.yaw);
          const dx = this.x + fx * ly - o.x, dy = this.y + fy * ly - o.y;
          const d = Math.hypot(dx, dy), pen = r + o.r - d;
          if (pen <= 0) continue;
          const nx = d > 1e-6 ? dx / d : -fx, ny = d > 1e-6 ? dy / d : -fy;
          moved = true;
          this.x += nx * pen; this.y += ny * pen;
          const lever = ly * (fx * ny - fy * nx);                      // 앞쪽이 밀리면 차체가 돌아간다
          this.yaw += clamp(lever * pen * .5, -.05, .05);
          const vn = this.vx * nx + this.vy * ny;
          if (vn >= 0) continue;
          this._impact(i, o, nx, ny, -vn, lever);
        }
      }
      if (!moved) break;
    }
  }

  _impact(i, o, nx, ny, vn, lever) {
    const fresh = this.clock - (this.touch.get(i) ?? -9) > .6 && this.clock - this.last_hit > .6 && vn > .7;
    this.touch.set(i, this.clock);
    const soft = o.kind.includes('mushroom'), e = fresh ? .42 : .05;
    this.vx += nx * vn * (1 + e); this.vy += ny * vn * (1 + e);
    if (!fresh || this.state !== 'play') return;
    let keep = soft ? .72 : .58;                                       // 스칠 때는 덜, 정면은 많이 잃는다
    keep = 1 - (1 - keep) * clamp(vn / 3.5, .35, 1);
    this.vx *= keep; this.vy *= keep;
    this.last_hit = this.clock; this.hits += 1;
    const p = clamp(vn / 6, .25, 1);
    this.kick += clamp(lever * vn * .55, -1.6, 1.6);
    const c = Math.cos(this.yaw), s = Math.sin(this.yaw), lx = nx * c + ny * s, ly = -nx * s + ny * c;
    this.vb += .9 * p; this.vr += lx * 2.3 * p; this.vp += ly * 2 * p; this.shake = Math.max(this.shake, p);
    this.events.push({ kind: 'hit', x: o.x + nx * o.r, y: o.y + ny * o.r, nx, ny, power: p, what: o.kind, index: i });
  }

  // 바퀴 네 점의 지면으로 차대 자세를, 스프링-댐퍼로 차체 흔들림을 구한다
  _ground(h, acc = 0, latAcc = 0) {
    const tr = this.track, c = Math.cos(this.yaw), s = Math.sin(this.yaw), z = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      const lx = this.WHEELS[i][0], ly = this.WHEELS[i][1];
      const wx = this.x + lx * c - ly * s, wy = this.y + lx * s + ly * c;
      z[i] = tr.height(wx, wy);
      const { i: pi, depth: d } = tr.puddleAt(wx, wy);
      if (d > 0 && this.wet[i] <= 0 && Math.abs(this.speed) > .8 && h) {
        this.events.push({ kind: 'splash', wheel: i, x: wx, y: wy, z: tr.puddles[pi].level, speed: Math.abs(this.speed), puddle: pi });
      }
      this.wet[i] = Math.max(0, d); this.wet_i[i] = d > 0 ? pi : null;
    }
    this.wheel_z = z;
    const gz = (z[0] + z[1] + z[2] + z[3]) / 4;
    const gp = Math.atan(((z[0] + z[1]) - (z[2] + z[3])) / 2 / 1.56), gr = Math.atan(((z[0] + z[2]) - (z[1] + z[3])) / 2 / .94);
    if (h === null) {
      this.z = gz; this.gpitch = gp; this.groll = gr; this.gvz = this.gvp = this.gvr = 0; this.zs = gz;
      return;
    }
    // 차대는 지면을 살짝 부드럽게 따라가고, 그 가속도가 차체를 흔든다
    const k = ease(38, h), nz = this.z + (gz - this.z) * k, np = this.gpitch + (gp - this.gpitch) * k, nr = this.groll + (gr - this.groll) * k;
    const az = (nz - this.z) / h - this.gvz, ap = (np - this.gpitch) / h - this.gvp, ar = (nr - this.groll) / h - this.gvr;
    this.gvz += az; this.gvp += ap; this.gvr += ar; this.z = nz; this.gpitch = np; this.groll = nr;
    const rough = Math.min(1, Math.abs(this.speed) / 6);               // 잔돌: 거리의 함수라 정지하면 멎는다
    const q = this.dist, jz = rough * (Math.sin(q * 5.1) + Math.sin(q * 8.3 + 1)) * 1.5, jr = rough * Math.sin(q * 3.7 + 2) * 3.2;
    acc = clamp(acc, -12, 12);
    this.vb += -az * .9 + (-150 * this.bounce - 5.6 * this.vb + jz) * h;
    this.vp += -ap * .75 + (-120 * (this.pitch - acc * .0062) - 5.4 * this.vp) * h;
    this.vr += -ar * .75 + (-105 * (this.roll - latAcc * .0085) - 4.8 * this.vr + jr) * h;
    this.bounce = clamp(this.bounce + this.vb * h, -.07, .22);
    this.pitch = clamp(this.pitch + this.vp * h, -.14, .14); this.roll = clamp(this.roll + this.vr * h, -.17, .17);
  }
}

const CONST = {
  CIRCLES: [[.74, .47], [0, .56], [-.74, .47]],                        // (앞뒤 위치, 반지름) 충돌 원
  WHEELS: [[-.47, .78], [.47, .78], [-.47, -.78], [.47, -.78]],        // FL FR RL RR
  VMAX: 7.9, VREV: 2.9, ACCEL: 4.4, BRAKE: 11,
  LAT_SOFT: 3.6, LAT_MAX: 5.6,                                         // 부드럽게 밀기 시작 / 한계
  COUNT: 3,
};
Object.assign(Sim, CONST);
Object.assign(Sim.prototype, CONST);
