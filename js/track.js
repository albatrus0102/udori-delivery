// 길·지형·장애물 데이터. 좌표는 블렌더 좌표(Z 위), 진행각 0 = +Y, 반시계 양수
// 격자 배열(H, D, Lat, wet, Sg)은 [iy * NX + ix]

const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

function hash2(ix, iy, seed) {
  let n = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 144269)) & 0x7fffffff;
  n = Math.imul(n ^ (n >> 13), 1274126177) & 0x7fffffff;
  return ((n ^ (n >> 16)) & 0xffff) / 65535;
}

// 0..1 값 노이즈 (원본과 같은 값)
export function vnoise(x, y, seed = 0) {
  const ix = Math.floor(x), iy = Math.floor(y);
  let fx = x - ix, fy = y - iy;
  fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy, seed), b = hash2(ix + 1, iy, seed), c = hash2(ix, iy + 1, seed), d = hash2(ix + 1, iy + 1, seed);
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}

export class Track {
  // meta: track.json, buf: 압축을 푼 track.bin (ArrayBuffer)
  constructor(meta, buf) {
    for (const k of ['HALF_W', 'X0', 'X1', 'Y0', 'Y1', 'RES', 'NX', 'NY', 'length', 's_start', 's_goal', 'cabin_pos', 'yard_z', 'time_limit']) this[k] = meta[k];
    this.puddles = meta.puddles;
    this.obstacles = meta.obstacles.map(row => Object.fromEntries(meta.obstacle_keys.map((k, i) => [k, row[i]])));
    this._buildPath(new DataView(buf), meta.n);
    this._buildHeight(new Uint8Array(buf, meta.n * 16), meta.h_min, meta.h_step);
    this._buildDistance();
    this._buildWet();
  }

  _buildPath(dv, n) {
    this.S = new Float64Array(n); this.P = []; this.T = []; this.N = [];
    const step = this.length / (n - 1);
    for (let i = 0; i < n; i++) {
      this.S[i] = i === n - 1 ? this.length : i * step;
      this.P.push([dv.getFloat64(i * 16, true), dv.getFloat64(i * 16 + 8, true)]);
    }
    const P = this.P;
    for (let i = 0; i < n; i++) {                        // 중앙 차분(양 끝은 한쪽 차분)
      const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1), d = b - a;
      const tx = (P[b][0] - P[a][0]) / d, ty = (P[b][1] - P[a][1]) / d, l = Math.sqrt(tx * tx + ty * ty);
      this.T.push([tx / l, ty / l]);
      this.N.push([ty / l, -tx / l]);                    // 진행 방향의 오른쪽
    }
  }

  _buildHeight(bytes, min, step) {
    const { NX, NY } = this, size = NX * NY, q = new Uint16Array(size);
    this.H = new Float32Array(size);
    for (let j = 0, k = 0; j < NY; j++) {
      for (let i = 0; i < NX; i++, k++) {
        const left = i ? q[k - 1] : 0, up = j ? q[k - NX] : 0, diag = i && j ? q[k - NX - 1] : 0;
        q[k] = ((bytes[k] << 8 | bytes[size + k]) + left + up - diag) & 0xffff;
        this.H[k] = min + q[k] * step;
      }
    }
  }

  // D: 길 중심까지 거리, Lat: 오른쪽 오프셋, Sg: 가장 가까운 점의 호 길이
  _buildDistance() {
    const { NX, NY, X0, Y0, RES, P, N, S } = this, size = NX * NY, n = S.length;
    this.D = new Float32Array(size); this.Lat = new Float32Array(size); this.Sg = new Float32Array(size);
    const px = new Float64Array(n), py = new Float64Array(n), idx = new Int32Array(n);
    for (let i = 0; i < n; i++) { px[i] = P[i][0]; py[i] = P[i][1]; }
    const dX = (X0 + RES) - X0, dY = (Y0 + RES) - Y0;
    for (let j = 0, c = 0; j < NY; j++) {
      const yy = Y0 + j * dY;
      let m = 0;
      for (let i = 0; i < n; i++) if (Math.abs(py[i] - yy) < 26) idx[m++] = i;
      for (let ix = 0; ix < NX; ix++, c++) {
        const x = X0 + ix * dX;
        let best = Infinity, k = 0;
        for (let t = 0; t < m; t++) {
          const i = idx[t], dx = x - px[i], dy = yy - py[i], d2 = dx * dx + dy * dy;
          if (d2 < best) { best = d2; k = i; }
        }
        this.D[c] = Math.sqrt(best); this.Sg[c] = S[k];
        this.Lat[c] = (x - px[k]) * N[k][0] + (yy - py[k]) * N[k][1];
      }
    }
  }

  // wet: 웅덩이 둘레 젖은 정도 0..1
  _buildWet() {
    const { NX, NY, X0, Y0, RES } = this, dX = (X0 + RES) - X0, dY = (Y0 + RES) - Y0;
    this.wet = new Float32Array(NX * NY);
    for (const p of this.puddles) {
      const c = Math.cos(-p.angle), s = Math.sin(-p.angle), R = Math.max(p.rx, p.ry) * 2.2 + 1;
      const i0 = Math.max(0, Math.floor((p.x - R - X0) / RES)), i1 = Math.min(NX - 1, Math.ceil((p.x + R - X0) / RES));
      const j0 = Math.max(0, Math.floor((p.y - R - Y0) / RES)), j1 = Math.min(NY - 1, Math.ceil((p.y + R - Y0) / RES));
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
        const x = X0 + i * dX, y = Y0 + j * dY, dx = x - p.x, dy = y - p.y;
        const u = dx * c - dy * s, v = dx * s + dy * c;
        const q = Math.sqrt((u / p.rx) ** 2 + (v / p.ry) ** 2) + .35 * (vnoise(x * 1.1, y * 1.1, 77) - .5);
        const k = j * NX + i;
        this.wet[k] = Math.max(this.wet[k], 1 - smoothstep(.9, 1.8, q));
      }
    }
  }

  // 호 길이 s, 오른쪽 오프셋 lat -> {x, y, a}
  at(s, lat = 0) {
    const S = this.S, last = S.length - 1;
    let i;
    if (s <= S[0]) i = 0;
    else if (s >= S[last]) i = last;
    else {
      let lo = 0, hi = last;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (S[m] <= s) lo = m; else hi = m; }
      i = lo + (s - S[lo]) / (S[lo + 1] - S[lo]);
    }
    const k = Math.floor(i), k1 = Math.min(k + 1, last), f = i - k;
    const P = this.P, N = this.N, T = this.T;
    const px = P[k][0] * (1 - f) + P[k1][0] * f, py = P[k][1] * (1 - f) + P[k1][1] * f;
    const nx = N[k][0] * (1 - f) + N[k1][0] * f, ny = N[k][1] * (1 - f) + N[k1][1] * f;
    const tx = T[k][0] * (1 - f) + T[k1][0] * f, ty = T[k][1] * (1 - f) + T[k1][1] * f;
    return { x: px + nx * lat, y: py + ny * lat, a: Math.atan2(-tx, ty) };
  }

  // 가장 가까운 길 위치 -> {s, lat, i}. hint(인덱스)가 있으면 그 둘레만 찾는다
  locate(x, y, hint = null, window = 30) {
    const P = this.P;
    const lo = hint === null ? 0 : Math.max(0, hint - window);
    const hi = hint === null ? P.length : Math.min(P.length, hint + window);
    let best = Infinity, i = lo;
    for (let k = lo; k < hi; k++) {
      const dx = P[k][0] - x, dy = P[k][1] - y, d2 = dx * dx + dy * dy;
      if (d2 < best) { best = d2; i = k; }
    }
    const vx = x - P[i][0], vy = y - P[i][1];
    return { s: this.S[i] + (vx * this.T[i][0] + vy * this.T[i][1]), lat: vx * this.N[i][0] + vy * this.N[i][1], i };
  }

  // 격자 G 의 쌍선형 보간
  sample(G, x, y) {
    const { NX, NY } = this;
    const fx = Math.min(Math.max((x - this.X0) / this.RES, 0), NX - 1.001), fy = Math.min(Math.max((y - this.Y0) / this.RES, 0), NY - 1.001);
    const i = Math.floor(fx), j = Math.floor(fy), u = fx - i, v = fy - j, k = j * NX + i;
    return (G[k] * (1 - u) + G[k + 1] * u) * (1 - v) + (G[k + NX] * (1 - u) + G[k + NX + 1] * u) * v;
  }

  height(x, y) { return this.sample(this.H, x, y); }

  // (x,y)에 물이 있으면 {i: 웅덩이 번호, depth > 0}, 아니면 {i: null, depth: 0}
  puddleAt(x, y) {
    const ps = this.puddles;
    for (let i = 0; i < ps.length; i++) {
      const p = ps[i];
      if (Math.abs(p.x - x) < 5 && Math.abs(p.y - y) < 5 && Math.hypot(p.x - x, p.y - y) < p.ry * 1.3) {
        const d = p.level - this.height(x, y);
        if (d > 0) return { i, depth: d };
      }
    }
    return { i: null, depth: 0 };
  }
}

async function gunzip(buf) {
  const b = new Uint8Array(buf);
  if (b[0] !== 0x1f || b[1] !== 0x8b) return buf;          // 서버가 이미 푼 경우
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

export async function parseTrack(meta, bin) { return new Track(meta, await gunzip(bin)); }

export async function loadTrack(base = 'assets/') {
  const get = async name => {
    const r = await fetch(base + name);
    if (!r.ok) throw new Error(`${name} 불러오기 실패 (${r.status})`);
    return r;
  };
  const [meta, bin] = await Promise.all([get('track.json').then(r => r.json()), get('track.bin').then(r => r.arrayBuffer())]);
  return parseTrack(meta, bin);
}
