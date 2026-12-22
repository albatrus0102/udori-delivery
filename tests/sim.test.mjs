// 파이썬 원본과 비교. 실행: node tests/sim.test.mjs
import fs from 'node:fs';
import zlib from 'node:zlib';
import { parseTrack } from '../js/track.js';
import { Sim } from '../js/sim.js';

const file = p => fs.readFileSync(new URL(p, import.meta.url));
const data = JSON.parse(zlib.gunzipSync(file('./traces.json.gz')));
const bin = new Uint8Array(file('../assets/track.bin')).slice().buffer;
let t0 = performance.now();
const tr = await parseTrack(JSON.parse(file('../assets/track.json')), bin);
console.log(`track 만들기 ${(performance.now() - t0).toFixed(0)}ms`);

let failed = 0;
const check = (name, ok, info = '') => { console.log(`  ${ok ? '통과' : '실패'} ${name} ${info}`); if (!ok) failed++; };
const angle = d => Math.abs(Math.atan2(Math.sin(d), Math.cos(d)));
const e = v => v.toExponential(1);

console.log('== 길·지형');
{
  const g = data.track;
  let m = 0;
  for (const k of ['length', 's_start', 's_goal', 'yard_z']) m = Math.max(m, Math.abs(tr[k] - g[k]));
  g.S.forEach((v, j) => { const i = j * 37; m = Math.max(m, Math.abs(tr.S[i] - v), Math.abs(tr.T[i][0] - g.T[j][0]), Math.abs(tr.T[i][1] - g.T[j][1]), Math.abs(tr.N[i][0] - g.N[j][0]), Math.abs(tr.N[i][1] - g.N[j][1])); });
  check('중심선 S·T·N', tr.S.length === g.n && m < 1e-9, e(m));
  let eh = 0, ed = 0, ew = 0, es = 0;
  for (const [k, H, D, Lat, wet, Sg] of data.grid) {
    eh = Math.max(eh, Math.abs(tr.H[k] - H)); ew = Math.max(ew, Math.abs(tr.wet[k] - wet)); es = Math.max(es, Math.abs(tr.Sg[k] - Sg));
    ed = Math.max(ed, Math.abs(tr.D[k] - D), Math.abs(tr.Lat[k] - Lat));
  }
  check('격자 H', eh < 1e-4, `최대 ${(eh * 1000).toFixed(3)}mm`);
  check('격자 D·Lat·Sg·wet', ed < 1e-4 && es < 1e-4 && ew < 1e-6, `D/Lat ${e(ed)} Sg ${e(es)} wet ${e(ew)}`);
  let ea = 0, el = 0, hh = 0, bad = 0;
  for (const p of data.probes) {
    const a = tr.at(p.s, p.lat), l = tr.locate(p.x, p.y), lh = tr.locate(p.x, p.y, p.hint, 14), q = tr.puddleAt(p.x, p.y);
    ea = Math.max(ea, Math.abs(a.x - p.at[0]), Math.abs(a.y - p.at[1]), angle(a.a - p.at[2]));
    el = Math.max(el, Math.abs(l.s - p.loc[0]), Math.abs(l.lat - p.loc[1]), Math.abs(lh.s - p.loch[0]), Math.abs(lh.lat - p.loch[1]));
    if (l.i !== p.loc[2] || lh.i !== p.loch[2] || q.i !== p.pud[0] || Math.abs(q.depth - p.pud[1]) > 1e-4) bad++;
    hh = Math.max(hh, Math.abs(tr.height(p.x, p.y) - p.h));
  }
  check('at·locate', ea < 1e-9 && el < 1e-9 && !bad, `${e(ea)} ${e(el)} 불일치 ${bad}`);
  check('height', hh < 1e-4, `최대 ${(hh * 1000).toFixed(3)}mm`);
}

console.log('== 궤적 (위치차 m, 방향차 rad, 높이차 mm)');
const col = Object.fromEntries(data.keys.map((k, i) => [k, i + 1]));
let steps = 0, stepMs = 0, worst = 0, total = 0;
for (const r of data.runs) {
  const s = new Sim(tr, r.start, r.limit);
  if (r.begin) s.begin();
  const events = [];
  let f = 0, j = 0, dp = 0, dy = 0, dz = 0, db = 0, split = null;
  const compare = () => {
    const q = r.samples[j++];
    const d = Math.hypot(s.x - q[col.x], s.y - q[col.y]);
    dp = Math.max(dp, d); dy = Math.max(dy, angle(s.yaw - q[col.yaw])); dz = Math.max(dz, Math.abs(s.z - q[col.z]));
    db = Math.max(db, Math.abs(s.bounce - q[col.bounce]), Math.abs(s.roll - q[col.roll]), Math.abs(s.pitch - q[col.pitch]));
    if (split === null && (d > .01 || s.hits !== q[col.hits])) split = f;
  };
  compare();
  for (const [n, dt, thr, st, br] of r.inputs) {
    for (let k = 0; k < n; k++) {
      t0 = performance.now(); s.step(dt, thr, st, !!br); stepMs += performance.now() - t0; steps++;
      for (const ev of s.events) events.push({ ...ev, f });
      s.events = [];
      if (j < r.samples.length && r.samples[j][0] === f) compare();
      f++;
    }
  }
  const key = a => a.map(v => `${v.f}:${v.kind}:${v.index ?? v.wheel ?? ''}:${v.puddle ?? v.what ?? ''}`).join(',');
  // 웅덩이 가장자리(수심 > 0 판정)는 높이 양자화(0.04mm)에도 갈릴 수 있어 물보라는 개수만 본다
  const main = a => a.filter(v => v.kind !== 'splash');
  const splash = a => a.length - main(a).length;
  let ee = 0;
  const sameEvents = key(main(events)) === key(main(r.events)) && Math.abs(splash(events) - splash(r.events)) <= 3;
  if (key(events) === key(r.events)) events.forEach((v, i) => { for (const k of ['x', 'y', 'z', 'nx', 'ny', 'power', 'speed']) if (k in v) ee = Math.max(ee, Math.abs(v[k] - r.events[i][k])); });
  const end = { state: s.state, time: s.time, hits: s.hits, stars: s.stars() };
  const sameEnd = end.state === r.end.state && end.hits === r.end.hits && end.stars === r.end.stars && Math.abs(end.time - r.end.time) < .05;
  total++; worst = Math.max(worst, dp);
  check(r.name.padEnd(11), sameEnd && sameEvents && dp < .05 && ee < .01,
    `${end.state} ${end.time.toFixed(2)}s 충돌 ${end.hits} | 위치 ${e(dp)} 방향 ${e(dy)} 높이 ${(dz * 1000).toFixed(3)} 흔들림 ${e(db)} | 사건 ${events.length}${sameEvents ? '=' : '≠' + r.events.length}` + (split === null ? '' : ` | ${split}프레임부터 갈림`));
}
console.log(`궤적 ${total}개, 최대 위치차 ${e(worst)}m`);

// 성능: 60fps 한 프레임(서브스텝 2개)
{
  const s = new Sim(tr);
  const drive = () => {
    s.begin(); s.step(3.01);
    for (let i = 0; i < 4000; i++) { const p = tr.at(s.s + 4); s.step(1 / 60, 1, Math.max(-1, Math.min(1, 3 * Math.atan2(Math.sin(Math.atan2(-(p.x - s.x), p.y - s.y) - s.yaw), Math.cos(Math.atan2(-(p.x - s.x), p.y - s.y) - s.yaw))))); s.events.length = 0; }
  };
  drive(); t0 = performance.now(); drive(); drive();
  console.log(`step(1/60) 평균 ${((performance.now() - t0) / (2 * 4180)).toFixed(4)}ms (시험 중 평균 ${(stepMs / steps).toFixed(4)}ms)`);
}
console.log(failed ? `실패 ${failed}건` : '모두 통과');
process.exit(failed ? 1 : 0);
