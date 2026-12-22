// 우돌이 배달: 불러오기, 게임 진행, 화면 갱신
import * as THREE from 'three';
import { loadTrack } from './track.js';
import { Sim } from './sim.js';
import { buildWorld } from './world.js';
import { buildVan } from './van.js';
import { ChaseCam } from './camera.js';
import { Splash } from './splash.js';
import { Hud } from './hud.js';
import { Input } from './input.js';
import { Post, setupTone } from './post.js';
import { Quality, NAMES } from './quality.js';
import { Autopilot } from './autopilot.js';

const $ = (id) => document.getElementById(id);
const STEP = 1 / 120, WHEELS = [[-.47, .78], [.47, .78], [-.47, -.78], [.47, -.78]];
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const wrap = (a) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));

// 시험용 주소: ?s=시작위치 &limit=초 &auto=1 &q=0~2 &debug=1. 하나라도 쓰면 최고 기록에 남기지 않는다
const query = new URLSearchParams(location.search), num = (k) => { const v = parseFloat(query.get(k)); return Number.isFinite(v) ? v : null; };
const TEST = ['s', 'limit', 'auto', 'q', 'debug'].some((k) => query.has(k));

const store = {                                                          // 저장소가 막혀 있어도 게임은 된다
  key: 'udori-delivery.best',
  load() { try { const v = parseFloat(localStorage.getItem(this.key)); return v > 0 ? v : null; } catch { return null; } },
  save(v) { try { localStorage.setItem(this.key, String(v)); } catch { /* 이번 접속 동안만 기억 */ } },
};

class Game {
  constructor(renderer) { this.renderer = renderer; this.paused = false; this.last = null; this.acc = 0; this.stop = false; this.size = [0, 0]; this.phone = matchMedia('(pointer: coarse)').matches; }

  async load(progress) {
    const r = this.renderer; progress(.03);
    const track = this.track = await loadTrack('assets/'); progress(.15);
    this.scene = new THREE.Scene(); this.root = new THREE.Object3D(); this.root.rotation.x = -Math.PI / 2; this.scene.add(this.root); this.root.updateMatrixWorld();
    this.world = await buildWorld({ scene: this.scene, root: this.root, renderer: r, track, onProgress: (p) => progress(.15 + .65 * clamp(p || 0, 0, 1)) });
    this.van = await buildVan({ root: this.root, track }); progress(.86);
    const start = num('s'); this.sim = new Sim(track, start === null ? null : clamp(start, track.s_start, track.s_goal - 2), num('limit') > 0 ? num('limit') : null, this.van.wheelRadius || .27);
    this.view = Object.create(this.sim); this.prev = {}; this.keep(); this.blend(1);
    this.fx = new Splash(this.root, track, WHEELS); this.chase = new ChaseCam(track); this.post = new Post(r, this.phone); this.auto = query.get('auto') === '1' ? new Autopilot(track) : null;
    this.hud = new Hud(track, this.sim.limit); this.hud.setBest(store.load()); this.vanPos = new THREE.Vector3();
    this.quality = new Quality(this.phone, (q, scale) => this.setQuality(q, scale));
    const q = num('q'); if (q !== null) this.quality.manual(clamp(q | 0, 0, 2)); this.hud.setQuality(q === null ? -1 : clamp(q | 0, 0, 2));
    this.fit(true); this.apply(1 / 60, []); progress(.92);
    await this.warm(); progress(1);
  }
  /** 첫 화면이 끊기지 않게 셰이더를 미리 준비한다 */
  async warm() {
    const show = this.fx.meshes.map((m) => [m, m.visible, m.count]); for (const [m] of show) { m.visible = true; if (m.isInstancedMesh) m.count = 1; }
    this.renderer.setRenderTarget(this.post.active ? this.warmRT ||= new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType }) : null);
    try { await this.renderer.compileAsync(this.scene, this.chase.cam); } finally { this.renderer.setRenderTarget(null); }
    this.draw(); for (const [m, v, n] of show) { m.visible = v; if (m.isInstancedMesh) m.count = n; }
  }

  // ---- 화면 크기와 화질
  setQuality(q, scale) {
    this.scale = scale;
    if (q !== this.q) { this.q = q; this.world.setQuality(q); this.van.setQuality?.(q); this.post.setQuality(q); }
    this.fit(true);
  }
  fit(force = false) {
    const w = Math.max(1, innerWidth), h = Math.max(1, innerHeight), d = devicePixelRatio || 1;
    if (!force && w === this.size[0] && h === this.size[1] && d === this.dpr) return;
    this.size = [w, h]; this.dpr = d;
    const most = Math.sqrt((this.phone ? 1.6e6 : 2.4e6) / (w * h));         // 고해상도 화면에서 그릴 점의 수를 제한
    this.renderer.setPixelRatio(Math.max(.4, Math.min(d, 2, most) * this.scale)); this.renderer.setSize(w, h, false); this.hud.resize();
  }

  // ---- 물리(초당 120번 고정)와 화면 사이를 잇는 보간
  keep() {
    const s = this.sim, p = this.prev;
    for (const k of ['x', 'y', 'z', 'yaw', 'gpitch', 'groll', 'bounce', 'pitch', 'roll', 'steer_angle']) p[k] = s[k];
    p.spin = [...s.wheel_spin]; p.wz = [...s.wheel_z];
  }
  blend(a) {
    const s = this.sim, p = this.prev, v = this.view, put = (k, x) => Object.defineProperty(v, k, { value: x, writable: true, configurable: true, enumerable: true });
    for (const k of ['x', 'y', 'z', 'bounce', 'pitch', 'roll', 'steer_angle', 'gpitch', 'groll']) put(k, p[k] + (s[k] - p[k]) * a);
    put('yaw', p.yaw + wrap(s.yaw - p.yaw) * a); put('wheel_spin', s.wheel_spin.map((x, i) => p.spin[i] + wrap(x - p.spin[i]) * a)); put('wheel_z', s.wheel_z.map((x, i) => p.wz[i] + (x - p.wz[i]) * a));
  }

  // ---- 매 프레임
  tick(ms) {
    if (this.stop) return;
    const now = ms / 1000; if (this.last === null) { this.last = now; return; }
    const real = now - this.last; if (real <= 0) return; this.last = now; const dt = Math.min(real, .1);
    this.fit(); this.quality.tick(real, this.sim.state !== 'title');
    if (!this.paused) this.advance(dt);
    this.hud.update(dt, this.sim, this.paused);
    if (!this.paused || this.dirty !== this.frameKey()) { this.draw(); this.dirty = this.frameKey(); }   // 멈춘 동안에는 다시 그리지 않는다
  }
  frameKey() { return `${this.paused}|${this.size}|${this.dpr}|${this.scale}|${this.q}`; }
  advance(dt) {
    this.acc += dt; const i = this.auto ? this.auto.read(this.sim) : this.input.read(); let ev = [];
    while (this.acc >= STEP - 1e-9) { this.keep(); this.sim.step(STEP, i.thr, i.steer, i.brake); this.acc -= STEP; }
    if (this.sim.events.length) { ev = this.sim.events; this.sim.events = []; }
    this.blend(clamp(this.acc / STEP, 0, 1)); this.apply(dt, ev);
  }
  /** 물리 상태를 장면에 옮긴다 */
  apply(dt, events) {
    const s = this.view, van = this.van;
    for (const e of events) {
      if (e.kind === 'hit') { this.hud.flash = 1; if (!this.auto) navigator.vibrate?.(40); }
      else if (e.kind === 'splash') this.world.rippleHit?.(e.puddle, e.x, e.y);
      else if (e.kind === 'stuck') this.hud.say(document.body.classList.contains('touch') ? '브레이크·후진 버튼으로 잠깐 뒤로 가 보세요' : 'S 또는 ↓ 키로 잠깐 후진해 보세요');
      else if (e.kind === 'win') this.record(this.sim.time);
    }
    van.root.position.set(s.x, s.y, s.z); van.root.rotation.set(s.gpitch, s.groll, s.yaw, 'ZYX');               // 블렌더 XYZ 오일러 = three ZYX
    van.body.position.set(0, 0, s.bounce + .0025 * Math.sin(s.clock * 43)); van.body.rotation.set(s.pitch, s.roll, 0, 'ZYX');
    const tp = Math.tan(s.gpitch), tr = Math.tan(s.groll);
    for (let i = 0; i < 4; i++) {
      const w = van.wheelPos[i], [x, y, z] = w.isVector3 ? [w.x, w.y, w.z] : w, [lx, ly] = WHEELS[i];
      van.wheelPivots[i].position.set(x, y, z + clamp(s.wheel_z[i] - (s.z + ly * tp - lx * tr), -.06, .10)); van.wheelPivots[i].rotation.set(0, 0, i < 2 ? s.steer_angle : 0); van.wheelMeshes[i].rotation.x = s.wheel_spin[i];
    }
    const b = s.braking && s.state !== 'title'; if (b !== this.brakeOn) { this.brakeOn = b; van.setBrake(b); }
    this.fx.update(dt, s, events); this.chase.update(dt, s, this.size[0] / this.size[1]);
    this.world.update(this.chase.t, dt, this.chase.cam, this.vanPos.set(s.x, s.y, s.z));
  }
  draw() { this.post.render(this.scene, this.chase.cam, this.chase.focus); }

  // ---- 진행
  record(t) { const h = this.hud; h.isNew = !h.best || t < h.best; if (h.isNew) { h.setBest(t); if (!TEST) store.save(t); } }
  start() { const s = this.sim; if (s.state === 'title' && !this.paused) this.restart(); }
  restart() { this.input.clear(); this.sim.begin(); this.keep(); this.acc = 0; this.fx.clear(); this.paused = false; this.chase.ang = null; this.chase.zoff = null; this.chase.pull = 1; document.activeElement?.blur?.(); this.quality.rest(); }
  home() { this.sim.reset(); this.keep(); this.acc = 0; this.fx.clear(); this.chase.reset(); this.paused = false; this.input.clear(); document.activeElement?.blur?.(); this.quality.rest(); }
  pause(on = !this.paused) {
    if (on === this.paused || (on && !['play', 'count'].includes(this.sim.state))) return;
    this.paused = on; this.input.clear(); this.quality.rest(); document.activeElement?.blur?.();
  }
  get ended() { return ['win', 'fail'].includes(this.sim.state) && this.sim.end_t > 1.2; }
  setAuto(k) { if (k < 0) { this.quality.automatic(); this.hud.say('화질 자동 조절'); } else { this.quality.manual(k); this.hud.say(`화질 ${k + 1} · ${NAMES[k]}`); } this.hud.setQuality(k); }
  key(code) {
    const st = this.sim.state;
    if (code === 'Escape') { if (this.paused || this.ended) this.home(); else this.pause(true); }
    else if (code === 'Enter' || code === 'NumpadEnter') { if (this.paused) this.pause(false); else if (st === 'title') this.start(); else if (this.ended) this.restart(); }
    else if (code === 'KeyR') { if (st !== 'title') this.restart(); }
    else if (code === 'KeyP') this.pause();
    else { const m = /^(?:Digit|Numpad)([0-3])$/.exec(code); if (m) this.setAuto(m[1] - 1); }
  }
  controls() {
    const touch = (on) => document.body.classList.toggle('touch', on); touch(this.phone);
    this.input = new Input({ pads: document.querySelectorAll('.pad'), onKey: (c) => this.key(c), onTouch: touch });
    const on = (id, f) => $(id).addEventListener('click', f);
    on('btn-start', () => this.start()); on('btn-pause', () => this.pause(true)); on('p-go', () => this.pause(false)); on('p-re', () => this.restart()); on('p-home', () => this.home()); on('r-re', () => this.restart()); on('r-home', () => this.home());
    for (const b of document.querySelectorAll('[data-q]')) b.addEventListener('click', () => this.setAuto(Number(b.dataset.q)));
    const full = $('btn-full'), el = document.documentElement;
    if (el.requestFullscreen && document.fullscreenEnabled) {
      full.hidden = false;
      on('btn-full', async () => { try { if (document.fullscreenElement) await document.exitFullscreen(); else { await el.requestFullscreen({ navigationUI: 'hide' }); if (this.phone) await screen.orientation?.lock?.('landscape'); } } catch { /* 지원하지 않는 기기 */ } });
    }
    document.addEventListener('visibilitychange', () => { if (document.hidden) this.pause(true); this.last = null; this.quality.rest(); });
  }
}

function problem(title, text, button) { window.showProblem(title, text, button); }

async function main() {
  const canvas = $('view'), cover = $('cover'), bar = $('c-bar').firstElementChild; let game = null;
  document.body.classList.toggle('tall', innerWidth < innerHeight);
  const opt = { antialias: false, alpha: false, stencil: false, powerPreference: 'high-performance' };
  let gl = null; try { gl = canvas.getContext('webgl2', opt); } catch { /* 아래에서 안내 */ }
  if (!gl) return problem('3D 화면을 켤 수 없어요', '이 게임에는 WebGL2 가 필요해요. 최신 브라우저로 열거나, 브라우저 설정에서 하드웨어 가속을 켠 뒤 다시 시도해 주세요.');
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); if (game) game.stop = true; problem('화면 연결이 끊겼어요', '기기의 그래픽 메모리가 부족했을 수 있어요. 아래 버튼을 누르면 처음부터 다시 열려요.'); });
  try {
    const renderer = new THREE.WebGLRenderer({ canvas, context: gl, ...opt }); setupTone(renderer);
    game = new Game(renderer); await game.load((p) => bar.style.setProperty('--p', p));
    if (game.stop) return;
    game.controls(); if (query.get('debug') === '1') window.udori = game;
    let shown = false;
    renderer.setAnimationLoop((t) => {
      if (game.stop) return;
      try { game.tick(t); } catch (e) { game.stop = true; console.error(e); problem('게임이 멈췄어요', '예상하지 못한 문제가 생겼어요. 아래 버튼을 눌러 다시 시작해 주세요.'); return; }
      if (!shown) { shown = true; cover.style.opacity = 0; cover.style.pointerEvents = 'none'; setTimeout(() => { if (!cover.classList.contains('bad')) cover.hidden = true; }, 650); }
    });
    if (game.auto) game.start();
  } catch (e) {
    console.error(e); if (game) game.stop = true;
    problem('숲을 불러오지 못했어요', '인터넷 연결을 확인하고 다시 시도해 주세요.');
  }
}
main();
