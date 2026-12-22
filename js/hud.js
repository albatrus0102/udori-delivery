// 화면 표시. 값이 바뀔 때만 DOM 을 고친다.
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };

export class Hud {
  constructor(track, limit) {
    this.old = new Map(); this.flash = 0; this.toastT = 0; this.clock = 0; this.best = null; this.isNew = false; this.view = '';
    $('limit').textContent = Math.round(limit);
    const L = track.s_goal - track.s_start;
    for (const p of track.puddles) { const i = document.createElement('i'); i.style.left = `${(p.s - track.s_start) / L * 100}%`; $('puddles').append(i); }
    this.resize();
  }
  resize() {
    const W = innerWidth, H = innerHeight, tall = W < H;
    document.documentElement.style.setProperty('--u', clamp(tall ? Math.min(W / 560, H / 900) : Math.min(W / 1000, H / 720), .45, 4).toFixed(3));
    document.body.classList.toggle('tall', tall);
  }
  text(id, v) { if (this.old.get(id) !== v) { this.old.set(id, v); $(id).textContent = v; } }
  style(id, prop, v) { const k = id + prop; if (this.old.get(k) !== v) { this.old.set(k, v); $(id).style.setProperty(prop, v); } }
  show(id, on) { const k = `${id}?`; if (this.old.get(k) !== on) { this.old.set(k, on); $(id).hidden = !on; } }
  say(t) { this.toastT = 2.2; $('toast').textContent = t; }

  update(dt, sim, paused) {
    this.clock += dt; this.flash = Math.max(0, this.flash - dt * 2.2); this.toastT = Math.max(0, this.toastT - dt);
    const st = sim.state, title = st === 'title' && !paused, end = st === 'win' || st === 'fail', drive = st === 'play' || st === 'count';
    this.style('toast', 'opacity', Math.min(1, this.toastT * 2).toFixed(2));
    this.show('title', title); this.show('pause', paused); this.show('shade', paused || st === 'fail');
    this.style('shade', 'opacity', paused ? '0.45' : (.5 * smooth((sim.end_t - .3) / .7)).toFixed(2));
    let a = st === 'play' || paused ? 1 : end ? 1 - smooth(sim.end_t / .5) : st === 'count' ? smooth((sim.COUNT - sim.count - 1.2) / .8) : 0;
    this.show('play', a > 0); this.style('play', 'opacity', a.toFixed(2)); this.show('pads', drive && !paused); this.show('btn-pause', drive && !paused);
    if (a > 0) this.play(sim);
    this.show('count', !paused && (st === 'count' || (st === 'play' && sim.time < .9)));
    if (!$('count').hidden) this.countdown(sim);
    a = end && !paused ? smooth((sim.end_t - (st === 'win' ? 1.3 : .3)) / .7) : 0; this.show('result', a > 0);
    if (a > 0) this.result(sim, a);
  }
  play(sim) {
    const left = sim.left, low = left < 15 && sim.state === 'play', t = Math.ceil(left * 10 - 1e-6), k = low ? .5 + .5 * Math.sin(this.clock * 7) : 0;
    this.text('time', `${Math.floor(t / 600)}:${String(Math.floor(t % 600 / 10)).padStart(2, '0')}`); this.text('tenth', `.${t % 10}`);
    this.style('timebox', '--low', k.toFixed(2)); this.text('hits', String(sim.hits)); this.style('hitbox', '--flash', (this.flash * .4).toFixed(2));
    this.style('bar', '--p', sim.progress.toFixed(4));
    const kmh = Math.abs(sim.speed) * 3.6; this.text('kmh', kmh.toFixed(0)); this.style('kmh', 'color', sim.speed < -.3 ? 'var(--red)' : ''); this.style('gauge', '--p', Math.min(1, kmh / 27).toFixed(2));
    this.style('tips', 'opacity', sim.state === 'play' ? clamp(6 - sim.time, 0, 1).toFixed(2) : '0');
  }
  countdown(sim) {
    const go = sim.state === 'play', f = go ? sim.time / .9 : 1 - (sim.count % 1 || 1);
    this.text('count', go ? '출발!' : String(Math.max(1, Math.ceil(sim.count)))); $('count').classList.toggle('go', go);
    this.style('count', 'opacity', (go ? 1 - smooth((f - .45) / .55) : 1 - .75 * smooth((f - .7) / .3)).toFixed(2));
    this.style('count', '--s', (1 + .28 * (1 - smooth(f / .28))).toFixed(3));
  }
  result(sim, a) {
    const win = sim.state === 'win'; $('result').classList.toggle('win', win); this.style('result', 'opacity', a.toFixed(2)); this.style('result', '--dy', (1 - a).toFixed(2));
    this.text('r-title', win ? '배달 완료!' : '시간이 다 됐어요'); this.text('r-sub', win ? '' : '안개가 걷히기 전에 다시 달려 볼까요?');
    this.text('r-name', win ? '도착 시간' : '달려온 길'); this.text('r-val', win ? `${sim.time.toFixed(1)}초` : `${(sim.progress * 100).toFixed(0)}%`); this.text('r-hits', `${sim.hits}회`);
    this.text('r-best', !win ? '' : this.isNew ? '이번 최고 기록이에요' : this.best ? `최고 기록 ${this.best.toFixed(1)}초` : '');
    const stars = sim.stars();
    for (let i = 0; i < 3; i++) { const q = win && i < stars ? smooth((sim.end_t - 2 - i * .35) / .3) : 0; this.style(`star${i}`, '--q', q.toFixed(2)); }
    if (win) $('stars').setAttribute('aria-label', `별 ${stars}개`);
  }
  setBest(v) { this.best = v; this.text('t-best', v ? `최고 기록 ${v.toFixed(1)}초` : ''); }
  setQuality(k) { for (const b of document.querySelectorAll('[data-q]')) b.setAttribute('aria-pressed', String(Number(b.dataset.q) === k)); }
}
