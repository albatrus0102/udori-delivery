// 키보드(한/영 상태와 무관하게 물리 키 위치로)와 터치 조작
const DRIVE = { KeyW: 'up', ArrowUp: 'up', KeyS: 'down', ArrowDown: 'down', KeyA: 'left', ArrowLeft: 'left', KeyD: 'right', ArrowRight: 'right', Space: 'brake' };
const SCROLL = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'PageUp', 'PageDown', 'Home', 'End']);

export class Input {
  /** onKey(code): 한 번 눌림. onTouch(켜짐): 터치 조작 화면으로 바꿀 때 */
  constructor({ pads, onKey, onTouch }) {
    this.keys = new Set(); this.touches = new Map(); this.pads = [...pads]; this.onKey = onKey; this.onTouch = onTouch;
    addEventListener('keydown', (e) => this.down(e)); addEventListener('keyup', (e) => this.keys.delete(e.code));
    for (const n of ['blur', 'pagehide']) addEventListener(n, () => this.clear());
    document.addEventListener('visibilitychange', () => { if (document.hidden) this.clear(); });

    for (const pad of this.pads) {
      const b = [...pad.querySelectorAll('[data-act]')];
      const set = (e) => { this.touches.set(e.pointerId, pick(b, e.clientX, e.clientY)); this.paint(); };
      pad.addEventListener('pointerdown', (e) => {
        if (e.pointerType === 'mouse' && e.button !== 0) return;
        e.preventDefault(); try { pad.setPointerCapture(e.pointerId); } catch { /* 이미 끝난 포인터 */ } set(e);
      });
      pad.addEventListener('pointermove', (e) => { if (this.touches.has(e.pointerId)) set(e); });       // 떼지 않고 옆 버튼으로 미끄러뜨리기
      for (const n of ['pointerup', 'pointercancel', 'lostpointercapture']) pad.addEventListener(n, (e) => { this.touches.delete(e.pointerId); this.paint(); });
    }
    addEventListener('pointerdown', (e) => this.onTouch(e.pointerType !== 'mouse'), true);
    // 확대, 당겨서 새로고침, 길게 누르기 메뉴 막기
    document.addEventListener('contextmenu', (e) => e.preventDefault());
    document.addEventListener('touchmove', (e) => { if (!e.target.closest?.('.scroll')) e.preventDefault(); }, { passive: false });
    for (const p of this.pads) p.addEventListener('touchstart', (e) => e.preventDefault(), { passive: false });
    for (const n of ['gesturestart', 'gesturechange', 'dblclick']) document.addEventListener(n, (e) => e.preventDefault(), { passive: false });
  }
  down(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;                       // 브라우저 단축키는 그대로 둔다
    const c = e.code, btn = e.target.closest?.('button, a');
    if (btn && (c === 'Space' || c === 'Enter' || c === 'NumpadEnter')) { if (e.repeat) e.preventDefault(); return; }   // 누르기는 버튼이 직접 처리
    if (SCROLL.has(c)) e.preventDefault();
    if (DRIVE[c]) this.keys.add(c);
    if (!e.repeat) this.onKey(c);
  }
  clear() { this.keys.clear(); this.touches.clear(); this.paint(); }
  paint() { const on = new Set(this.touches.values()); for (const p of this.pads) for (const b of p.querySelectorAll('[data-act]')) b.classList.toggle('on', on.has(b.dataset.act)); }
  /** 물리에 넣을 {thr, steer, brake}. steer 는 +가 왼쪽 */
  read() {
    const k = new Set(this.touches.values()); for (const c of this.keys) k.add(DRIVE[c]);
    return { thr: k.has('up') - k.has('down'), steer: k.has('left') - k.has('right'), brake: k.has('brake') };
  }
}
/** 손가락에서 가장 가까운 버튼 */
function pick(buttons, x, y) {
  let best = null, d0 = Infinity;
  for (const b of buttons) { const r = b.getBoundingClientRect(), d = Math.hypot(x - r.left - r.width / 2, y - r.top - r.height / 2) - r.width / 2; if (d < d0) { d0 = d; best = b; } }
  return d0 < 60 ? best.dataset.act : null;
}
