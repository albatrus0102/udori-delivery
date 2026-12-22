// 화질 자동 조절. 단계 = [장면 품질 0~2, 해상도 배율]. 느리면 내리고, 여유가 이어지면 올린다.
const STEPS = [[0, .55], [0, .75], [0, 1], [1, .72], [1, 1], [2, 1]], MANUAL = [2, 4, 5];
export const NAMES = ['가볍게', '보통', '곱게'];

export class Quality {
  constructor(phone, apply) {
    this.apply = apply; this.auto = true; this.phone = phone; this.top = phone ? 4 : STEPS.length - 1; this.cap = this.top; this.lv = -1; this.up = -1; this.set(phone ? 1 : 3);
  }
  set(lv) { this.t = this.sum = 0; this.n = this.fast = 0; if (lv === this.lv) return; this.lv = lv; this.apply(...STEPS[lv]); }
  /** 멈췄다 돌아왔을 때 측정을 새로 시작 */
  rest() { this.t = this.sum = 0; this.n = this.fast = 0; }
  manual(k) { this.auto = false; this.set(MANUAL[k]); }
  automatic() { this.auto = true; this.locked = false; this.lastMs = 0; this.cap = this.top; this.set(this.lv); }
  /** dt: 실제 프레임 간격(초) */
  tick(dt, driving) {
    this.t += dt; if (!this.auto || this.t < 1.2 || dt > 3) return;         // 단계 변경 직후의 셰이더 준비 시간은 뺀다
    this.sum += dt; this.n++; if (this.sum < 1.5 || this.n < 3) return;
    const ms = this.sum / this.n * 1000; this.sum = this.n = 0;
    if (ms > 27 && this.lv > 0) {
      // 30fps 로 고정된 기기(절전 모드)에서는 내려도 빨라지지 않으므로 한 번 확인하고 되돌린다
      if (ms > 31.5 && ms < 36 && this.lastMs && Math.abs(ms - this.lastMs) < 1.5) { if (!this.locked) { this.locked = true; this.set(this.lv + 1); } return; }
      if (this.lv <= this.up) this.cap = this.lv - 1;                      // 올렸다가 느려진 단계는 다시 쓰지 않는다
      this.lastMs = ms; this.set(Math.max(0, this.lv - (ms > 90 ? 2 : 1))); if (driving) this.cap = Math.min(this.cap, this.lv);
    } else if (ms < 20.5 && this.lv < this.cap && !(driving && STEPS[this.lv + 1][0] !== STEPS[this.lv][0])) {
      if (++this.fast >= 3) { this.up = this.lv + 1; this.set(this.up); }
    } else this.fast = 0;
  }
}
