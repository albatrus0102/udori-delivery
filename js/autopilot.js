// 시험용 자동 운전(?auto=1): 길을 따라가며 길 위 장애물을 반대쪽으로 비켜 간다
export class Autopilot {
  constructor(track) { this.track = track; this.list = track.obstacles.filter((o) => Math.abs(o.lat) < 2.2); }
  read(sim) {
    const o = this.list.find((q) => q.s > sim.s - 1.2 && q.s < sim.s + 9), p = this.track.at(sim.s + 3.6, o ? -Math.sign(o.lat) * .75 : 0);
    let e = Math.atan2(-(p.x - sim.x), p.y - sim.y) - sim.yaw; e = Math.atan2(Math.sin(e), Math.cos(e));
    return { thr: 1, steer: Math.max(-1, Math.min(1, e * 2.6)), brake: false };
  }
}
