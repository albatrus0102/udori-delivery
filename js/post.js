// 후처리: 얕은 심도 흐림 + 은은한 번짐 + 톤매핑. 품질 0 은 톤매핑만 한다.
// 모든 품질에서 선형 HDR 로 그린 뒤 톤매핑·sRGB 변환을 마지막에 한 번만 한다. 그래서 반투명·빛 더하기가 같은 밝기로 보이고,
// 화질을 바꿔도 재질 셰이더를 다시 만들지 않는다. HDR 렌더 타깃이 없는 기기만 화면에 바로 그린다.
import * as THREE from 'three';

// 블렌더 'AgX - Medium High Contrast' 룩: 로그 공간에서 중간 회색(.606)을 축으로 대비 1.2
const SIG = 'color = agxDefaultContrastApprox( color );';
export function setupTone(renderer) {
  const c = THREE.ShaderChunk;
  if (!c.tonemapping_pars_fragment.includes('agxLook12')) {
    c.tonemapping_pars_fragment = c.tonemapping_pars_fragment.replace(SIG, `/*agxLook12*/ color = clamp( ( color - 0.606 ) * 1.2 + 0.606, 0.0, 1.0 );\n${SIG}`);
  }
  renderer.toneMapping = THREE.AgXToneMapping; renderer.outputColorSpace = THREE.SRGBColorSpace;
}

const VERT = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';
const mat = (uniforms, fragmentShader, extra = {}) => new THREE.ShaderMaterial({
  uniforms, vertexShader: VERT, fragmentShader, depthTest: false, depthWrite: false, toneMapped: false, ...extra });
const U = (v = null) => ({ value: v });

// 반 해상도 색 + 부호 있는 흐림 반지름(-1 앞쪽 ~ +1 뒤쪽)
const PRE = `varying vec2 vUv; uniform sampler2D tColor, tDepth; uniform vec2 px; uniform vec4 cam; // near, far, focus, K/maxR
float coc(float d){ float z = cam.x * cam.y / (cam.y - d * (cam.y - cam.x)); return clamp(cam.w * (z - cam.z) / z, -1.0, 1.0); }
void main(){ vec3 s = vec3(0.0); float w = 0.0, d = 1.0;
  for (int i = 0; i < 4; i++) { vec2 o = vUv + (vec2(float(i & 1), float(i >> 1)) - 0.5) * px;
    vec3 c = min(texture2D(tColor, o).rgb, vec3(24.0)); float k = 1.0 / (1.0 + max(c.r, max(c.g, c.b))); s += c * k; w += k; d = min(d, texture2D(tDepth, o).r); }
  gl_FragColor = vec4(s / w, coc(d)); }`;

// 앞쪽(번져 나옴)과 뒤쪽(자기 반지름만큼)을 한 번에 모아 흐린다. 결과는 알파를 곱한 색
const BLUR = `varying vec2 vUv; uniform sampler2D tPre; uniform vec2 px; uniform float maxR;
void main(){ vec4 c = texture2D(tPre, vUv); float cc = max(c.a, 0.0) * maxR;
  float a0 = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  vec3 fs = c.rgb * 0.02, ns = vec3(0.0); float fw = 0.02, nw = 0.0, na = 0.0;
  for (int i = 0; i < TAPS; i++) { float t = (float(i) + 0.5) / float(TAPS), r = t * maxR, a = a0 + float(i) * 2.3999632;
    vec4 s = texture2D(tPre, vUv + vec2(cos(a), sin(a)) * r * px); float sc = s.a * maxR;
    float f = t * step(0.0, sc + 0.4) * smoothstep(r - 1.0, r + 1.0, min(max(sc, 0.0), cc)); fs += s.rgb * f; fw += f;
    float nr = max(-sc, 0.0), n = t * smoothstep(r - 1.0, r + 1.0, nr) * step(0.5, nr), k = n * 2.0 * maxR * maxR / max(nr * nr, 1.0);
    ns += s.rgb * k; nw += k; }
  na = clamp(nw / float(TAPS), 0.0, 1.0); na = max(na, smoothstep(0.5, 1.5, -c.a * maxR)); if (nw < 1e-4) { ns = c.rgb; nw = 1.0; }
  float fa = smoothstep(0.4, 1.4, cc);
  gl_FragColor = vec4(ns / nw * na + fs / fw * fa * (1.0 - na), 1.0 - (1.0 - na) * (1.0 - fa)); }`;

const DOWN = `varying vec2 vUv; uniform sampler2D tex; uniform vec2 px; uniform float cut;
void main(){ vec3 s = vec3(0.0); for (int i = 0; i < 4; i++) s += texture2D(tex, vUv + (vec2(float(i & 1), float(i >> 1)) * 2.0 - 1.0) * px).rgb; s *= 0.25;
  if (cut > 0.0) { float l = max(s.r, max(s.g, s.b)); s *= smoothstep(cut * 0.6, cut * 1.8, l); s = min(s, vec3(5.0)); }
  gl_FragColor = vec4(s, 1.0); }`;
const UP = `varying vec2 vUv; uniform sampler2D tex; uniform vec2 px; uniform float gain;
void main(){ vec3 s = texture2D(tex, vUv).rgb * 4.0;
  s += (texture2D(tex, vUv + vec2(px.x, 0.0)).rgb + texture2D(tex, vUv - vec2(px.x, 0.0)).rgb + texture2D(tex, vUv + vec2(0.0, px.y)).rgb + texture2D(tex, vUv - vec2(0.0, px.y)).rgb) * 2.0;
  s += texture2D(tex, vUv + px).rgb + texture2D(tex, vUv - px).rgb + texture2D(tex, vUv + vec2(px.x, -px.y)).rgb + texture2D(tex, vUv + vec2(-px.x, px.y)).rgb;
  gl_FragColor = vec4(s / 16.0 * gain, 1.0); }`;

const FINAL = `varying vec2 vUv; uniform sampler2D tColor, tDof, tBloom; uniform vec2 px; uniform float bloom;
void main(){ vec3 c = texture2D(tColor, vUv).rgb;
#ifndef PLAIN
  vec4 d = vec4(0.0); for (int i = 0; i < 4; i++) d += texture2D(tDof, vUv + (vec2(float(i & 1), float(i >> 1)) * 1.6 - 0.8) * px); d *= 0.25;
  c = c * (1.0 - d.a) + d.rgb + texture2D(tBloom, vUv).rgb * bloom;
#endif
  gl_FragColor = vec4(c, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  gl_FragColor.rgb += (fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5) / 255.0; }`;

export class Post {
  constructor(renderer, phone) {
    this.r = renderer; this.phone = phone; this.q = 0; this.rt = null; this.w = this.h = 0;
    this.ok = renderer.extensions.has('EXT_color_buffer_float') || renderer.extensions.has('EXT_color_buffer_half_float');
    this.cam2 = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const g = new THREE.BufferGeometry();                                 // 화면을 덮는 삼각형 하나
    g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
    this.quad = new THREE.Mesh(g); this.quad.frustumCulled = false; this.scene2 = new THREE.Scene(); this.scene2.add(this.quad);
    this.pre = mat({ tColor: U(), tDepth: U(), px: U(new THREE.Vector2()), cam: U(new THREE.Vector4()) }, PRE);
    this.blur = [20, 34].map((n) => mat({ tPre: U(), px: U(new THREE.Vector2()), maxR: U(1) }, BLUR, { defines: { TAPS: n } }));
    this.down = mat({ tex: U(), px: U(new THREE.Vector2()), cut: U(0) }, DOWN);
    this.up = mat({ tex: U(), px: U(new THREE.Vector2()), gain: U(1) }, UP, { blending: THREE.AdditiveBlending });
    this.fin = mat({ tColor: U(), tDof: U(), tBloom: U(), px: U(new THREE.Vector2()), bloom: U(.06) }, FINAL, { toneMapped: true });
    this.plain = mat({ tColor: U() }, FINAL, { toneMapped: true, defines: { PLAIN: 1 } });
  }
  setQuality(q) { if (q !== this.q) { this.q = q; this.free(); } }
  get active() { return this.ok; }
  free() {
    if (!this.rt) return;
    for (const t of [this.rt, this.half, this.dof, ...(this.mips || [])]) t?.dispose();
    this.rt.depthTexture?.dispose(); this.rt = this.half = this.dof = this.mips = null;
  }
  alloc(w, h) {
    if (this.rt && w === this.w && h === this.h) return;
    this.free(); this.w = w; this.h = h;
    const make = (d, o) => new THREE.WebGLRenderTarget(Math.max(1, Math.ceil(w / d)), Math.max(1, Math.ceil(h / d)),
      { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, ...o });
    this.rt = make(1, { depthBuffer: true, samples: this.q > 1 || (this.phone && this.q < 1) ? 4 : 2, ...(this.q ? { depthTexture: new THREE.DepthTexture(w, h, THREE.UnsignedIntType) } : {}) });
    if (!this.q) return;
    this.half = make(2); this.dof = make(2); this.mips = [4, 8, 16, 32].map((d) => make(d));
  }
  pass(m, target) { this.quad.material = m; this.r.setRenderTarget(target); this.r.render(this.scene2, this.cam2); }

  /** focus: {dist, fstop, lens(mm)} — 센서 36mm 기준 */
  render(scene, camera, focus) {
    const r = this.r;
    if (!this.active) { r.setRenderTarget(null); r.render(scene, camera); return; }
    const s = r.getDrawingBufferSize(this._s ||= new THREE.Vector2()); this.alloc(s.x, s.y);
    r.setRenderTarget(this.rt); r.render(scene, camera);
    const ac = r.autoClear, sh = r.shadowMap.autoUpdate; r.autoClear = false; r.shadowMap.autoUpdate = false;
    if (!this.q) { this.plain.uniforms.tColor.value = this.rt.texture; this.pass(this.plain, null); r.autoClear = ac; r.shadowMap.autoUpdate = sh; return; }
    const hw = this.half.width, hh = this.half.height, big = Math.max(hw, hh), maxR = big * .022, f = focus.lens / 1000;
    const K = .5 * (f / focus.fstop) * f / (focus.dist - f) / .036 * big;
    let u = this.pre.uniforms; u.tColor.value = this.rt.texture; u.tDepth.value = this.rt.depthTexture; u.px.value.set(1 / s.x, 1 / s.y);
    u.cam.value.set(camera.near, camera.far, focus.dist, K / maxR); this.pass(this.pre, this.half);
    const b = this.blur[this.q > 1 ? 1 : 0]; u = b.uniforms; u.tPre.value = this.half.texture; u.px.value.set(1 / hw, 1 / hh); u.maxR.value = maxR; this.pass(b, this.dof);
    u = this.down.uniforms; let src = this.half;
    this.mips.forEach((m, i) => { u.tex.value = src.texture; u.px.value.set(.5 / src.width, .5 / src.height); u.cut.value = i ? 0 : 1.1; this.pass(this.down, m); src = m; });
    u = this.up.uniforms;
    for (let i = this.mips.length - 1; i > 0; i--) { const m = this.mips[i]; u.tex.value = m.texture; u.px.value.set(1 / m.width, 1 / m.height); u.gain.value = .8; this.pass(this.up, this.mips[i - 1]); }
    u = this.fin.uniforms; u.tColor.value = this.rt.texture; u.tDof.value = this.dof.texture; u.tBloom.value = this.mips[0].texture; u.px.value.set(1 / hw, 1 / hh);
    this.pass(this.fin, null); r.autoClear = ac; r.shadowMap.autoUpdate = sh;
  }
}
