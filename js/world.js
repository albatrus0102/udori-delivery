// 숲 환경: 지형·흙길·웅덩이·식생·오두막·하늘·안개·햇살·그림자
// root 의 자식은 모두 블렌더 좌표(Z 위). 셰이더 안에서 vBl = 블렌더 월드 좌표.
import * as THREE from 'three';
import { vnoise } from './track.js';

const CHUNK = 20;                                         // 청크 길이(Y)
export const SUN = new THREE.Vector3(-0.66, 0.52, 0.54).normalize();   // 태양을 향하는 방향(블렌더 좌표)
const lin = h => new THREE.Color(h).toArray();            // '#rrggbb' -> 선형 rgb
const FOG = lin('#93b3aa'), WARM = lin('#ffdc9c');
const g3 = c => `vec3(${c.map(v => v.toFixed(5)).join(',')})`;
const hex3 = h => g3(lin(h));
const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const tick = () => new Promise(r => setTimeout(r, 0));

// ------------------------------------------------------------------ 모델 파일
let modelsPromise = null;
export function loadModels(base = new URL('../assets/', import.meta.url).href) {
  if (!modelsPromise) modelsPromise = (async () => {
    const get = async n => { const r = await fetch(base + n); if (!r.ok) throw new Error(`${n} 불러오기 실패 (${r.status})`); return r; };
    const [meta, raw] = await Promise.all([get('models.json').then(r => r.json()), get('models.bin').then(r => r.arrayBuffer())]);
    let buf = raw; const b = new Uint8Array(raw);
    if (b[0] === 0x1f && b[1] === 0x8b) buf = await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    const T = { float32: Float32Array, uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, uint32: Uint32Array };
    return { meta, arr: ref => new T[ref[2]](buf, ref[0], ref[1]) };
  })();
  return modelsPromise;
}

// ------------------------------------------------------------------ 공용 셰이더: 안개(태양 쪽 금빛), 그림자 가장자리 풀기
// 안개는 톤매핑 앞(선형 공간)에서 섞는다. scene.fog(FogExp2)를 쓰는 모든 내장 재질에 함께 적용된다.
const SUN3 = g3([SUN.x, SUN.z, -SUN.y]);                  // three 월드 좌표
let fogInstalled = false;
export function installFog() {
  if (fogInstalled) return; fogInstalled = true;
  const c = THREE.ShaderChunk;
  c.fog_pars_vertex = '#ifdef USE_FOG\n varying float vFogDepth; varying vec3 vFogDir;\n#endif';
  c.fog_vertex = '#ifdef USE_FOG\n vFogDir = mvPosition.xyz * mat3( viewMatrix ); vFogDepth = length( mvPosition.xyz );\n#endif';
  c.fog_pars_fragment = `#ifdef USE_FOG
  uniform vec3 fogColor; varying float vFogDepth; varying vec3 vFogDir;
  #ifdef FOG_EXP2
    uniform float fogDensity;
  #else
    uniform float fogNear; uniform float fogFar;
  #endif
  vec3 udFogMix( vec3 c ) {
    float g = pow( max( dot( normalize( vFogDir ), ${SUN3} ), 0.0 ), 2.5 );
    vec3 fc = mix( fogColor, ${g3(WARM)}, g * 0.85 ) * ( 1.0 + g * 0.9 );
    #ifdef FOG_EXP2
      float f = ( 1.0 - exp( - max( vFogDepth - 3.0, 0.0 ) * fogDensity ) ) * 0.9;
    #else
      float f = smoothstep( fogNear, fogFar, vFogDepth );
    #endif
    return mix( c, fc, f );
  }
#endif`;
  c.fog_fragment = '';
  c.tonemapping_fragment = '#ifdef USE_FOG\n gl_FragColor.rgb = udFogMix( gl_FragColor.rgb );\n#endif\n' + c.tonemapping_fragment;
}

const LIGHTS_BEGIN = () => THREE.ShaderChunk.lights_fragment_begin.replace(
  /getShadow\( directionalShadowMap\[ i \],([^;]*?)vDirectionalShadowCoord\[ i \] \)/,
  'udShadow( getShadow( directionalShadowMap[ i ],$1vDirectionalShadowCoord[ i ] ), vDirectionalShadowCoord[ i ] )');

const VPARS = 'varying vec3 vBl;\n';
const VMAIN = 'vec4 udW = modelMatrix * vec4( transformed, 1.0 ); vBl = vec3( udW.x, - udW.z, udW.y );\n';
const FPARS = `varying vec3 vBl; uniform sampler2D uNoise; uniform sampler2D uPeb; uniform sampler2D uGrad; uniform sampler2D uGradW; uniform sampler2D uMask; uniform vec4 uMaskRect; uniform float uTime;
float udFar = 1.0; float udSunVis = 1.0;
// 그림자 맵 밖은 미리 구운 먼 그늘로 부드럽게 넘어간다
float udShadow( float s, vec4 c ) { vec2 e = abs( c.xy / c.w - 0.5 ) * 2.0; float f = smoothstep( 0.72, 0.98, max( e.x, e.y ) ); udSunVis = mix( s, udFar, f ); return udSunVis; }
// 수평면에 가까운 면의 법선을 높이 기울기 g(블렌더 x,y 방향)로 기울인다
vec3 udBump( vec3 n, vec2 g ) { return normalize( n - g.x * viewMatrix[ 0 ].xyz + g.y * viewMatrix[ 2 ].xyz ); }
float udSpec( vec3 n, float sh ) { vec3 l = directionalLights[ 0 ].direction; vec3 hv = normalize( l + normalize( vViewPosition ) );
  return pow( max( dot( n, hv ), 0.0 ), sh ) * ( sh + 8.0 ) * 0.04 * max( dot( n, l ), 0.0 ); }   // 정규화한 블린 하이라이트(프레넬은 부르는 쪽에서 곱한다)
`;

// 공용 유니폼(모든 재질이 같은 객체를 본다)
export const U = { uNoise: { value: null }, uPeb: { value: null }, uGrad: { value: null }, uGradW: { value: null }, uMask: { value: null }, uMaskRect: { value: new THREE.Vector4(0, 0, 1, 1) }, uTime: { value: 0 } };

/** Lambert/Standard 재질에 조각 코드를 끼운다. parts: vpars, vmain, fpars, fcolor, fnormal, flights, vnormal */
export function patchMaterial(mat, key, parts = {}, uniforms = {}) {
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, U, uniforms);
    let v = sh.vertexShader.replace('#include <common>', '#include <common>\n' + VPARS + (parts.vpars || ''))
      .replace('#include <fog_vertex>', '#include <fog_vertex>\n' + VMAIN + (parts.vmain || ''));
    if (parts.vnormal) v = v.replace('#include <beginnormal_vertex>', parts.vnormal);
    sh.vertexShader = v;
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\n' + (parts.fpre || ''))
      .replace('#include <shadowmap_pars_fragment>', '#include <shadowmap_pars_fragment>\n' + FPARS + (parts.fpars || ''))
      .replace('#include <color_fragment>', '#include <color_fragment>\n' + (parts.fcolor || ''))
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n' + (parts.fnormal || ''))
      .replace('#include <lights_fragment_begin>', LIGHTS_BEGIN())
      .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\n' + (parts.flights || ''));
  };
  mat.customProgramCacheKey = () => key;
  return mat;
}

// ------------------------------------------------------------------ 노이즈 텍스처
function makeTextures() {
  const N = 256, hash = (x, y, s) => { let n = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(s, 144269)) & 0x7fffffff; n = Math.imul(n ^ (n >> 13), 1274126177) & 0x7fffffff; return ((n ^ (n >> 16)) & 0xffff) / 65535; };
  const val = (u, v, per, s) => {                         // 주기 per 인 값 노이즈
    const x = u * per, y = v * per, ix = Math.floor(x), iy = Math.floor(y); let fx = x - ix, fy = y - iy; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
    const h = (a, b) => hash(((a % per) + per) % per, ((b % per) + per) % per, s);
    return (h(ix, iy) * (1 - fx) + h(ix + 1, iy) * fx) * (1 - fy) + (h(ix, iy + 1) * (1 - fx) + h(ix + 1, iy + 1) * fx) * fy;
  };
  const fb = (u, v, per, oct, s) => { let t = 0, a = .5, tot = 0; for (let o = 0; o < oct; o++) { t += a * val(u, v, per << o, s + o * 17); tot += a; a *= .55; } return t / tot; };
  const nd = new Uint8Array(N * N * 4), pd = new Uint8Array(N * N * 4), C = 16;
  const f2 = new Float32Array(N * N), fp = new Float32Array(N * N), fr = new Float32Array(N * N);
  const px = [], py = [];
  for (let j = 0; j < C; j++) for (let i = 0; i < C; i++) { px.push(i + .15 + .7 * hash(i, j, 91)); py.push(j + .15 + .7 * hash(i, j, 92)); }
  for (let y = 0, k = 0, e = 0; y < N; y++) for (let x = 0; x < N; x++, k += 4, e++) {
    const u = x / N, v = y / N;
    fr[e] = fb(u, v, 16, 3, 3); f2[e] = fb(u, v, 32, 2, 7);
    nd[k] = fr[e] * 255; nd[k + 1] = f2[e] * 255; nd[k + 2] = val(u, v, 64, 11) * 255; nd[k + 3] = fb(u, v, 16, 3, 23) * 255;
    const cx = u * C, cy = v * C, ci = Math.floor(cx), cj = Math.floor(cy); let best = 9, bi = 0;
    for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
      const qi = (ci + di + C) % C, qj = (cj + dj + C) % C, q = qj * C + qi;
      const dx = px[q] + (ci + di - qi) - cx, dy = py[q] + (cj + dj - qj) - cy, d = dx * dx * 1.0 + dy * dy * (0.6 + 0.8 * hash(qi, qj, 95));
      if (d < best) { best = d; bi = q; }
    }
    const dist = Math.sqrt(best), on = hash(bi, 1, 93) > .66 ? 1 : 0;
    pd[k] = Math.min(255, dist * 255); pd[k + 1] = on * 255; pd[k + 2] = hash(bi, 2, 94) * 255; pd[k + 3] = 255;
    fp[e] = on * (1 - sstep(.06, .2, dist));
  }
  // 높이의 기울기(uv 단위)를 반정밀 실수 텍스처로: RG = 잔 요철, BA = 조약돌 / 물결
  const grad = (A, B) => { const o = new Uint16Array(N * N * 4), h = THREE.DataUtils.toHalfFloat, w = (x, y) => ((y + N) % N) * N + (x + N) % N;
    for (let y = 0, k = 0; y < N; y++) for (let x = 0; x < N; x++, k += 4) {
      o[k] = h((A[w(x + 1, y)] - A[w(x - 1, y)]) * N / 2); o[k + 1] = h((A[w(x, y + 1)] - A[w(x, y - 1)]) * N / 2);
      o[k + 2] = h((B[w(x + 1, y)] - B[w(x - 1, y)]) * N / 2); o[k + 3] = h((B[w(x, y + 1)] - B[w(x, y - 1)]) * N / 2); }
    const t = new THREE.DataTexture(o, N, N, THREE.RGBAFormat, THREE.HalfFloatType); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true; return t; };
  const mk = d => { const t = new THREE.DataTexture(d, N, N, THREE.RGBAFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 4; t.needsUpdate = true; return t; };
  return [mk(nd), mk(pd), grad(f2, fp), grad(fr, fr)];
}

// 먼 그늘: 나무·바위·버섯 그림자를 위에서 본 지도에 그린다(그림자 맵이 닿지 않는 곳에 쓴다)
function makeMask(track) {
  const S = 5, W = Math.round((track.X1 - track.X0) * S), Hh = Math.round((track.Y1 - track.Y0) * S);
  const cv = document.createElement('canvas'); cv.width = W; cv.height = Hh; const c = cv.getContext('2d', { willReadFrequently: true });
  c.fillStyle = '#fff'; c.fillRect(0, 0, W, Hh); c.lineCap = 'round';
  const k = Math.hypot(SUN.x, SUN.y), dx = -SUN.x / k, dy = -SUN.y / k, len = k / SUN.z;
  const X = x => (x - track.X0) * S, Y = y => (y - track.Y0) * S;
  for (const o of track.obstacles) {
    const L = o.h * len, x1 = o.x + dx * L, y1 = o.y + dy * L;
    if (o.kind === 'trunk') {
      const gr = c.createLinearGradient(X(o.x), Y(o.y), X(x1), Y(y1)); gr.addColorStop(0, 'rgba(0,0,0,.8)'); gr.addColorStop(.5, 'rgba(0,0,0,.6)'); gr.addColorStop(1, 'rgba(0,0,0,.25)');
      c.strokeStyle = gr; c.lineWidth = o.r * 1.5 * S; c.beginPath(); c.moveTo(X(o.x), Y(o.y)); c.lineTo(X(x1), Y(y1)); c.stroke();
    } else if (o.kind === 'rock') {
      c.strokeStyle = 'rgba(0,0,0,.7)'; c.lineWidth = o.r * 1.6 * S; c.beginPath(); c.moveTo(X(o.x), Y(o.y)); c.lineTo(X(o.x + dx * L * .6), Y(o.y + dy * L * .6)); c.stroke();
    } else {
      c.strokeStyle = 'rgba(0,0,0,.6)'; c.lineWidth = o.r * 1.2 * S; c.beginPath(); c.moveTo(X(o.x), Y(o.y)); c.lineTo(X(x1), Y(y1)); c.stroke();
      c.fillStyle = 'rgba(0,0,0,.7)'; c.beginPath(); c.arc(X(x1), Y(y1), Math.min(o.r * 2.7, o.r + .42) * S, 0, 7); c.fill();
    }
  }
  const src = c.getImageData(0, 0, W, Hh).data, a = new Float32Array(W * Hh), b = new Float32Array(W * Hh), out = new Uint8Array(W * Hh);
  for (let i = 0; i < W * Hh; i++) a[i] = src[i * 4];
  const R = 2;                                             // 상자 흐림 두 번
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < Hh; y++) for (let x = 0; x < W; x++) { let s = 0; for (let d = -R; d <= R; d++) s += a[y * W + clamp(x + d, 0, W - 1)]; b[y * W + x] = s / (2 * R + 1); }
    for (let y = 0; y < Hh; y++) for (let x = 0; x < W; x++) { let s = 0; for (let d = -R; d <= R; d++) s += b[clamp(y + d, 0, Hh - 1) * W + x]; a[y * W + x] = s / (2 * R + 1); }
  }
  for (let i = 0; i < W * Hh; i++) out[i] = a[i];
  const t = new THREE.DataTexture(out, W, Hh, THREE.RedFormat); t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
  const sample = (x, y) => out[clamp(Math.round(Y(y)), 0, Hh - 1) * W + clamp(Math.round(X(x)), 0, W - 1)];
  return { tex: t, sample };
}

// ------------------------------------------------------------------ 재질
function groundMaterial() {
  const m = new THREE.MeshLambertMaterial({ color: 0xffffff });
  return patchMaterial(m, 'ud-ground', {
    vpars: 'attribute vec4 col; attribute vec3 fm; varying vec3 vCol; varying vec3 vFm;\n',
    vmain: 'vCol = col.rgb * col.rgb; vFm = fm;\n',
    fpars: 'varying vec3 vCol; varying vec3 vFm; float udWet = 0.0; vec2 udG = vec2( 0.0 );\n',
    fcolor: `{
      vec2 wp = vBl.xy; float n1 = texture2D( uNoise, wp * 0.05625 ).r; float n2 = texture2D( uNoise, wp * 0.225 ).g; vec4 pb = texture2D( uPeb, wp * 0.225 ); vec4 gd = texture2D( uGrad, wp * 0.225 );
      float D = vFm.x, alat = abs( vFm.y );
      float road = 1.0 - smoothstep( 1.45, 2.2, D + ( n1 - 0.5 ) * 1.7 );
      float rut = 1.0 - smoothstep( 0.12, 0.42, abs( alat - 0.62 ) );
      float mid = ( 1.0 - smoothstep( 0.08, 0.42, alat ) ) * smoothstep( 0.44, 0.6, n1 );
      float wetm = max( smoothstep( 0.05, 0.7, vFm.z ), smoothstep( 0.6, 0.78, n1 ) * 0.75 ); wetm = max( wetm, rut * 0.45 );
      vec3 dirt = mix( ${hex3('#7a5c3e')}, ${hex3('#a58660')}, smoothstep( 0.36, 0.64, n2 ) );
      dirt = mix( dirt, ${hex3('#3a2a1c')}, wetm ); dirt = mix( dirt, ${hex3('#5d7a2c')}, mid * 0.8 );
      float peb = ( 1.0 - smoothstep( 0.06, 0.2, pb.r ) ) * step( 0.5, pb.g );
      dirt = mix( dirt, mix( ${hex3('#6f6a62')}, ${hex3('#b3aa9a')}, pb.b ), peb );
      vec3 c = mix( vCol, dirt, road ); c *= mix( vec3( 1.0 ), vec3( 0.02, 0.018, 0.012 ), smoothstep( 0.4, 0.7, n2 ) * 0.35 );
      diffuseColor.rgb = c; udWet = wetm * road; udG = ( gd.xy * 0.5 + gd.zw * ( road * 0.9 ) ) * ( 0.225 * 0.05 );
      udFar = texture2D( uMask, ( wp - uMaskRect.xy ) * uMaskRect.zw ).r;
    }`,
    fnormal: 'normal = udBump( normal, udG );\n',
    flights: `{ float sp = udSpec( normal, mix( 24.0, 260.0, udWet ) ) * ( 0.03 + udWet * 0.14 );
      float fr = pow( 1.0 - max( dot( normal, normalize( vViewPosition ) ), 0.0 ), 4.0 );
      reflectedLight.directDiffuse += directionalLights[ 0 ].color * udSunVis * sp;
      reflectedLight.indirectDiffuse += ${g3(FOG)} * ( fr * smoothstep( 0.45, 1.0, udWet ) * 0.6 ); }`,
  });
}

// 식생·장애물·오두막 공용. nm = (법선 xyz, 재질 번호/127), col = (제곱근 색, 먼 그늘)
// 재질 번호: 0 나무껍질 1 바위 2 무광 3 유광 4 잎 5 발광
function propsMaterial(side, key) {
  const m = new THREE.MeshLambertMaterial({ color: 0xffffff, side });
  return patchMaterial(m, 'ud-props-' + key, {
    vpars: 'attribute vec4 col; attribute vec4 nm; varying vec4 vCol; varying float vMat;\n',
    vmain: 'vCol = vec4( col.rgb * col.rgb, col.a ); vMat = nm.w * 127.0;\n',
    fpars: 'varying vec4 vCol; varying float vMat; float udLeaf = 0.0; float udGloss = 0.0; float udGlow = 0.0;\n',
    fcolor: `{
      vec3 c = vCol.rgb; udFar = vCol.a;
      if ( vMat < 1.5 ) {
        vec2 uv = vMat < 0.5 ? vec2( ( vBl.x + vBl.y ) * 0.31, vBl.z * 0.028 ) : vec2( vBl.x + vBl.z * 0.7, vBl.y + vBl.z * 0.5 ) * 0.1375;
        float n = texture2D( uNoise, uv ).r; c *= mix( 0.45, 1.3, smoothstep( 0.3, 0.7, n ) );
      }
      udGloss = step( 2.5, vMat ) * step( vMat, 3.5 ); udLeaf = step( 3.5, vMat ) * step( vMat, 4.5 ); udGlow = step( 4.5, vMat );
      diffuseColor.rgb = c * ( 1.0 - udGlow ); totalEmissiveRadiance += c * udGlow * 11.0;
    }`,
    flights: `{ vec3 sunc = directionalLights[ 0 ].color * udSunVis;
      if ( udLeaf > 0.5 ) { // 역광에 비치는 잎
        float back = max( dot( - normal, directionalLights[ 0 ].direction ), 0.0 );
        reflectedLight.directDiffuse = reflectedLight.directDiffuse * 0.66 + sunc * back * 0.34 * RECIPROCAL_PI * diffuseColor.rgb * vec3( 1.4, 1.32, 0.85 );
      }
      reflectedLight.directDiffuse += sunc * udSpec( normal, 70.0 ) * udGloss * 0.08; }`,
  });
}

function waterMaterial(hits) {
  const m = new THREE.MeshLambertMaterial({ color: 0xffffff, transparent: true, depthWrite: false });
  return patchMaterial(m, 'ud-water', {
    vpars: 'attribute float dep; varying float vDep;\n', vmain: 'vDep = dep;\n',
    fpars: `varying float vDep; uniform vec4 uHits[ 6 ]; float udA = 1.0; vec2 udG = vec2( 0.0 );\n`,
    fcolor: `{
      vec2 wp = vBl.xy; float t = uTime * 0.45;
      udG = ( texture2D( uGradW, wp * 0.2 + vec2( t * 0.11, t * 0.07 ) ).xy * 0.2 + texture2D( uGradW, wp * 0.31 - vec2( t * 0.09, - t * 0.05 ) ).yx * 0.31 ) * 0.011;
      for ( int i = 0; i < 6; i ++ ) { vec4 h = uHits[ i ]; float age = uTime - h.z; vec2 dv = wp - h.xy; float d = length( dv ) + 1e-4;
        udG += dv / d * ( h.w * 0.22 * cos( ( d - age * 1.5 ) * 13.0 ) * exp( - age * 1.8 ) * smoothstep( age * 1.5 + 0.35, age * 1.5, d ) * step( 0.0, age ) ); }
      diffuseColor.rgb = mix( ${hex3('#4a3a26')}, ${hex3('#18302b')}, smoothstep( 0.1, 0.95, vDep ) );
      float en = texture2D( uNoise, wp * 0.3 ).g;
      udA = smoothstep( 0.06, 0.2, vDep + ( en - 0.5 ) * 0.5 );
      udFar = texture2D( uMask, ( wp - uMaskRect.xy ) * uMaskRect.zw ).r;
    }`,
    fnormal: 'normal = udBump( normal, udG );\n',
    flights: `{
      vec3 nb = normalize( ( vec4( normal, 0.0 ) * viewMatrix ).xyz ); nb = vec3( nb.x, - nb.z, nb.y );      // 블렌더 좌표 법선
      vec3 cb = vec3( cameraPosition.x, - cameraPosition.z, cameraPosition.y ); vec3 inc = normalize( cb - vBl );
      float az = atan( inc.y, inc.x ) + nb.x * 1.4;
      float trunk = smoothstep( 0.44, 0.58, texture2D( uNoise, vec2( az * 0.159155, 0.37 ) ).b );
      vec3 rv = reflect( - inc, nb ); float glow = pow( max( dot( rv, ${g3([SUN.x, SUN.y, SUN.z])} ), 0.0 ), 3.0 );
      vec3 sky = mix( ${g3(FOG.map((v, i) => v * [.5, .6, .62][i]))}, ${g3(WARM.map(v => v * .75))}, glow * 0.7 );
      vec3 refl = mix( sky, ${hex3('#16201a')}, trunk * 0.88 );
      float c0 = max( dot( inc, nb ), 0.0 ); float fres = 0.02 + 0.98 * pow( 1.0 - c0, 5.0 );
      float fr = clamp( 0.12 + ( fres - 0.03 ) / 0.57 * 0.68, 0.12, 0.8 ) * mix( 0.45, 1.0, clamp( vDep * 2.0, 0.0, 1.0 ) );
      vec3 lit = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + directionalLights[ 0 ].color * udSunVis * udSpec( normal, 500.0 ) * 0.12;
      reflectedLight.directDiffuse = mix( lit, refl, fr ); reflectedLight.indirectDiffuse = vec3( 0.0 ); diffuseColor.a = udA;
    }`,
  }, { uHits: { value: hits } });
}

// 가산 혼합(빛줄기·빛 번짐). 카메라 가까이에서는 옅어진다
export function addMaterial(strength, fade = true) {
  return new THREE.ShaderMaterial({
    uniforms: { uStrength: strength }, transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, fog: false,
    vertexShader: 'attribute vec4 col; varying vec4 vCol; varying float vDist; void main(){ vCol = vec4( col.rgb * col.rgb, col.a ); vec4 mv = modelViewMatrix * vec4( position, 1.0 ); vDist = length( mv.xyz ); gl_Position = projectionMatrix * mv; }',
    fragmentShader: `varying vec4 vCol; varying float vDist; uniform float uStrength;
      void main(){ gl_FragColor = vec4( vCol.rgb * vCol.a * uStrength * ${fade ? 'smoothstep( 2.0, 9.0, vDist )' : '1.0'}, 1.0 );
      #ifdef TONE_MAPPING
        gl_FragColor.rgb *= 0.55;   // 톤매핑된 화면에 직접 더할 때의 근사
      #endif
      }`,
  });
}

function skyMaterial() {
  return new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, depthTest: false, fog: false,
    vertexShader: 'varying vec3 vDir; void main(){ vDir = position; vec4 p = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); gl_Position = p.xyww; }',
    fragmentShader: `varying vec3 vDir;
      void main(){ vec3 d = normalize( vDir ); float g = max( dot( d, ${g3([SUN.x, SUN.y, SUN.z])} ), 0.0 ); float glow = pow( g, 2.5 ), core = pow( g, 40.0 );
        vec3 c = mix( ${g3(FOG)}, ${g3(WARM)}, glow * 0.85 ); c = mix( c, ${hex3('#3f4a3c')}, smoothstep( - 0.05, - 0.5, d.z ) );
        gl_FragColor = vec4( c * ( 1.0 + glow * 0.9 + core * 2.5 ), 1.0 );
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      }`,
  });
}

// ------------------------------------------------------------------ 지오메트리 도우미
function computeNormals(pos, idx, nv) {
  const n = new Float32Array(nv * 3);
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2], vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    n[a] += x; n[a + 1] += y; n[a + 2] += z; n[b] += x; n[b + 1] += y; n[b + 2] += z; n[c] += x; n[c + 1] += y; n[c + 2] += z;
  }
  for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i], n[i + 1], n[i + 2]); if (l < 1e-9) { n[i] = n[i + 1] = 0; n[i + 2] = 1; } else { n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; } }
  return n;
}

function propGeometry(pos, col, nm, idx) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('col', new THREE.BufferAttribute(col, 4, true));
  const na = new THREE.BufferAttribute(nm, 4, true); g.setAttribute('normal', na); g.setAttribute('nm', na);   // 같은 버퍼: xyz 법선, w 재질 번호
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeBoundingSphere(); g.computeBoundingBox();
  return g;
}

// 템플릿 준비: 법선 계산, 닫힌 덩어리는 바깥이 앞면이 되게
function prepTemplates(models) {
  const SOLID = { trunk: 1, rock: 1, mush: 1, lump: 1, shroomlet: 1 };
  return models.meta.templates.map(t => {
    const pos = models.arr(t.pos), col = models.arr(t.col); let idx = models.arr(t.idx);
    if (SOLID[t.kind]) {
      let cx = 0, cy = 0, cz = 0; for (let i = 0; i < pos.length; i += 3) { cx += pos[i]; cy += pos[i + 1]; cz += pos[i + 2]; } cx /= t.nv; cy /= t.nv; cz /= t.nv;
      let vol = 0;
      for (let i = 0; i < idx.length; i += 3) {
        const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
        const ax = pos[a] - cx, ay = pos[a + 1] - cy, az = pos[a + 2] - cz, bx = pos[b] - cx, by = pos[b + 1] - cy, bz = pos[b + 2] - cz, ex = pos[c] - cx, ey = pos[c + 1] - cy, ez = pos[c + 2] - cz;
        vol += ax * (by * ez - bz * ey) + ay * (bz * ex - bx * ez) + az * (bx * ey - by * ex);
      }
      if (vol < 0) { idx = idx.slice(); for (let i = 0; i < idx.length; i += 3) { const s = idx[i + 1]; idx[i + 1] = idx[i + 2]; idx[i + 2] = s; } }
    }
    return { ...t, pos, col, idx, nrm: computeNormals(pos, idx, t.nv) };
  });
}

// 배치 목록을 한 메시로 굽는다. list: 배치 번호들(그리는 순서), useLo: 낮은 품질 원형 사용
function bake(T, inst, list, useLo, shade) {
  let nv = 0, ni = 0; const F = inst.f, tm = inst.tmpl, tint = inst.tint;
  const pick = k => { const t = T[tm[k]]; return useLo && t.lo !== undefined && t.kind !== 'rock' ? T[t.lo] : t; };
  for (const k of list) { const t = pick(k); nv += t.nv; ni += t.idx.length; }
  const pos = new Float32Array(nv * 3), col = new Uint8Array(nv * 4), nm = new Int8Array(nv * 4), idx = nv > 65535 ? new Uint32Array(ni) : new Uint16Array(ni);
  const cum = new Uint32Array(list.length); let v = 0, q = 0, li = 0;
  for (const k of list) {
    const t = pick(k), o = k * 8, x = F[o], y = F[o + 1], z = F[o + 2], rz = F[o + 3], sxy = F[o + 4], sz = F[o + 5], tilt = F[o + 6], ta = F[o + 7];
    const c = Math.cos(rz), s = Math.sin(rz), tx = Math.cos(ta) * tilt, ty = Math.sin(ta) * tilt;
    const tr = Math.sqrt(tint[k * 3] / 127.5), tg = Math.sqrt(tint[k * 3 + 1] / 127.5), tb = Math.sqrt(tint[k * 3 + 2] / 127.5);
    const sh = shade(x, y, t.kind), P = t.pos, C = t.col, Nn = t.nrm, m = t.mat, ix = 1 / sxy, iz = 1 / sz;
    for (let i = 0; i < t.nv; i++) {
      const a = i * 3, px = (P[a] * c - P[a + 1] * s) * sxy, py = (P[a] * s + P[a + 1] * c) * sxy, b3 = (v + i) * 3, b4 = (v + i) * 4;
      pos[b3] = px + x; pos[b3 + 1] = py + y; pos[b3 + 2] = P[a + 2] * sz + z + px * tx + py * ty;
      let nx = (Nn[a] * c - Nn[a + 1] * s) * ix, ny = (Nn[a] * s + Nn[a + 1] * c) * ix, nz = Nn[a + 2] * iz; const l = 127 / (Math.hypot(nx, ny, nz) || 1);
      nm[b4] = nx * l; nm[b4 + 1] = ny * l; nm[b4 + 2] = nz * l; nm[b4 + 3] = m;
      col[b4] = Math.min(255, C[i * 4] * tr); col[b4 + 1] = Math.min(255, C[i * 4 + 1] * tg); col[b4 + 2] = Math.min(255, C[i * 4 + 2] * tb); col[b4 + 3] = sh;
    }
    const I = t.idx; for (let i = 0; i < I.length; i++) idx[q + i] = I[i] + v;
    v += t.nv; q += I.length; cum[li++] = q;
  }
  return { geo: propGeometry(pos, col, nm, idx), cum, tris: ni / 3 };
}

// ------------------------------------------------------------------ 지형
function fbm(x, y, seed, oct) { let t = 0, a = .5, tot = 0; for (let o = 0; o < oct; o++) { t += a * vnoise(x * (1 << o), y * (1 << o), seed + o * 17); tot += a; a *= .5; } return t / tot; }

function buildGround(track, mat, root) {
  const { NX, NY, X0, Y0, RES, H, D } = track, N = NX * NY;
  const col = new Uint8Array(N * 4), fm = new Float32Array(N * 3), nrm = new Int8Array(N * 4);
  const c1 = lin('#30261a'), c2 = lin('#6e4f2c'), cm = lin('#34521a'), cb = lin('#6c8a2e'), cv = lin('#4f7426');
  const [cxp, cyp] = track.cabin_pos;
  for (let j = 0, k = 0; j < NY; j++) for (let i = 0; i < NX; i++, k++) {
    const x = X0 + i * RES, y = Y0 + j * RES;
    const n1 = fbm(x * .12, y * .12, 51, 3), n2 = fbm(x * .5, y * .5, 52, 3), n3 = vnoise(x * 1.7, y * 1.7, 53);
    const moss = sstep(.45, .66, n1 * .65 + n3 * .35), br = sstep(.5, .75, n2) * moss * .8, vg = (1 - sstep(2.0, 5.5, D[k])) * .5 * (.4 + .6 * n3), sh = .8 + .4 * n3;
    for (let c = 0; c < 3; c++) {
      let v = c1[c] * (1 - n2) + c2[c] * n2; v = v * (1 - moss) + cm[c] * moss; v = v * (1 - br) + cb[c] * br; v = v * (1 - vg) + cv[c] * vg;
      col[k * 4 + c] = Math.min(255, Math.sqrt(v * sh) * 255);
    }
    col[k * 4 + 3] = 255;
    const cd = Math.hypot(x - cxp, y - cyp);
    fm[k * 3] = Math.min(Math.min(D[k] + sstep(290.5, 295, y) * 12, cd - 2.4), 20); fm[k * 3 + 1] = track.Lat[k] * (1 - sstep(287, 291, y)); fm[k * 3 + 2] = track.wet[k];
    const hx = (H[k + (i < NX - 1 ? 1 : 0)] - H[k - (i > 0 ? 1 : 0)]) / ((i > 0 && i < NX - 1 ? 2 : 1) * RES), hy = (H[k + (j < NY - 1 ? NX : 0)] - H[k - (j > 0 ? NX : 0)]) / ((j > 0 && j < NY - 1 ? 2 : 1) * RES);
    const l = 127 / Math.hypot(hx, hy, 1); nrm[k * 4] = -hx * l; nrm[k * 4 + 1] = -hy * l; nrm[k * 4 + 2] = l;
  }
  const near = [], far = [];
  // rows j0..j1, 점 선택 sel(k), 격자 간격 steps = [고품질, 저품질]
  const make = (j0, j1, sel, steps, dz) => {
    const map = new Int32Array((j1 - j0 + 1) * NX).fill(-1); let nv = 0;
    for (let j = j0; j <= j1; j++) for (let i = 0; i < NX; i++) if ((i % steps[0] === 0 && j % steps[0] === 0) && sel(j * NX + i)) map[(j - j0) * NX + i] = nv++;
    if (nv < 4) return null;
    const pos = new Float32Array(nv * 3), c = new Uint8Array(nv * 4), f = new Float32Array(nv * 3), n = new Int8Array(nv * 4);
    for (let j = j0; j <= j1; j++) for (let i = 0; i < NX; i++) {
      const v = map[(j - j0) * NX + i]; if (v < 0) continue; const k = j * NX + i;
      pos[v * 3] = X0 + i * RES; pos[v * 3 + 1] = Y0 + j * RES; pos[v * 3 + 2] = H[k] + dz;
      c.set(col.subarray(k * 4, k * 4 + 4), v * 4); f.set(fm.subarray(k * 3, k * 3 + 3), v * 3); n.set(nrm.subarray(k * 4, k * 4 + 4), v * 4);
    }
    const attrs = { position: new THREE.BufferAttribute(pos, 3), col: new THREE.BufferAttribute(c, 4, true), fm: new THREE.BufferAttribute(f, 3), normal: new THREE.BufferAttribute(n, 4, true) };
    const lods = steps.map(st => {
      const q = [];
      for (let j = Math.ceil(j0 / st) * st; j + st <= j1; j += st) for (let i = 0; i + st < NX; i += st) {
        const a = map[(j - j0) * NX + i], b = map[(j - j0) * NX + i + st], d = map[(j + st - j0) * NX + i], e = map[(j + st - j0) * NX + i + st];
        if (a >= 0 && b >= 0 && d >= 0 && e >= 0) q.push(a, b, e, a, e, d);
      }
      const g = new THREE.BufferGeometry(); for (const k in attrs) g.setAttribute(k, attrs[k]);
      g.setIndex(new THREE.BufferAttribute(nv > 65535 ? new Uint32Array(q) : new Uint16Array(q), 1)); g.computeBoundingSphere();
      const me = new THREE.Mesh(g, mat); me.name = 'ground'; me.receiveShadow = true; me.matrixAutoUpdate = false; root.add(me); return me;
    });
    lods.y0 = Y0 + j0 * RES; lods.y1 = Y0 + j1 * RES;
    return lods;
  };
  const rows = Math.round(CHUNK / RES);
  for (let j0 = 0; j0 < NY - 1; j0 += rows) { const m = make(j0, Math.min(j0 + rows, NY - 1), k => D[k] < 14.4, [1, 2, 4], 0); if (m) near.push(m); }
  for (let j0 = 0; j0 < NY - 1; j0 += rows * 3) { const m = make(j0, Math.min(j0 + rows * 3, NY - 1), k => D[k] > 8.8, [2, 4, 8], -.05); if (m) far.push(m); }
  return { near, far };
}

// ------------------------------------------------------------------ 웅덩이 수면(지형 격자에서 수위보다 낮고 중심과 이어진 칸)
function buildPuddles(track, mat, root) {
  const { NX, NY, X0, Y0, RES, H } = track, pos = [], dep = [], idx = [];
  for (const p of track.puddles) {
    const lv = p.level, R = Math.floor(Math.max(p.rx, p.ry) * 1.9 / RES) + 2, ic = Math.round((p.x - X0) / RES), jc = Math.round((p.y - Y0) / RES);
    const i0 = Math.max(ic - R, 0), i1 = Math.min(ic + R, NX - 1), j0 = Math.max(jc - R, 0), j1 = Math.min(jc + R, NY - 1), w = i1 - i0 + 1, h = j1 - j0 + 1;
    const low = (i, j) => H[(j0 + j) * NX + i0 + i] < lv;
    let si = ic - i0, sj = jc - j0;
    if (!low(si, sj)) { let best = 1e9, f = false; for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (low(i, j)) { const d = (i - ic + i0) ** 2 + (j - jc + j0) ** 2; if (d < best) { best = d; si = i; sj = j; f = true; } } if (!f) continue; }
    const comp = new Uint8Array(w * h), st = [[si, sj]]; comp[sj * w + si] = 1;
    while (st.length) { const [a, b] = st.pop(); for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) { const i = a + di, j = b + dj; if (i >= 0 && j >= 0 && i < w && j < h && !comp[j * w + i] && low(i, j)) { comp[j * w + i] = 1; st.push([i, j]); } } }
    const map = new Int32Array(w * h).fill(-1);
    const vert = (i, j) => { const k = j * w + i; if (map[k] < 0) { map[k] = pos.length / 3; pos.push(X0 + (i0 + i) * RES, Y0 + (j0 + j) * RES, lv); dep.push(clamp((lv - H[(j0 + j) * NX + i0 + i]) / .14, 0, 1)); } return map[k]; };
    for (let j = 0; j < h - 1; j++) for (let i = 0; i < w - 1; i++) if (comp[j * w + i] || comp[j * w + i + 1] || comp[(j + 1) * w + i] || comp[(j + 1) * w + i + 1]) {
      const a = vert(i, j), b = vert(i + 1, j), c = vert(i + 1, j + 1), d = vert(i, j + 1); idx.push(a, b, c, a, c, d);
    }
  }
  const g = new THREE.BufferGeometry(), n = new Float32Array(pos.length); for (let i = 2; i < n.length; i += 3) n[i] = 1;
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3)); g.setAttribute('normal', new THREE.BufferAttribute(n, 3));
  g.setAttribute('dep', new THREE.BufferAttribute(new Float32Array(dep), 1)); g.setIndex(idx);
  const me = new THREE.Mesh(g, mat); me.receiveShadow = true; me.frustumCulled = false; me.renderOrder = 1; me.matrixAutoUpdate = false; root.add(me); return me;
}

// ------------------------------------------------------------------ 품질 단계
// detail: 장식 밀도, far: 장식을 그리는 거리, sm/sr: 그림자 맵 크기·반경
const QUAL = [
  { detail: .15, far: 55, sm: 1024, sr: 15, fog: .018, lo: true, shafts: 0, gn: [8, 36], gf: [-1, 30], sdw: .5 },
  { detail: .42, far: 90, sm: 2048, sr: 23, fog: .016, lo: false, shafts: 1, gn: [28, 90], gf: [15, 90], sdw: .6 },
  { detail: 1, far: 120, sm: 2048, sr: 30, fog: .016, lo: false, shafts: 1.5, gn: [60, 130], gf: [50, 130], sdw: .7 },
];
const KEYPOW = { lump: 2.6, fox: 1.8, fern: 1.4, shroomlet: 1.2, grass: 1 };

/** 숲 전체를 만든다 */
export async function buildWorld({ scene, root, renderer, track, onProgress = () => {} }) {
  installFog();
  const models = await loadModels(); onProgress(.1);
  const meta = models.meta;
  [U.uNoise.value, U.uPeb.value, U.uGrad.value, U.uGradW.value] = makeTextures();
  const mask = makeMask(track); U.uMask.value = mask.tex;
  U.uMaskRect.value.set(track.X0, track.Y0, 1 / (track.X1 - track.X0), 1 / (track.Y1 - track.Y0));
  await tick(); onProgress(.18);

  // 빛
  scene.fog = new THREE.FogExp2(new THREE.Color().fromArray(FOG), QUAL[1].fog);
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
  const sun = new THREE.DirectionalLight(new THREE.Color(1, .78, .52), 5);
  sun.castShadow = true; sun.shadow.bias = -.0006; sun.shadow.normalBias = .035; sun.shadow.radius = 2.2;
  sun.shadow.camera.near = 1; sun.shadow.camera.far = 170;
  root.add(sun, sun.target);
  const hemi = new THREE.HemisphereLight(new THREE.Color().fromArray(FOG.map(v => v * .68)), new THREE.Color('#3f4a3c').multiplyScalar(.3), Math.PI);   // 원본 월드: 조명에는 .55 배
  hemi.position.set(0, 0, 1); root.add(hemi);
  for (const l of meta.cabin_lights) {
    const p = new THREE.PointLight(new THREE.Color().fromArray(l.color), l.energy / (4 * Math.PI) * (l.name === 'WindowLight' ? .8 : 1), 26, 2);
    p.position.fromArray(l.pos); root.add(p);
  }

  // 하늘
  const sky = new THREE.Mesh(new THREE.SphereGeometry(50, 24, 12), skyMaterial());
  sky.renderOrder = -10; sky.frustumCulled = false; root.add(sky);

  // 지형
  const ground = buildGround(track, groundMaterial(), root); await tick(); onProgress(.3);
  const hits = Array.from({ length: 6 }, () => new THREE.Vector4(0, 0, -99, 0)); let hitN = 0;
  buildPuddles(track, waterMaterial(hits), root);

  // 식생·장애물: 청크별로 굽는다
  const T = prepTemplates(models), inst = { f: models.arr(meta.inst.f), tmpl: models.arr(meta.inst.tmpl), tint: models.arr(meta.inst.tint) };
  const nch = Math.round((track.Y1 - track.Y0) / CHUNK), lists = Array.from({ length: nch }, () => ({ decor: [], obst: [] }));
  let seed = 12345; const rnd = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const key = new Float32Array(meta.inst.n);
  for (let k = 0; k < meta.inst.n; k++) {
    const c = clamp(Math.floor((inst.f[k * 8 + 1] - track.Y0) / CHUNK), 0, nch - 1), kind = T[inst.tmpl[k]].kind;
    if (k < meta.inst.n_decor) { key[k] = Math.pow(rnd(), KEYPOW[kind] || 1); lists[c].decor.push(k); } else lists[c].obst.push(k);
  }
  const solid = propsMaterial(THREE.FrontSide, 'solid'), leafy = propsMaterial(THREE.DoubleSide, 'leaf');
  const shade = (x, y, kind) => kind === 'trunk' ? 255 : mask.sample(x, y);
  const chunks = [];
  const mesh = (geo, mat, name = '') => { const m = new THREE.Mesh(geo, mat); m.name = name; m.castShadow = m.receiveShadow = true; m.matrixAutoUpdate = false; root.add(m); return m; };
  for (let c = 0; c < nch; c++) {
    const L = lists[c], ch = { y0: track.Y0 + c * CHUNK, y1: track.Y0 + (c + 1) * CHUNK };
    if (L.obst.length) { ch.hi = mesh(bake(T, inst, L.obst, false, shade).geo, solid, 'obst'); ch.lo = mesh(bake(T, inst, L.obst, true, shade).geo, solid, 'obst'); }
    if (L.decor.length) {
      L.decor.sort((a, b) => key[a] - key[b]);
      const b = bake(T, inst, L.decor, false, shade); ch.decor = mesh(b.geo, leafy, 'decor'); ch.cum = b.cum; ch.keys = Float32Array.from(L.decor, k => key[k]);
      const bb = b.geo.boundingBox; ch.x0 = bb.min.x; ch.x1 = bb.max.x; ch.n = 0;
      ch.decor.onBeforeShadow = () => b.geo.setDrawRange(0, Math.floor(ch.n * Q.sdw / 3) * 3);       // 그림자에는 일부만
      ch.decor.onAfterShadow = () => b.geo.setDrawRange(0, ch.n);
    }
    chunks.push(ch); await tick(); onProgress(.3 + .6 * (c + 1) / nch);
  }

  // 오두막
  const cabin = (() => {
    const m = meta.cabin, pos = models.arr(m.pos), col = models.arr(m.col).slice(), idx = models.arr(m.idx), n = computeNormals(pos, idx, m.nv), nm = new Int8Array(m.nv * 4);
    for (let i = 0; i < m.nv; i++) { nm[i * 4] = n[i * 3] * 127; nm[i * 4 + 1] = n[i * 3 + 1] * 127; nm[i * 4 + 2] = n[i * 3 + 2] * 127; nm[i * 4 + 3] = col[i * 4 + 3]; col[i * 4 + 3] = 255; }
    return mesh(propGeometry(pos, col, nm, idx), solid, 'cabin');
  })();
  const addGeo = m => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(models.arr(m.pos), 3)); g.setAttribute('col', new THREE.BufferAttribute(models.arr(m.col), 4, true)); g.setIndex(new THREE.BufferAttribute(models.arr(m.idx), 1)); return g; };
  const haloStr = { value: 1 }, shaftStr = { value: meta.shafts.alpha_scale };
  const halo = new THREE.Mesh(addGeo(meta.cabin_glow), addMaterial(haloStr)); halo.renderOrder = 3; root.add(halo);
  const shafts = new THREE.Mesh(addGeo(meta.shafts), addMaterial(shaftStr)); shafts.renderOrder = 4; shafts.frustumCulled = false; root.add(shafts);
  onProgress(1);

  let Q = QUAL[1], q = 1;
  const tmp = new THREE.Vector3(), ax = new THREE.Vector3(), ay = new THREE.Vector3(), az = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
  const S3 = new THREE.Vector3(SUN.x, SUN.z, -SUN.y);
  az.copy(S3); ax.crossVectors(up, az).normalize(); ay.crossVectors(az, ax);

  function setQuality(nq) {
    q = clamp(nq | 0, 0, 2); Q = QUAL[q];
    scene.fog.density = Q.fog;
    shafts.visible = Q.shafts > 0; shaftStr.value = meta.shafts.alpha_scale * Q.shafts;
    const sh = sun.shadow;
    if (sh.mapSize.x !== Q.sm) { sh.mapSize.set(Q.sm, Q.sm); if (sh.map) { sh.map.dispose(); sh.map = null; } }
    const c = sh.camera; c.left = -Q.sr; c.right = Q.sr; c.top = Q.sr; c.bottom = -Q.sr; c.updateProjectionMatrix();
  }
  setQuality(1);

  /** t: 초, camera: three 카메라, vanPos: 밴 위치(블렌더 좌표 {x,y,z}) */
  function update(t, dt, camera, vanPos) {
    U.uTime.value = t;
    const cx = camera.position.x, cy = -camera.position.z, cz = camera.position.y;
    sky.position.set(cx, cy, cz);
    // 그림자 상자: 밴 앞쪽을 덮고, 텍셀 단위로 움직여 떨림을 막는다
    camera.getWorldDirection(tmp); const fl = Math.hypot(tmp.x, tmp.z) || 1, ahead = Q.sr * .55;
    const vx = vanPos ? vanPos.x : cx, vy = vanPos ? vanPos.y : cy, vz = vanPos ? vanPos.z : cz - 1.5;
    tmp.set(vx + tmp.x / fl * ahead, vz, -(vy - tmp.z / fl * ahead));
    const tex = 2 * Q.sr / Q.sm, a = tmp.dot(ax), b = tmp.dot(ay);
    tmp.addScaledVector(ax, Math.round(a / tex) * tex - a).addScaledVector(ay, Math.round(b / tex) * tex - b);
    sun.target.position.set(tmp.x, -tmp.z, tmp.y); sun.position.set(tmp.x + S3.x * 90, -(tmp.z + S3.z * 90), tmp.y + S3.y * 90);
    sun.target.updateMatrixWorld(); sun.updateMatrixWorld();
    for (const set of [ground.near, ground.far]) for (const g of set) {
      const dy = cy < g.y0 ? g.y0 - cy : cy > g.y1 ? cy - g.y1 : 0, th = set === ground.near ? Q.gn : Q.gf, l = dy > 170 ? -1 : dy < th[0] ? 0 : dy < th[1] ? 1 : 2;
      g[0].visible = l === 0; g[1].visible = l === 1; g[2].visible = l === 2;
    }
    // 청크: 거리에 따라 장식 밀도를 줄인다
    for (const ch of chunks) {
      const dy = cy < ch.y0 ? ch.y0 - cy : cy > ch.y1 ? cy - ch.y1 : 0;
      if (ch.hi) { ch.hi.visible = !Q.lo && dy < 150; ch.lo.visible = Q.lo && dy < 150; }
      if (!ch.decor) continue;
      const dx = cx < ch.x0 ? ch.x0 - cx : cx > ch.x1 ? cx - ch.x1 : 0, d = Math.hypot(dx, dy);
      if (d > Q.far) { ch.decor.visible = false; continue; }
      const det = Q.detail * (1 - .7 * sstep(18, Q.far * .8, d));
      let lo = 0, hi = ch.keys.length; while (lo < hi) { const m = (lo + hi) >> 1; if (ch.keys[m] < det) lo = m + 1; else hi = m; }
      ch.decor.visible = lo > 0; ch.n = lo ? ch.cum[lo - 1] : 0; ch.decor.geometry.setDrawRange(0, ch.n);
    }
  }

  /** 웅덩이 i 의 (x,y)에 파문을 일으킨다 */
  function rippleHit(i, x, y, strength = 1) { hits[hitN].set(x, y, U.uTime.value, strength); hitN = (hitN + 1) % hits.length; }

  return { sun, hemi, cabin, update, setQuality, rippleHit, get quality() { return q; } };
}
