// 우편 밴: 차체(재질 정보는 정점 속성) + 바퀴 4개. 좌표는 블렌더 기준(앞 +Y, 오른쪽 +X, 원점 = 지면 위 차 중심)
import * as THREE from 'three';
import { loadModels, patchMaterial, addMaterial, SUN } from './world.js';

const g3 = c => `vec3(${c.map(v => v.toFixed(5)).join(',')})`;
const FOG = new THREE.Color('#93b3aa').toArray(), WARM = new THREE.Color('#ffdc9c').toArray();

function vanMaterial(brake) {
  const m = new THREE.MeshStandardMaterial({ color: 0xffffff });
  patchMaterial(m, 'ud-van', {
    vpars: 'attribute vec4 col; attribute vec4 prm; attribute vec4 em; varying vec4 vCol; varying vec4 vPrm; varying vec4 vEm; varying vec3 vObj;\n',
    vmain: 'vCol = vec4( col.rgb * col.rgb, col.a ); vPrm = prm; vEm = em; vObj = position;\n',
    fpars: 'varying vec4 vCol; varying vec4 vPrm; varying vec4 vEm; varying vec3 vObj; uniform float uBrake; float udRough = 0.5; float udMetal = 0.0;\n',
    // 차체 아래쪽·바퀴 둘레의 진흙: 낮을수록 짙고, 위로는 튄 점
    fcolor: `{
      float n7 = texture2D( uNoise, vec2( vObj.y + vObj.x * 0.7, vObj.z + vObj.x * 0.45 ) * 0.4375 ).r;
      float n26 = texture2D( uNoise, vec2( vObj.y + vObj.x * 0.6, vObj.z - vObj.x * 0.5 ) * 0.8125 ).g;
      float low = 1.0 - smoothstep( 0.34, 0.6, vObj.z - ( n7 - 0.5 ) * 1.1 );
      float speck = smoothstep( 0.56, 0.66, n26 ) * ( 1.0 - smoothstep( 0.5, 0.8, vObj.z ) );
      float mud = max( low, speck ) * vCol.a;
      diffuseColor.rgb = mix( vCol.rgb, vec3( 0.11, 0.065, 0.032 ), mud );
      udRough = mix( vPrm.x, 0.85, mud ); udMetal = vPrm.y * ( 1.0 - mud );
      totalEmissiveRadiance += vEm.rgb * mix( vEm.a * 8.0, uBrake, vPrm.z );
    }`,
    // 하늘·숲 바닥을 흉내 낸 반사
    flights: `{
      vec3 nb = normalize( ( vec4( normal, 0.0 ) * viewMatrix ).xyz ); nb = vec3( nb.x, - nb.z, nb.y );
      vec3 vb = normalize( ( vec4( vViewPosition, 0.0 ) * viewMatrix ).xyz ); vb = vec3( vb.x, - vb.z, vb.y );
      vec3 rv = reflect( - vb, nb ); float r = material.roughness;
      float gl = pow( max( dot( rv, ${g3([SUN.x, SUN.y, SUN.z])} ), 0.0 ), 2.5 );
      vec3 skyc = mix( ${g3(FOG)}, ${g3(WARM)}, gl * 0.85 ) * ( 1.0 + gl * 0.9 );
      vec3 env = mix( vec3( 0.03, 0.04, 0.025 ), skyc, smoothstep( - 0.15 - r, 0.2 + r, rv.z ) );
      env *= 1.0 - 0.45 * ( 1.0 - r ) * smoothstep( 0.44, 0.58, texture2D( uNoise, vec2( atan( rv.y, rv.x ) * 0.159155, 0.37 ) ).b ) * smoothstep( 0.6, 0.0, rv.z );
      float fr = pow( 1.0 - max( dot( nb, vb ), 0.0 ), 5.0 );
      vec3 f = material.specularColor + ( 1.0 - material.specularColor ) * fr * ( 1.0 - r ) * ( 1.0 - r );
      reflectedLight.indirectSpecular += env * f * ( 1.0 - r * 0.5 );
    }`,
  }, { uBrake: brake });
  const base = m.onBeforeCompile;
  m.onBeforeCompile = sh => {
    base(sh);
    sh.fragmentShader = sh.fragmentShader.replace('#include <roughnessmap_fragment>', 'float roughnessFactor = udRough;').replace('#include <metalnessmap_fragment>', 'float metalnessFactor = udMetal;');
  };
  return m;
}

function vanGeometry(models, m, mats) {
  const pos = models.arr(m.pos), nrm = models.arr(m.nrm), idx = models.arr(m.idx), n = m.nv;
  const col = new Uint8Array(n * 4), prm = new Uint8Array(n * 4), em = new Uint8Array(n * 4);
  const b = v => Math.max(0, Math.min(255, Math.round(v * 255)));
  for (let i = 0; i < n; i++) {
    const t = mats[nrm[i * 4 + 3]], k = i * 4;
    col[k] = b(Math.sqrt(t.color[0])); col[k + 1] = b(Math.sqrt(t.color[1])); col[k + 2] = b(Math.sqrt(t.color[2])); col[k + 3] = b(t.mud);
    prm[k] = b(t.rough * (1 - .25 * t.coat)); prm[k + 1] = b(t.metal); prm[k + 2] = t.name === 'tail' ? 255 : 0; prm[k + 3] = b(t.coat);
    em[k] = b(t.emit[0]); em[k + 1] = b(t.emit[1]); em[k + 2] = b(t.emit[2]); em[k + 3] = b(t.strength / 8);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.BufferAttribute(nrm, 4, true));
  g.setAttribute('col', new THREE.BufferAttribute(col, 4, true)); g.setAttribute('prm', new THREE.BufferAttribute(prm, 4, true)); g.setAttribute('em', new THREE.BufferAttribute(em, 4, true));
  g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeBoundingSphere();
  return g;
}

/** 밴을 만든다. root: 블렌더 좌표의 부모 */
export async function buildVan({ root, track }) {
  const models = await loadModels(), V = models.meta.van, brake = { value: .7 }, mat = vanMaterial(brake);
  const van = new THREE.Group(), body = new THREE.Group(); van.add(body); root.add(van);
  const mesh = (geo, parent) => { const m = new THREE.Mesh(geo, mat); m.castShadow = m.receiveShadow = true; parent.add(m); return m; };
  const geo = { body: vanGeometry(models, V.body, V.materials), bodyLo: vanGeometry(models, V.body_lo, V.materials), wheel: vanGeometry(models, V.wheel, V.materials), wheelLo: vanGeometry(models, V.wheel_lo, V.materials) };
  const bodyHi = mesh(geo.body, body), bodyLo = mesh(geo.bodyLo, body); bodyLo.visible = false;
  const wheelPivots = [], wheelMeshes = [], wheelLod = [];
  V.wheel_pos.forEach((p, i) => {                          // FL, FR, RL, RR
    const piv = new THREE.Group(); piv.position.fromArray(p); van.add(piv);
    const spin = new THREE.Group(); piv.add(spin);
    const hi = mesh(geo.wheel, spin), lo = mesh(geo.wheelLo, spin); lo.visible = false;
    if (p[0] < 0) hi.scale.x = lo.scale.x = -1;            // 왼쪽 바퀴는 거울상
    wheelPivots.push(piv); wheelMeshes.push(spin); wheelLod.push([hi, lo]);
  });

  // 전조등: 가운데 하나의 원뿔 조명 + 렌즈 앞 빛 번짐
  const hl = V.headlights, hp = hl[0].pos;
  const spot = new THREE.SpotLight(new THREE.Color().fromArray(hl[0].color), hl[0].energy * hl.length / (4 * Math.PI) * 1.6, 24, hl[0].angle * .5, hl[0].blend, 2);
  spot.position.set(0, hp[1], hp[2]); spot.target.position.set(0, hp[1] + 10, hp[2] - 1.58); body.add(spot, spot.target);
  const gp = [], gc = [], gi = [], N = 16, RING = [[.05, 120], [.1, 55], [.16, 18], [.24, 0]];
  hl.forEach(h => {                                        // 렌즈 바로 앞의 옅은 빛 번짐(가장자리 0)
    const o = gp.length / 3; gp.push(h.pos[0], h.pos[1] - .045, h.pos[2]); gc.push(255, 228, 180, 150);
    RING.forEach(([R, al]) => { for (let i = 0; i < N; i++) { const a = i / N * Math.PI * 2; gp.push(h.pos[0] + Math.cos(a) * R, h.pos[1] - .045, h.pos[2] + Math.sin(a) * R); gc.push(255, 220, 160, al); } });
    for (let i = 0; i < N; i++) { const j = (i + 1) % N; gi.push(o, o + 1 + i, o + 1 + j);
      for (let r = 0; r < RING.length - 1; r++) { const a = o + 1 + r * N, b = a + N; gi.push(a + i, b + i, b + j, a + i, b + j, a + j); } }
  });
  const gg = new THREE.BufferGeometry(); gg.setAttribute('position', new THREE.Float32BufferAttribute(gp, 3)); gg.setAttribute('col', new THREE.BufferAttribute(new Uint8Array(gc), 4, true)); gg.setIndex(gi);
  const glow = new THREE.Mesh(gg, addMaterial({ value: .9 }, false)); glow.renderOrder = 5; body.add(glow);

  return {
    root: van, body, wheelPivots, wheelMeshes, wheelPos: V.wheel_pos.map(p => p.slice()), wheelRadius: V.wheel_radius, headlight: spot,
    setBrake(on) { brake.value = on ? 2.8 : .7; },
    setQuality(q) { const lo = q < 1; bodyHi.visible = !lo; bodyLo.visible = lo; for (const [h, l] of wheelLod) { h.visible = !lo; l.visible = lo; } },
  };
}
