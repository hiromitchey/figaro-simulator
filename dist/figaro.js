/**
 * フィガロを three.js で動かす部品。使い方は README.md。
 */
import * as THREE from 'three'

const swap = (s, a, b) => { if (!s.includes(a)) throw new Error('figaro: shader chunk が見つからない: ' + a); return s.replace(a, b) }

/** 影を受ける点を毛の厚みぶん外へずらし、毛が自分に落とす細かな影のちらつきを消す。 */
function liftShadow(sh, by) {
  sh.vertexShader = swap(sh.vertexShader, '#include <shadowmap_vertex>', `#if defined( USE_SHADOWMAP )
    worldPosition.xyz += inverseTransformDirection( normalize( transformedNormal ), viewMatrix ) * ${by.toFixed(4)} * length( modelMatrix[ 0 ].xyz );
  #endif
  #include <shadowmap_vertex>`)
}

// 毛の揺れ（全頭で共有）：体の速度に遅れる量と、そよぎの時刻
const furLag = { value: new THREE.Vector3() }
const furTime = { value: 0 }

/**
 * 毛：光を毛の厚みの中へ回り込ませ、逆光で縁を光らせる。
 * 二度に分けて描く。芯（soft=false）は濃い所だけを奥行きつきで描き、
 * 縁（soft=true）は芯の手前へ、細い毛先を半透明のまま重ねる。
 */
export function furMaterial(m, soft = false) {
  // 画面のアルファは書き換えない（書くと毛の縁が背景に透けて灰色の線になる）
  const keep = { blending: THREE.CustomBlending, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor }
  if (soft) Object.assign(m, keep, { blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor, transparent: true, depthWrite: false, depthFunc: THREE.LessDepth, alphaToCoverage: false, alphaTest: 0.02 })
  else Object.assign(m, keep, { blendSrc: THREE.OneFactor, blendDst: THREE.ZeroFactor, alphaToCoverage: true, alphaTest: 0.45 })
  m.side = THREE.DoubleSide
  m.roughness = 1
  if (m.map) m.map.anisotropy = 8
  m.onBeforeCompile = (sh) => {
    let f = sh.fragmentShader
    f = swap(f, '#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n normal *= faceDirection; nonPerturbedNormal = normal;')
    f = swap(f, '#include <lights_physical_pars_fragment>', swap(THREE.ShaderChunk.lights_physical_pars_fragment,
      'float dotNL = saturate( dot( geometryNormal, directLight.direction ) );',
      `float rawNL = dot( geometryNormal, directLight.direction );
       float dotNL = saturate( ( rawNL + 0.5 ) / 1.5 );
       float back = pow( saturate( dot( -geometryViewDir, directLight.direction ) ), 3.0 ) * saturate( 0.6 - abs( dot( geometryNormal, geometryViewDir ) ) );
       reflectedLight.directDiffuse += directLight.color * material.diffuseColor * back * 0.9;`))
    f = swap(f, '#include <lights_fragment_end>', `#include <lights_fragment_end>
      reflectedLight.directSpecular *= 0.0; reflectedLight.indirectSpecular *= 0.0;
      #if NUM_DIR_LIGHTS > 0 && defined( USE_MAP )
      { // 毛筋に沿った細い艶。毛の向きは帯の縦方向から求める
        vec3 px = dFdx( vViewPosition ), py = dFdy( vViewPosition );
        float vx = dFdx( vMapUv.y ), vy = dFdy( vMapUv.y );
        vec3 T = normalize( px * vy - py * vx + 1e-9 );
        vec3 h = normalize( directionalLights[ 0 ].direction + geometryViewDir );
        float th = dot( T, h ) + ( sampledDiffuseColor.r - 0.75 ) * 0.5;
        float gloss = pow( saturate( 1.0 - th * th ), 24.0 ) * saturate( dot( normal, directionalLights[ 0 ].direction ) + 0.2 );
        reflectedLight.directSpecular = directionalLights[ 0 ].color * gloss * 0.028 * sampledDiffuseColor.r;
      }
      #endif`)
    sh.fragmentShader = f
    // uv1.x は根元からの長さ（80mmで1）、uv1.y は束ごとの位相。毛先ほど大きく遅れてなびく
    sh.uniforms.furLag = furLag
    sh.uniforms.furTime = furTime
    if (!sh.vertexShader.includes('attribute vec2 uv1')) sh.vertexShader = '#ifndef USE_UV1\nattribute vec2 uv1;\n#endif\nuniform vec3 furLag;\nuniform float furTime;\n' + sh.vertexShader
    sh.vertexShader = swap(sh.vertexShader, '#include <skinning_vertex>', `#include <skinning_vertex>
      float tip = uv1.x * uv1.x;
      transformed += tip * furLag * ( 0.7 + 0.6 * uv1.y );
      transformed += tip * 0.0022 * vec3( sin( furTime * 1.7 + uv1.y * 6.3 + transformed.z * 14.0 ), 0.0, sin( furTime * 1.3 + uv1.y * 6.3 + transformed.x * 14.0 ) );`)
    liftShadow(sh, 0.016)
  }
  return m
}

/** 地肌：毛と同じ条件で影を受ける。 */
export function skinMaterial(m) {
  m.onBeforeCompile = (sh) => {
    // 毛の下の地肌は光らせない。鼻と口だけ、しっとりさせる
    sh.fragmentShader = swap(sh.fragmentShader, '#include <lights_fragment_end>', `#include <lights_fragment_end>
      float wet = smoothstep( 0.12, 0.3, diffuseColor.r - diffuseColor.b ) * step( 0.02, vMapUv.x );
      reflectedLight.directSpecular *= wet; reflectedLight.indirectSpecular *= wet;`)
    liftShadow(sh, 0.018)
  }
  return m
}

/**
 * 虹彩と瞳孔：角膜と房水の屈折（屈折率 1.336）で、横から見ると手前へ起き上がって見える。
 * 見る角度に応じて円盤を傾け、角膜の内側に収める。寸法は make/shape.py の眼球と同じ（m）。
 */
export function refractMaterial(m) {
  m.side = THREE.DoubleSide
  m.onBeforeCompile = (sh) => {
    sh.vertexShader = swap(sh.vertexShader, '#include <project_vertex>', `
      vec3 ic = vec3( 0.0, 0.0, 0.00624 );
      vec3 vd = normalize( ( inverse( modelMatrix ) * vec4( cameraPosition, 1.0 ) ).xyz - ic );
      float ct = clamp( vd.z, 0.0, 1.0 ), a0 = acos( ct ), da = a0 - asin( sin( a0 ) / 1.336 );
      vec3 ax = vec3( -vd.y, vd.x, 0.0 ); ax /= max( length( ax ), 1e-4 );
      vec3 q = transformed - ic;
      q = q * cos( da ) + cross( ax, q ) * sin( da ) + ax * dot( ax, q ) * ( 1.0 - cos( da ) );
      vec3 cc = vec3( 0.0, 0.0, 0.00322 ), w = q + ic - cc;
      float lim = 0.0094 * min( 1.0, 1.0 + ( length( transformed - ic ) - 0.0093 ) * 8.0 );
      transformed = mix( transformed, cc + w * min( 1.0, lim / length( w ) ), smoothstep( 0.15, 0.6, a0 ) );
      #include <project_vertex>`)
  }
  return m
}

/** 角膜：色は持たず、映り込みだけを足す透明な膜。 */
export function corneaMaterial(m) {
  m.transparent = true
  m.depthWrite = false
  m.premultipliedAlpha = true
  m.roughness = 0.04
  m.envMapIntensity = 0.16
  m.onBeforeCompile = (sh) => {
    let f = sh.fragmentShader
    f = swap(f, '#include <opaque_fragment>', `vec3 spec = reflectedLight.directSpecular + reflectedLight.indirectSpecular;
      gl_FragColor = vec4( diffuseColor.rgb * diffuseColor.a + spec, diffuseColor.a );`)
    f = swap(f, '#include <premultiplied_alpha_fragment>', '')
    sh.fragmentShader = f
  }
  return m
}

/** 読み込んだ GLB の材質を three.js 向けに整える。 */
export function dress(root) {
  const done = new Set(), furs = []
  root.traverse((o) => {
    if (!o.isMesh) return
    const m = o.material
    const eye = /cornea|iris|pupil|sclera/.test(m.name)
    o.castShadow = !eye
    o.receiveShadow = m.name !== 'cornea'
    if (m.name === 'cornea') o.renderOrder = 2
    if (m.name === 'fur') { o.renderOrder = 1; furs.push(o) }
    if (done.has(m)) return
    done.add(m)
    if (m.name === 'fur') furMaterial(m)
    if (m.name === 'skin') skinMaterial(m)
    if (m.name === 'cornea') corneaMaterial(m)
    if (m.name === 'iris') m.envMapIntensity = 0.4
    if (m.name === 'iris' || m.name === 'pupil') refractMaterial(m)
  })
  // 毛の縁：同じ形を、半透明の材質でもう一度描く
  const soft = new Map()
  for (const o of furs) {
    const m = o.material
    if (!soft.has(m)) { const c = m.clone(); c.name = 'furSoft'; soft.set(m, furMaterial(c, true)) }
    const e = new THREE.SkinnedMesh(o.geometry, soft.get(m))
    e.name = o.name + 'Soft'
    e.bind(o.skeleton, o.bindMatrix)
    e.morphTargetInfluences = o.morphTargetInfluences   // まばたきは元の毛と同じ値を使う
    e.renderOrder = 3; e.receiveShadow = true
    o.parent.add(e)
  }
  return root
}

/* ------------------------------------------------------------------ 動き */

const STEP = 1 / 120
const clamp = (x, a, b) => Math.min(b, Math.max(a, x))
const DARK = 0.35, BRIGHT = 5.5      // 瞳がいちばん開く光と、いちばん細くなる光（three.js の照明の強さで）
const rad = THREE.MathUtils.degToRad
const smooth = (u) => (u = clamp(u, 0, 1), u * u * (3 - 2 * u))
const damp = (x, to, rate, dt) => to + (x - to) * Math.exp(-rate * dt)
const V3 = THREE.Vector3, Q4 = THREE.Quaternion

/** 質量1のばね。omega は固有角振動数、zeta は減衰比。経過時間は細かく刻んで積分する。 */
class Spring {
  constructor(omega, zeta = 1, x = 0) { this.w = omega; this.z = zeta; this.x = x; this.v = 0 }
  step(target, dt) {
    const n = Math.ceil(dt / STEP), h = n ? dt / n : 0
    for (let i = 0; i < n; i++) {
      this.v += (this.w * this.w * (target - this.x) - 2 * this.z * this.w * this.v) * h
      this.x += this.v * h
    }
    return this.x
  }
}

/** 尾：長さの変わらない節の列を世界座標で解く。根元は速く、先ほど柔らかく遅れて振れる。 */
class Tail {
  constructor(bones) {
    this.b = bones
    const n = this.n = bones.length
    this.len = bones[1].position.length()
    this.p = Array.from({ length: n + 1 }, () => new V3())
    this.v = Array.from({ length: n + 1 }, () => new V3())
    this.aim = Array.from({ length: n }, () => new V3())
    this.rot = Array.from({ length: n }, () => new Q4())
    this.dir = bones[1].position.clone().normalize()
    this.fresh = true
  }
  /** 骨にはアニメの姿勢が入った状態で呼ぶ。物理の結果を骨へ書き戻す。 */
  step(dt, floor, scale, life = 0, tense = 0, hush = 0, face = new Q4(), hold = 0, curl = 0, room = null) {
    const { b, n, p, v, aim, rot, dir } = this, len = this.len * scale
    b[0].parent.updateWorldMatrix(true, false)
    const base = b[0].parent.getWorldQuaternion(new Q4())
    let q = base.clone()
    // 気ままなしなり：周期の合わない二つのゆっくりした波が、付け根から先へ抜ける
    this.t = (this.t || 0) + dt
    const t = this.t, bend = new Q4(), eu = new THREE.Euler()
    for (let i = 0; i < n; i++) {
      const g = life * (0.2 + 0.8 * i / n)
      eu.set(g * 0.022 * Math.sin(1.13 * t - 0.40 * i + 2), g * 0.030 * (Math.sin(0.83 * t - 0.34 * i) + 0.6 * Math.sin(1.57 * t - 0.5 * i + 1)) - (i > 0 && i < 9 ? 0.5 * curl : 0), 0)
      q = q.multiply(b[i].quaternion).multiply(bend.setFromEuler(eu)); rot[i].copy(q); aim[i].copy(dir).applyQuaternion(q)
    }
    // 早足ほど尾の左右の振りを小さくまとめる：体から見た横向きの成分だけを、ならした値へ寄せる
    this.mean ??= new Float32Array(n)
    const side = new V3(1, 0, 0).applyQuaternion(face), was = new V3(), to = new Q4()
    for (let i = 0; i < n; i++) {
      const x = aim[i].dot(side)
      this.mean[i] += (x - this.mean[i]) * (1 - Math.exp(-dt / 0.5))
      if (hush > 0) { was.copy(aim[i]); aim[i].addScaledVector(side, hush * (this.mean[i] - x)).normalize(); rot[i].premultiply(to.setFromUnitVectors(was, aim[i])) }
    }
    const root = b[0].position.clone().applyMatrix4(b[0].parent.matrixWorld)
    if (this.fresh || root.distanceTo(p[0]) > 0.6 * scale || dt > 0.3) {
      p[0].copy(root)
      for (let i = 1; i <= n; i++) { p[i].copy(p[i - 1]).addScaledVector(aim[i - 1], len); v[i].set(0, 0, 0) }
      this.fresh = false
    }
    const m = Math.ceil(dt / STEP), h = m ? dt / m : 0, from = p[0].clone(), a = new V3(), e = new V3(), old = new V3()
    for (let k = 1; k <= m; k++) {
      old.copy(p[0]); p[0].lerpVectors(from, root, k / m); v[0].copy(p[0]).sub(old).divideScalar(h)
      for (let i = 1; i <= n; i++) {
        const u = i / n, w = (24 - 8 * u) * (1 + 1.3 * tense), z = 1.25 - 0.2 * tense
        a.copy(p[i - 1]).addScaledVector(aim[i - 1], len).sub(p[i]).multiplyScalar(w * w)
        a.addScaledVector(e.copy(v[i]).sub(v[i - 1]), -2 * z * w).addScaledVector(v[i], -0.45 * u)
        old.copy(p[i])
        v[i].addScaledVector(a, h)
        e.copy(p[i]).addScaledVector(v[i], h)
        const low = floor + (0.020 - 0.004 * u) * scale
        if (e.y < low) e.y = low
        e.sub(p[i - 1]).normalize()
        if (hold > 0) e.lerp(aim[i - 1], 1 - Math.exp(-h * 60 * hold)).normalize()      // 早足と走り：書き出した波を崩さず追う。追わせないと先だけが増幅される
        const c = e.dot(aim[i - 1])
        if (c < 0.62) e.addScaledVector(aim[i - 1], 1.4 * (0.62 - c)).normalize()
        p[i].copy(p[i - 1]).addScaledVector(e, len)
        if (room) { room(p[i]); p[i].sub(p[i - 1]).normalize().multiplyScalar(len).add(p[i - 1]) }      // まわりの物を避ける
        v[i].copy(p[i]).sub(old).divideScalar(h)
      }
    }
    // 世界の向きから骨の局所回転へ
    const up = base.clone(), d = new Q4()
    for (let i = 0; i < n; i++) {
      e.copy(p[i + 1]).sub(p[i]).normalize()
      const w = d.setFromUnitVectors(aim[i], e).multiply(rot[i]).clone()
      b[i].quaternion.copy(up.invert().multiply(w))
      up.copy(w)
    }
  }
}

// 姿勢のつながり。離れた姿勢へは、間の動作を順に通って移る
const LOOP = { idle: 1, sit: 1, lie_out: 1, lie: 1, sleep: 1, walk: 1, trot: 1, run: 1 }
const EDGE = {
  idle: { sit: 'sit_down' },
  sit: { idle: 'sit_up', lie_out: 'lie_down' },
  lie_out: { sit: 'out_up', lie: 'tuck' },      // 前足を前に出した伏せ。香箱へはここから
  lie: { sit: 'lie_up', lie_out: 'untuck', sleep: 'sleep_in' },
  sleep: { lie: 'sleep_out' },
}
const FROM = { stretch: 'idle', stretch_yawn: 'idle', jump: 'idle', hop_off: 'idle', turn_l45: 'idle', turn_l135: 'idle', turn_l112: 'sit', turn_r112: 'sit', groom: 'sit', yawn: 'sit', yawn_lie: 'lie', yawn_out: 'lie_out' }

/**
 * フィガロ本体。
 *   const cat = await Figaro.load('figaro.glb', new GLTFLoader())
 *   scene.add(cat.object);  毎コマ cat.update(dt)
 */
export class Figaro {
  /** make/pack.mjs で縮めた figaro-web.bin を読む時は、先に loader.setMeshoptDecoder(MeshoptDecoder) を。 */
  static async load(url, loader) {
    const got = await fetch(url)
    if (!got.ok) throw new Error(`${url} を読めません（${got.status}）`)
    return Figaro.open(await got.arrayBuffer(), loader)
  }
  /** 読み終えたデータから作る。gzip ならほどく。 */
  static async open(data, loader) {
    const b = new Uint8Array(data, 0, 2)
    if (b[0] === 0x1f && b[1] === 0x8b) data = await new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
    return new Figaro(await loader.parseAsync(data, ''))
  }

  constructor(gltf) {
    this.object = new THREE.Group()
    this.object.name = 'figaro'
    this.object.add(gltf.scene)
    dress(gltf.scene)
    this.bones = {}
    this.faces = []
    this.irises = []
    this.edges = []
    this.coats = []
    gltf.scene.traverse((o) => {
      if (o.isBone) this.bones[o.name] = o
      if (o.isMesh) o.frustumCulled = false
      const d = o.morphTargetDictionary
      if (o.material?.name === 'furSoft') this.edges.push(o)
      else if (d && 'blinkL' in d) this.faces.push(o)
      if (d && 'pupilSlit' in d) this.irises.push(o)
      if (d && 'summer' in d) this.coats.push(o)
    })
    this.mixer = new THREE.AnimationMixer(gltf.scene)
    this.actions = {}
    this.pace = {}
    this.turns = {}
    for (const c of gltf.animations) {
      const a = this.actions[c.name] = this.mixer.clipAction(c)
      if (!LOOP[c.name]) { a.setLoop(THREE.LoopOnce); a.clampWhenFinished = true }
      if (c.name === 'hop_off') this.off = c.userData      // 椅子から降りる：原点が椅子の上から床へ移る区間と、高さ・距離
      if (c.userData?.turn) this.turns[c.name] = c.userData      // 向きを変える：角度、いっしょに移る量、その区間、座ったままかどうか
      if (c.name === 'jump') this.jump = c.userData?.air ? c.userData : { air: [0.74, 1.4399], height: 0.6 }
      this.pace[c.name] = c.userData?.speed ?? { walk: 0.39, trot: 0.68, run: 2.45 }[c.name]
    }
    this.mixer.addEventListener('finished', (e) => e.action === this.now && this.#next())
    this.tail = new Tail(Array.from({ length: 12 }, (_, i) => this.bones['tail' + (i + 1)]))
    this.pose = 'idle'          // いまの姿勢（idle / sit / lie_out / lie / sleep）
    this.queue = []
    this.listeners = {}
    this.now = this.actions.idle.play()
    this.name = 'idle'
    this.want = 0               // 進みたい速さ m/s
    this.speed = new Spring(5, 1)
    this.turn = new Spring(9, 1)
    this.goal = null
    this.look = null
    this.gaze = { yaw: new Spring(11, 0.9), pitch: new Spring(11, 0.9), eye: new Spring(32, 0.9), eyeUp: new Spring(32, 0.9) }
    this.light = null           // 明るさ 0（暗い＝瞳が丸い）〜1（まぶしい＝細い）。null なら、まわりの照明から自分で測る
    this.lit = { x: null, to: 0.55, wait: 0, list: null, age: 0 }      // 目が慣れている明るさ、いまの明るさ、次に測るまで、照明の一覧
    this.excite = 0
    this.pupil = new Spring(18, 0.95)
    this.viewer = null          // 見ている人の目の位置
    this.meet = { on: 0, off: 9, age: 9, blink: 0, glance: 0, next: 3 }
    this.lid = { at: 2, t: 9, slow: 1 }
    this.earL = new Spring(26, 0.45); this.earR = new Spring(26, 0.45)
    this.twitch = { at: 3, l: 0, r: 0 }
    this.air = { t: 0, on: false, up: 1, vx: 0 }
    this.time = 0
    this.saved = new Map()
    this.sway = { x: new Spring(13, 0.32), y: new Spring(13, 0.32), z: new Spring(13, 0.32), v: new V3(), p: null }
    this.lidded = [0, 0]
    this.fluff = new Spring(3, 1, 1)   // 1 が冬毛、0 が夏毛
    this.winter = 1
  }

  on(event, fn) { (this.listeners[event] ??= []).push(fn); return this }
  #emit(event, x) { this.listeners[event]?.forEach((f) => f(x)) }

  /** 動作を頼む。idle walk trot run sit lie_out（前足を出した伏せ） lie（香箱。伏せてしばらくしてから前足をしまう） sleep groom stretch yawn jump hop_off（高さ約40cmの椅子から降りる） turn_l45 turn_l135（立ってその場で左へ向きを変える） turn_l112 turn_r112（座ったまま左・右へ） */
  play(name, { height = 0.6, distance = 0.45, yawn = Math.random() < 0.4 } = {}) {
    if (name === 'stretch' && yawn) name = 'stretch_yawn'      // のびの途中で、ときどきあくび
    const rest = this.settles ?? this.pose
    if (name === 'yawn' && /^lie/.test(rest)) name = rest === 'lie' ? 'yawn_lie' : 'yawn_out'      // 伏せたままあくび
    if (name === 'walk' || name === 'trot' || name === 'run') return this.move(this.pace[name])
    this.want = 0
    this.goal = null
    this.leap = { height, distance }
    this.#route(name)
    return this
  }

  /** 速さ（m/s）を決めて前へ進む。歩き・速歩・走りは速さから自然に選ばれる。 */
  move(speed, turn = 0) {
    this.want = speed
    this.steer = turn
    this.goal = null
    if (speed > 0) this.#route('idle')
    return this
  }

  /** 床の上の点へ向かって歩いていく。着いたら 'arrive' を知らせる。 */
  goTo(point, speed) {
    const d = Math.hypot(point.x - this.object.position.x, point.z - this.object.position.z)
    this.goal = new V3(point.x, 0, point.z)
    this.cruise = speed ?? (d > 1.6 ? this.pace.run * 0.8 : d > 0.8 ? this.pace.trot : this.pace.walk)
    this.#route('idle')
    return this
  }

  /**
   * 台本どおりに演じさせる。位置と向きは呼ぶ側が object に入れ、毎コマ update の前に呼ぶ。
   *   parts  [[動作の名前, 秒, 重み], …]。jump には4つめに、着地までに浮く高さ（m）を渡せる
   *   speed  進んでいる速さ（m/s）、turn は曲がる速さ（rad/s）。体のしなりと尾に効く
   * まばたき・視線・瞳・耳・尾・毛の揺れは、そのまま自分で続ける。null で元の自由な動きへ戻る。
   */
  puppet(parts, { speed = 0, turn = 0 } = {}) {
    if (!parts && this.part) for (const n in this.actions) { const a = this.actions[n]; a.paused = false; if (n === 'idle') { a.reset().setEffectiveWeight(1).play(); this.now = a; this.name = this.pose = 'idle'; this.queue = [] } else a.stop() }
    this.part = parts
    this.pushed = { speed, turn }
    return this
  }
  #act() {
    let top = 0, all = 0, lift = 0
    for (const p of this.part) all += p[2]
    const on = new Set()
    for (const [name, time, w, up] of this.part) {
      const a = this.actions[name], k = w / all
      if (!on.has(name)) { on.add(name); if (!a.isRunning()) a.reset().play(); a.enabled = true; a.paused = true; a.time = clamp(time, 0, a.getClip().duration - 1e-4); a.setEffectiveWeight(k) }
      if (k > top) { top = k; this.name = name; this.now = a }
      if (up !== undefined) { const { air: [t0, t2], height: H } = this.jump, u = clamp((time - t0) / (t2 - t0), 0, 1); lift += k * (up - H) * 4 * u * (1 - u) }
    }
    for (const n in this.actions) if (!on.has(n)) this.actions[n].stop()
    this.pose = this.settles = /^(lie_down|lie_out|yawn_out|untuck|out_up)$/.test(this.name) ? 'lie_out' : /^(lie|yawn_lie|tuck)/.test(this.name) ? 'lie' : /^sleep/.test(this.name) ? 'sleep' : /^(sit|groom|yawn)/.test(this.name) || this.turns[this.name]?.seated ? 'sit' : 'idle'
    this.air.on = false
    this.speed.x = this.pushed.speed * this.object.scale.x; this.turn.x = this.pushed.turn
    this.mixer.update(0)
    if (lift) { this.#keep(this.bones.hips); this.bones.hips.position.y += lift }
  }

  /** 座り姿にどれだけ近いか（0〜1）。座りかけ・立ちかけでは、動作の進みに合わせて変わる。 */
  #seated() {
    const u = smooth(this.now.time / this.now.getClip().duration)
    return { sit_down: u, lie_up: u, out_up: u, sit_up: 1 - u, lie_down: 1 - u }[this.name] ?? (/^(sit|groom|yawn)$/.test(this.name) || this.turns[this.name]?.seated ? 1 : 0)
  }

  /** なでる：strength 0〜1 で目を細め、side（-1〜1）の手のほうへ頭を寄せる。 */
  nuzzle(strength, side = 0) { this.petted = { strength, side }; return this }

  /** 世界座標の点を目と首で追う。null でやめる。 */
  lookAt(point) { this.look = point ? (this.look ?? new V3()).copy(point) : null; return this }

  /** 毛先の重ね描き。重い端末や遠くの猫では false にすると、毛の描く量が半分になる。 */
  set soft(on) { for (const o of this.edges) o.visible = on }
  get soft() { return this.edges[0]?.visible ?? false }
  /**
   * 描く毛の割合 0〜1。遠くて一本ずつ見えない時に減らす。
   * make/pack.mjs で並べ替えたモデル用（毛が8組に分けてあり、先頭から描けば均等に薄くなる）。
   */
  set detail(x) {
    if (x === this.dense) return
    this.dense = x
    for (const o of this.edges) { const n = o.geometry.index.count; o.geometry.setDrawRange(0, x < 1 ? Math.ceil(n * x / 3) * 3 : Infinity) }
  }
  get detail() { return this.dense ?? 1 }
  /** 画面に映る大きさ（px）に合わせて、毛の割合を選ぶ。毎コマ呼んでよい。height は描画の高さ（px）。 */
  fit(camera, height) {
    const d = Math.max(0.01, camera.position.distanceTo(this.object.getWorldPosition(Figaro.u)))
    const px = 0.55 * this.object.scale.x / d * height / (2 * Math.tan(camera.fov * Math.PI / 360))
    const step = clamp(Math.ceil(px / 50), 4, 8)          // 体長が 200px より小さければ半分、350px より大きければ全部
    if (!this.grade || step > this.grade || px < this.grade * 50 - 70) this.grade = step      // 境目で行き来しない
    this.detail = this.grade / 8
    return px
  }

  /** 毛の季節。1 が冬毛（もっさり）、0 が夏毛（短め）、間は換毛期。now を真にすると一瞬で替える。 */
  season(winter, now = false) {
    this.winter = clamp(winter, 0, 1)
    if (now) { this.fluff.x = this.winter; this.fluff.v = 0; this.#wear() }
    return this
  }
  #wear() { for (const o of this.coats) o.morphTargetInfluences[o.morphTargetDictionary.summer] = clamp(1 - this.fluff.x, 0, 1) }

  /** 日付から毛の季節（0〜1）を求める。春の換毛は3〜5月、秋は9月半ば〜11月。south は南半球。 */
  static seasonOf(date = new Date(), south = false) {
    const m = (date.getMonth() + (date.getDate() - 1) / 31 + (south ? 6 : 0)) % 12
    return m < 2 ? 1 : m < 5 ? 1 - (m - 2) / 3 : m < 8.5 ? 0 : m < 11 ? (m - 8.5) / 2.5 : 1
  }

  /** 顔に届く光の強さを、場面の照明から見積もって 0（真っ暗）〜1（まぶしい）で返す。明るさの感じ方は対数。影は数えない。 */
  gauge() {
    const { bones: B, lit: E, object: o } = this
    let top = o
    while (top.parent) top = top.parent
    if (!E.list || --E.age < 0) { E.list = []; E.age = 20; top.traverse((l) => { if (l.isLight) E.list.push(l) }) }
    const eye = Figaro.v.setFromMatrixPosition(B.head.matrixWorld), ahead = Figaro.w.set(0, 0, 1).applyQuaternion(B.head.getWorldQuaternion(Figaro.q)), to = Figaro.u
    let sum = top.environment ? 2.2 * (top.environmentIntensity ?? 1) : 0
    for (const l of E.list) {
      let k = l.intensity * (0.2126 * l.color.r + 0.7152 * l.color.g + 0.0722 * l.color.b)
      for (let a = l; a && k; a = a.parent) if (!a.visible) k = 0
      if (!k) continue
      if (l.isDirectionalLight || l.isPointLight || l.isSpotLight) {
        to.setFromMatrixPosition(l.matrixWorld)
        if (l.isDirectionalLight) to.sub(Figaro.n.setFromMatrixPosition(l.target.matrixWorld))
        else {
          to.sub(eye)
          const d = to.length()
          k *= Math.max(d, 0.01) ** -l.decay * (l.distance ? clamp(1 - (d / l.distance) ** 4, 0, 1) ** 2 : 1)
          if (l.isSpotLight) k *= clamp((-to.normalize().dot(Figaro.n.setFromMatrixPosition(l.target.matrixWorld).sub(Figaro.m.setFromMatrixPosition(l.matrixWorld)).normalize()) - Math.cos(l.angle)) / (Math.cos(l.angle * (1 - l.penumbra)) - Math.cos(l.angle) + 1e-4), 0, 1)
        }
        k *= 0.3 + 0.7 * Math.max(0, to.normalize().dot(ahead))      // 正面から来る光ほどまぶしい
      }
      sum += k
    }
    return clamp(Math.log2(sum / DARK) / Math.log2(BRIGHT / DARK), 0, 1)
  }

  /** 瞳の開き。0 細い縦線 〜 0.5 縦長 〜 1 まん丸。ふだんは update が決める。 */
  iris(open) {
    for (const m of this.irises) {
      m.morphTargetInfluences[m.morphTargetDictionary.pupilSlit] = clamp(1 - open * 2, 0, 1)
      m.morphTargetInfluences[m.morphTargetDictionary.pupilWide] = clamp(open * 2 - 1, 0, 1)
    }
  }

  /** 明るさに目を慣らし、その明るさでのふだんの瞳の開きを返す。まぶしい時はすぐ細く、暗くなった時はゆっくり開く。 */
  adapt(dt) {
    const E = this.lit
    dt = Math.max(0, dt)
    if ((E.wait -= dt) <= 0) { E.wait = 0.2; E.to = this.light ?? this.gauge() }
    E.x = E.x === null ? E.to : E.x + (E.to - E.x) * (1 - Math.exp(-dt / (E.to > E.x ? 0.25 : 1.1)))
    return 0.95 * (1 - E.x) ** 1.5
  }

  /** 見ている人（カメラ）の位置を毎コマ渡す。ときどき自分から見て、目が合うと瞳が一瞬だけぱっと開く。 */
  watch(point) { this.viewer = point ? (this.viewer ?? new V3()).copy(point) : null; return this }

  /** まばたき。slow を大きくすると、ゆっくり目を閉じる。 */
  blink(slow = 1) { this.lid.t = 0; this.lid.slow = slow; return this }

  #route(name) {
    const end = FROM[name] ?? (LOOP[name] ? name : 'idle')
    const busy = this.queue.length || !LOOP[this.name]
    const start = busy ? this.settles ?? this.pose : this.pose
    const seen = { [start]: [] }, open = [start]
    while (open.length && !seen[end]) {
      const a = open.shift()
      for (const b in EDGE[a]) if (!seen[b]) { seen[b] = [...seen[a], [EDGE[a][b], b]]; open.push(b) }
    }
    this.queue = seen[end] ? [...seen[end]] : []
    if (FROM[name]) this.queue.push([name, FROM[name]])
    // 伏せてすぐには前足をしまわない。しばらく出したまま、いつの間にか香箱になる
    const i = this.queue.findIndex(([n]) => n === 'tuck')
    if (i > 0 || i === 0 && !LOOP[this.name]) this.queue.splice(i, 0, ['lie_out', 'lie_out', 3 + Math.random() * 4])
    // 途中の動作は最後まで終えてから次へ
    if (LOOP[this.name] && this.queue.length) this.#next()
  }

  #next() {
    const step = this.queue.shift()
    this.linger = step?.[2] ?? 0
    if (step) { this.settles = step[1]; if (LOOP[step[0]]) this.pose = step[1]; this.#fade(step[0], LOOP[this.name] ? 0.22 : 0.08) }
    else { this.pose = this.settles ?? this.pose; this.#fade(this.pose, 0.12); this.#emit('settle', this.pose) }
  }

  #fade(name, t) {
    if (this.name === name) return
    const a = this.actions[name], b = this.now
    a.reset().setEffectiveWeight(1).setEffectiveTimeScale(1)
    if (this.pace[name] && this.pace[this.name]) a.time = b.time / b.getClip().duration * a.getClip().duration   // 足並みを引き継ぐ
    a.crossFadeFrom(b, t, false).play()
    this.now = a
    this.name = name
    this.air.on = name === 'jump'
    this.gone = 0
    this.air.t = 0
    this.#emit('action', name)
  }

  #walk(dt) {
    const o = this.object, free = this.pose === 'idle' && !this.queue.length && (LOOP[this.name] === 1)
    let want = free ? this.want : 0, turn = free ? this.steer ?? 0 : 0
    if (this.goal && free) {
      const dx = this.goal.x - o.position.x, dz = this.goal.z - o.position.z, d = Math.hypot(dx, dz)
      let a = Math.atan2(dx, dz) - o.rotation.y
      a = Math.atan2(Math.sin(a), Math.cos(a))
      if (d < 0.02 + 0.4 * this.speed.x / o.scale.x) {   // 止まるまでに進む距離（速さの 0.4 倍）を見越す
        this.goal = null; this.want = 0; want = 0; this.#emit('arrive', o.position) }
      else {
        turn = clamp(a * 3.2, -2.6, 2.6)
        want = Math.max(0.12, Math.min(this.cruise, d * 1.8) * clamp(1.25 - Math.abs(a) * 0.75, 0.12, 1))
      }
    }
    const s = Math.max(0, this.speed.step(want * o.scale.x, dt)) / o.scale.x
    const w = this.turn.step(turn * clamp(s / 0.15, 0, 1), dt)
    o.rotation.y += w * dt
    o.position.x += Math.sin(o.rotation.y) * s * o.scale.x * dt
    o.position.z += Math.cos(o.rotation.y) * s * o.scale.x * dt
    if (!free) return
    const { walk, trot, run } = this.pace, was = this.name
    // 切り替えは二つの歩様の速さの中ほど。行きと帰りで少しずらし、境目でばたつかせない
    const a = (walk + trot) / 2 * (was === 'walk' || was === 'idle' ? 1.08 : 0.92), b = Math.min((trot + run) / 2, trot * 2) * (was === 'run' ? 0.88 : 1.08)
    const gait = s < (was === 'idle' ? 0.05 : 0.03) && want < 0.05 ? 'idle' : s < a ? 'walk' : s < b ? 'trot' : 'run'
    if (gait !== was) this.#fade(gait, 0.2)
    if (gait !== 'idle') this.now.setEffectiveTimeScale(clamp(s / this.pace[gait], 0.4, 2.2))
  }

  /** 骨へ足す動き。アニメの値を控えておき、次のコマの前に必ず戻す。 */
  #keep(b) { if (!this.saved.has(b)) this.saved.set(b, [b.quaternion.clone(), b.position.clone()]) }
  #bend(name, pitch, yaw, roll = 0) {
    const b = this.bones[name]
    this.#keep(b)
    b.quaternion.multiply(Figaro.q.setFromEuler(Figaro.e.set(pitch, yaw, roll, 'YXZ')))
  }

  update(dt) {
    dt = Math.min(dt, 0.1)
    if (!(dt > 0)) return
    this.time += dt
    for (const [b, [q, p]] of this.saved) { b.quaternion.copy(q); b.position.copy(p) }
    this.saved.clear()
    this.faces.forEach((m, i) => { m.morphTargetInfluences[0] = m.morphTargetInfluences[1] = this.lidded[i] })
    if (this.fluff.x !== this.winter) { this.fluff.step(this.winter, dt); if (Math.abs(this.fluff.x - this.winter) < 1e-3 && Math.abs(this.fluff.v) < 1e-3) this.fluff.x = this.winter }
    if (this.part) this.#act()
    else {
      if (this.linger > 0 && this.queue.length && (this.linger -= dt) <= 0) this.#next()
      this.#walk(dt); this.mixer.update(dt)
    }
    this.#wear()      // 動きのデータは座りの形も持つので、毛の季節は毎回あとから入れる
    const o = this.object, B = this.bones, awake = this.pose !== 'sleep' && this.settles !== 'sleep' || this.name === 'sleep_out'

    // 跳躍：クリップの高さに、頼まれた高さと距離を合わせる
    if (this.air.on) {
      const { air: [t0, t2], height: H } = this.jump, T = t2 - t0, t = this.now.time, k = Math.sqrt(H / this.leap.height)
      const fly = t > t0 && t < t0 + T
      this.now.setEffectiveTimeScale(fly ? k : 1)   // 滞空時間は高さの平方根に比例する
      if (fly) {
        const hop = 4 * ((t - t0) / T) * (1 - (t - t0) / T)
        this.#keep(B.hips)
        B.hips.position.y += (this.leap.height - H) * hop
        const v = this.leap.distance / T * k * o.scale.x
        o.position.x += Math.sin(o.rotation.y) * v * dt; o.position.z += Math.cos(o.rotation.y) * v * dt
      }
    }

    // 椅子から降りる・その場で向きを変える：動作に合わせて、原点と向きを移す
    const go = !this.part && (this.name === 'hop_off' ? this.off : this.turns[this.name])
    if (go) {
      const u = THREE.MathUtils.smoothstep(this.now.time, ...go.shift), d = u - this.gone, [x, z] = go.move ?? [0, go.ahead], y0 = o.rotation.y - rad(go.turn ?? 0) * this.gone
      this.gone = u
      o.position.x += (Math.cos(y0) * x + Math.sin(y0) * z) * d * o.scale.x; o.position.z += (Math.cos(y0) * z - Math.sin(y0) * x) * d * o.scale.x
      o.position.y -= (go.drop ?? 0) * d * o.scale.x
      o.rotation.y += rad(go.turn ?? 0) * d
    }

    // 体を曲がる方へしならせる
    const w = this.turn.x
    if (Math.abs(w) > 0.01) for (const n of ['spine1', 'spine2', 'chest']) this.#bend(n, 0, w * 0.055)

    // 視線：目が先に飛び、首と頭が追いかける
    o.updateMatrixWorld(true)
    let yaw = w * 0.16, pitch = 0
    const can = awake && !/groom|sleep|stretch|jump|hop_off|turn|yawn/.test(this.name)
    // ときどき自分から、見ている人の方を見る
    const M = this.meet
    if (this.viewer && can && !this.look && this.speed.x < 0.05) {
      if (M.glance > 0) M.glance -= dt
      else if ((M.next -= dt) < 0) { M.glance = 2.5 + Math.random() * 2.5; M.next = 4 + Math.random() * 7 }
    } else M.glance = 0
    const look = this.look ?? (M.glance > 0 ? this.viewer : null)
    if (look && can) {
      const h = Figaro.v.setFromMatrixPosition(B.head.matrixWorld), d = Figaro.u.copy(look).sub(h)
      let a = Math.atan2(d.x, d.z) - o.rotation.y
      a = Math.atan2(Math.sin(a), Math.cos(a))
      if (Math.abs(a) < 2.3) { yaw = clamp(a, -1.25, 1.25); pitch = clamp(Math.atan2(d.y, Math.hypot(d.x, d.z)), -0.75, 0.75) }
    } else if (can) { yaw += 0.16 * Math.sin(this.time * 0.37) * Math.sin(this.time * 0.23 + 1); pitch += 0.05 * Math.sin(this.time * 0.31) }
    const hy = this.gaze.yaw.step(yaw, dt), hp = this.gaze.pitch.step(pitch, dt)
    this.#bend('neck1', -hp * 0.2, hy * 0.25); this.#bend('neck2', -hp * 0.2, hy * 0.3); this.#bend('head', -hp * 0.55, hy * 0.42, -hy * 0.05)
    const pet = this.petted
    if (pet?.strength > 0.01 && can) this.#bend('head', -0.20 * pet.strength, 0.13 * pet.strength * pet.side, -0.24 * pet.strength * pet.side)
    const dart = 0.05 * Math.sin(Math.floor(this.time * 0.9) * 12.9898)
    const ey = this.gaze.eye.step(clamp((yaw - hy) * 0.5 + (look ? 0 : dart * 0.5), -0.13, 0.13), dt)
    const ep = this.gaze.eyeUp.step(clamp((pitch - hp) * 0.5, -0.1, 0.1), dt)

    // まばたき
    const L = this.lid
    L.t += dt / L.slow
    if ((L.at -= dt) < 0) { L.at = 2.5 + Math.random() * 5; if (L.t > 1) { L.t = 0; L.slow = Math.random() < 0.15 && this.speed.x < 0.05 ? 5 : 1 } }
    const shut = L.t < 0.07 ? L.t / 0.07 : L.t < 0.10 ? 1 : clamp(1 - (L.t - 0.10) / 0.13, 0, 1)
    this.faces.forEach((m, i) => {
      const k = this.lidded[i] = m.morphTargetInfluences[0]
      // くつろいでいるほど、まぶたがわずかに下がる
      const ease = (/^lie/.test(this.pose) ? 0.24 : this.pose === 'sit' ? 0.13 : 0.08) * (1 - this.excite)
      m.morphTargetInfluences[0] = m.morphTargetInfluences[1] = Math.max(k, ease, 0.96 * (pet?.strength ?? 0), shut * shut * (3 - 2 * shut))
    })
    const closed = this.faces[0].morphTargetInfluences[0]
    for (const n of ['eyeL', 'eyeR']) { this.#bend(n, -ep, ey); B[n].position.z -= 0.0022 * closed }   // 閉じる間は眼球がわずかに引く
    // 目が合う：両目の向きが見る人へ 10 度以内で 0.25 秒続いたら、瞳が一瞬ぱっと開いて、すぐ戻る
    let near = false
    if (this.viewer && can && closed < 0.5) {
      const e = Figaro.v.setFromMatrixPosition(B.head.matrixWorld), to = Figaro.u.copy(this.viewer).sub(e), far = to.length()
      B.head.updateWorldMatrix(true, true)
      const f = e.set(0, 0, 1).applyQuaternion(B.eyeL.getWorldQuaternion(Figaro.q))
      near = far < 4 * o.scale.x && f.angleTo(to) < 0.175
    }
    if (near) M.on += dt; else { M.off += dt; if (M.off > 0.3) M.on = 0 }
    if (near && M.on > 0.25 && M.off > 1.5) { M.age = 0; M.blink = Math.random() < 0.35 ? 1.9 : 0; this.#emit('eyecontact', this.viewer) }
    if (near && M.on > 0.25) M.off = 0
    M.age += dt
    if (M.blink && M.age > M.blink) { M.blink = 0; if (near) this.blink(6) }
    const flash = M.age < 0.16 ? 1 : Math.exp(-(M.age - 0.16) / 0.14)
    this.pupil.w = M.age < 0.16 ? 34 : 18
    this.iris(clamp(this.pupil.step(clamp(this.adapt(dt) + this.excite * 0.6 + flash * 0.55, 0, 1), dt), 0, 1))

    // 耳：ときどき片方だけぴくりと動く
    const E = this.twitch
    if ((E.at -= dt) < 0) { E.at = 1.5 + Math.random() * 5; Math.random() < 0.5 ? this.earL.v += 9 : this.earR.v += 9 }
    this.#bend('earL', 0, this.earL.step(-this.excite * 0.1 + hy * 0.12, dt)); this.#bend('earR', 0, -this.earR.step(-this.excite * 0.1 - hy * 0.12, dt))

    // 尾と毛の慣性
    for (const b of this.tail.b) this.#keep(b)
    const calm = /^(lie|sleep)/.test(this.pose) || this.name === 'jump' || this.name === 'hop_off' ? 0.15 : this.name === 'trot' || this.name === 'run' ? 0.2 : this.name === 'walk' ? 0.5 : 1.7
    this.tail.life = damp(this.tail.life ?? calm, calm, 2, dt)
    this.tense = damp(this.tense ?? 0, this.name === 'run' ? 1.6 : this.name === 'jump' || this.name === 'hop_off' || this.name === 'trot' ? 1 : 0, 6, dt)      // 走りでは尾に力が入り、付け根から波を送る
    this.hush = damp(this.hush ?? 0, this.name === 'walk' ? 0.8 * clamp((this.speed.x / o.scale.x / this.pace.walk - 1.05) / 0.25, 0, 1) : this.name === 'trot' ? 0.8 : 0, 4, dt)
    this.hold = damp(this.hold ?? 0, this.name === 'run' || this.name === 'trot' ? 1 : this.hush, 5, dt)
    // 椅子や箱の中など、狭い所（nook）で座る・寝る時は、尾を体に沿わせる
    this.hug = damp(this.hug ?? 0, this.nook && this.pose !== 'idle' ? 1 : 0, 6, dt)
    this.tail.step(dt, o.getWorldPosition(Figaro.u).y, o.scale.x, this.tail.life, this.tense, this.hush, o.quaternion, this.hold, this.hug * this.#seated(), this.nook && ((p) => this.nook(p, this.hug)))
    this.#fur(dt)
  }

  #fur(dt) {
    const S = this.sway, c = Figaro.v.setFromMatrixPosition(this.bones.chest.matrixWorld)
    if (!S.p || c.distanceTo(S.p) > 0.5) { S.p = c.clone(); S.v.set(0, 0, 0) }
    const v = Figaro.u.copy(c).sub(S.p).divideScalar(dt)
    // 毛先は体の速度に遅れる。体の向きに直してから渡す
    v.applyAxisAngle(Figaro.up, -this.object.rotation.y)
    const g = (a) => clamp(-0.011 * a, -0.014, 0.014)
    furTime.value = this.time
    furLag.value.set(S.x.step(g(v.x), dt), S.y.step(g(v.y), dt), S.z.step(g(v.z), dt))
    S.p.copy(c)
  }
}

/** 気まま：放っておくと、歩く・座る・毛づくろい・寝るを自分で選ぶ。whim.update(dt) を毎コマ呼ぶ。 */
export class Whim {
  constructor(cat, { radius = 1, home = new V3() } = {}) { Object.assign(this, { cat, radius, home, wait: 2.5 }); cat.on('arrive', () => { this.wait = 0.6 + Math.random() * 1.5; this.came = true }) }
  /** 人が頼んだあとは、しばらく従う。 */
  hold(seconds = 14) { this.wait = seconds }
  update(dt) {
    const c = this.cat
    if (c.goal || c.want || c.queue.length || !LOOP[c.name] || (this.wait -= dt) > 0) return
    const r = Math.random(), roam = () => { const a = Math.random() * 6.283, d = this.radius * Math.sqrt(Math.random()); c.goTo(Figaro.v.set(this.home.x + Math.cos(a) * d, 0, this.home.z + Math.sin(a) * d)) }
    this.wait = 5 + Math.random() * 6
    if (c.pose === 'idle') { if (this.came && r < 0.75) c.play('sit'); else if (r < 0.12) c.play('stretch'); else roam(); this.came = false }
    else if (c.pose === 'sit') { if (r < 0.30) c.play('groom'); else if (r < 0.40) c.play('yawn'); else if (r < 0.60) c.play('lie'); else if (r < 0.7) c.blink(5); else roam() }
    else if (/^lie/.test(c.pose)) { if (r < 0.2) c.play('yawn'); else if (r < 0.5) { c.play('sleep'); this.wait = 16 + Math.random() * 14 } else if (r < 0.65) c.blink(6); else if (r < 0.8) c.play('sit'); else roam() }
    else { c.play(r < 0.5 ? 'lie' : 'stretch') }
  }
}
Figaro.q = new Q4(); Figaro.e = new THREE.Euler(); Figaro.v = new V3(); Figaro.u = new V3(); Figaro.w = new V3(); Figaro.n = new V3(); Figaro.m = new V3(); Figaro.up = new V3(0, 1, 0)
