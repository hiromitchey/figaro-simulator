// 配信用に小さくする。見た目と動きは変えず、置き方と桁だけを整える。
//   npm i meshoptimizer
//   node pack.mjs 入力.glb 出力 [動作 動作 …]     （動作を省くと全部のこす。出力が .glb 以外なら gzip もかける）
// ・使わない動作を抜く　・位置は 0.07mm、回転は 0.003°まで丸める　・EXT_meshopt_compression で縮める
// ・毛を8組に分けて並べ、先頭から何割か描くだけで、どこも同じ割合で薄くなるようにする（figaro.js の detail）
import { readFileSync, writeFileSync } from 'node:fs'
import { gzipSync } from 'node:zlib'
import { MeshoptEncoder as E } from 'meshoptimizer'
await E.ready
const [src, out, ...keep] = process.argv.slice(2)
const b = readFileSync(src), n = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + n)), bin = b.subarray(28 + n)
if (keep.length) {
  const lost = keep.filter((k) => !j.animations.some((a) => a.name === k))
  if (lost.length) throw new Error('ない動作：' + lost)
  j.animations = j.animations.filter((a) => keep.includes(a.name))
}
const TYPE = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }
const WIDE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }
const bytes = (i) => { const v = j.bufferViews[i], o = v.byteOffset ?? 0; return new Uint8Array(bin.subarray(o, o + v.byteLength)) }   // 写し
const views = [], used = [], parts = []
let size = 0, plain = 0
function put(data) { const at = size; parts.push(data); size += data.length; const pad = -size & 3; if (pad) { parts.push(new Uint8Array(pad)); size += pad } return at }
function view(data, extra = {}, mode, stride) {
  const at = plain; plain += data.length + (-data.length & 3)
  if (!mode) views.push({ ...extra, buffer: 0, byteOffset: put(data), byteLength: data.length })
  else {
    const count = data.length / stride, z = E.encodeGltfBuffer(data, count, stride, mode)
    views.push({ ...extra, buffer: 1, byteOffset: at, byteLength: data.length, extensions: { EXT_meshopt_compression: { buffer: 0, byteOffset: put(z), byteLength: z.length, byteStride: stride, count, mode } } })
  }
  return views.length - 1
}
const seen = new Map()
function acc(i, job = {}) {
  if (i === undefined) return i
  if (seen.has(i)) return seen.get(i)
  const a = structuredClone(j.accessors[i])
  if (a.sparse) for (const h of [a.sparse.indices, a.sparse.values]) h.bufferView = view(bytes(h.bufferView))
  if (a.bufferView !== undefined) {
    const old = j.bufferViews[a.bufferView], T = TYPE[a.componentType], w = WIDE[a.type]
    let data = bytes(a.bufferView)
    if (a.byteOffset) throw new Error('まとめ置きの表は未対応')
    let el = new T(data.buffer, 0, data.length / T.BYTES_PER_ELEMENT)
    const extra = old.target ? { target: old.target } : {}
    if (job.kind === 'index') a.bufferView = view(data = job.sort ? bytesOf(job.sort(el)) : data, extra, 'TRIANGLES', T.BYTES_PER_ELEMENT)
    else if (job.kind === 'vertex') {
      if (job.round) for (let k = 0; k < el.length; k++) el[k] = job.round(el[k])
      const stride = old.byteStride ?? w * T.BYTES_PER_ELEMENT
      a.bufferView = view(data, { ...extra, byteStride: stride }, 'ATTRIBUTES', stride)
    } else if (job.kind === 'turn' && a.componentType === 5126) {
      const q = Int16Array.from(el, (x) => Math.round(Math.max(-1, Math.min(1, x)) * 32767))
      a.componentType = 5122; a.normalized = true; delete a.min; delete a.max
      a.bufferView = view(bytesOf(q), {}, 'ATTRIBUTES', 8)
    } else if (job.kind === 'move' && a.componentType === 5126) {
      const u = Float32Array.from(el, (x) => Math.round(x * 131072) / 131072)
      a.bufferView = view(bytesOf(u), {}, 'ATTRIBUTES', w * 4)
    } else a.bufferView = view(data, extra)
  }
  used.push(a); seen.set(i, used.length - 1)
  return used.length - 1
}
const bytesOf = (t) => new Uint8Array(t.buffer, t.byteOffset, t.byteLength)
/**
 * 房（つながった三角形）を、間引いても薄い所ができない順に並べる。
 * まわりの毛の量が「はじめの何割残っているか」を房ごとに持ち、いちばん多く残っている所から1房ずつ抜く。抜いた順の逆が描く順。
 * 無作為に抜くと、半分にした時に運悪く薄い所ができ、地肌が渦のように見える。
 */
function tufts(ix, at) {
  const m = ix.reduce((x, y) => Math.max(x, y), 0) + 1, up = Uint32Array.from({ length: m }, (_, i) => i)
  const root = (i) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i }
  for (let i = 0; i < ix.length; i += 3) { const r = root(ix[i]); up[root(ix[i + 1])] = r; up[root(ix[i + 2])] = r }
  const id = new Map(), tri = []
  for (let i = 0; i < ix.length; i += 3) { const r = root(ix[i]); if (!id.has(r)) { id.set(r, tri.length); tri.push([]) } tri[id.get(r)].push(i) }
  // 房ごとに、根元側と毛先側の2点と、面積
  const N = tri.length, dot = new Float32Array(N * 6), area = new Float32Array(N), R = 20
  tri.forEach((l, k) => {
    l.forEach((i, o) => {
      const [a, b, c] = [at(ix[i]), at(ix[i + 1]), at(ix[i + 2])], u = b.map((v, d) => v - a[d]), w = c.map((v, d) => v - a[d])
      area[k] += Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]) / 2
      const half = o * 2 < l.length ? 0 : 3
      for (let d = 0; d < 3; d++) dot[k * 6 + half + d] += (a[d] + b[d] + c[d]) / 3
    })
    const h = Math.ceil(l.length / 2)
    for (let d = 0; d < 3; d++) { dot[k * 6 + d] /= h; if (l.length > h) dot[k * 6 + 3 + d] /= l.length - h; else dot[k * 6 + 3 + d] = dot[k * 6 + d] }
  })
  const cell = new Map(), key = (x, y, z) => (x + 512) * 1048576 + (y + 512) * 1024 + z + 512
  const box = (q) => [0, 1, 2].map((d) => Math.floor(dot[q * 3 + d] / R))
  for (let q = 0; q < N * 2; q++) { const c = key(...box(q)); cell.has(c) ? cell.get(c).push(q) : cell.set(c, [q]) }
  const near = (k, f) => {
    for (const q of [k * 2, k * 2 + 1]) {
      const [x, y, z] = box(q)
      for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) for (const o of cell.get(key(x + a, y + b, z + c)) ?? []) {
        const d = Math.hypot(dot[q * 3] - dot[o * 3], dot[q * 3 + 1] - dot[o * 3 + 1], dot[q * 3 + 2] - dot[o * 3 + 2])
        if (d < R) f(o >> 1, (1 - d / R) ** 2)
      }
    }
  }
  const all = new Float64Array(N), now = new Float64Array(N), gone = new Uint8Array(N)
  for (let k = 0; k < N; k++) near(k, (o, w) => { if (o !== k) all[k] += w * area[o] })      // 自分は数えない。数えると、まばらに太い毛が生える胴から先に抜ける
  now.set(all)
  // 残りの割合は減る一方なので、取り出した時に古い値なら入れ直せばよい
  const heap = [], val = []
  const push = (k, v) => { let i = heap.length; heap.push(k); val.push(v); while (i) { const p = (i - 1) >> 1; if (val[p] >= v) break; heap[i] = heap[p]; val[i] = val[p]; i = p } heap[i] = k; val[i] = v }
  const pop = () => {
    const k = heap[0], v = val[0], lk = heap.pop(), lv = val.pop(), n = heap.length
    if (n) { let i = 0; for (;;) { let c = 2 * i + 1; if (c >= n) break; if (c + 1 < n && val[c + 1] > val[c]) c++; if (val[c] <= lv) break; heap[i] = heap[c]; val[i] = val[c]; i = c } heap[i] = lk; val[i] = lv }
    return [k, v]
  }
  const shake = (k) => ((Math.imul(k + 1, 2654435761) >>> 0) / 4294967296) * 0.02      // 同じ割合どうしの順番をばらす
  for (let k = 0; k < N; k++) push(k, 1 + shake(k))
  const off = []
  while (heap.length) {
    const [k, v] = pop(), r = now[k] / Math.max(all[k], 1e-6) + shake(k)
    if (r < v - 1e-6) { push(k, r); continue }
    gone[k] = 1; off.push(k); near(k, (o, w) => { if (!gone[o]) now[o] -= w * area[k] })
  }
  off.reverse()
  // 8組に切り、組の中は元の並びに戻す（よく縮む）
  const lots = Array.from({ length: 8 }, () => []); let n = 0
  for (const k of off) { lots[Math.min(7, Math.floor(n * 8 / (ix.length / 3)))].push(...tri[k]); n += tri[k].length }
  // 半分にした時の、場所ごとの残りの割合（少ない方から1%と、多い方から1%）
  { const on = new Uint8Array(N); let t = 0; for (const k of off) { if (t >= ix.length / 6) break; on[k] = 1; t += tri[k].length }
    const q = []; for (let k = 0; k < N; k += 7) { let a = 0, b = 0; near(k, (o, w) => { b += w * area[o]; if (on[o]) a += w * area[o] }); q.push(a / b) }
    q.sort((a, b) => a - b); console.log('半分の時の残り', q[Math.floor(q.length * .01)].toFixed(2), q[q.length >> 1].toFixed(2), q[Math.floor(q.length * .99)].toFixed(2)) }
  console.log('房', N, '組', lots.map((l) => l.length).join(' '))
  return ix.constructor.from(lots.flatMap((l) => l.sort((a, b) => a - b).flatMap((i) => [ix[i], ix[i + 1], ix[i + 2]])))
}
// 位置は節の行列で縮めてあるので、いちばん細かい桁を落とす
for (const m of j.meshes) for (const p of m.primitives) {
  const fur = j.materials[p.material].name === 'fur'
  // 毛の位置を mm で読む（1単位 = 0.02mm）
  const pa = j.accessors[p.attributes.POSITION], pv = new TYPE[pa.componentType](bytes(pa.bufferView).buffer), ps = (j.bufferViews[pa.bufferView].byteStride ?? 3 * pv.BYTES_PER_ELEMENT) / pv.BYTES_PER_ELEMENT
  const at = (i) => [pv[i * ps] * 0.02, pv[i * ps + 1] * 0.02, pv[i * ps + 2] * 0.02]
  p.indices = acc(p.indices, { kind: 'index', sort: fur && ((ix) => tufts(ix, at)) })
  const fine = (k) => (fur && k === 'POSITION' ? (x) => Math.round(x / 4) * 4 : fur && k === 'COLOR_0' ? (x) => Math.min(65535, Math.round(x / 128) * 128) : undefined)
  for (const t of [p.attributes, ...(p.targets ?? [])]) for (const k in t) t[k] = acc(t[k], { kind: 'vertex', round: fine(k) })
}
for (const s of j.skins) s.inverseBindMatrices = acc(s.inverseBindMatrices)
for (const a of j.animations) {
  const path = new Map(a.channels.map((c) => [c.sampler, c.target.path]))
  a.samplers.forEach((s, i) => { s.input = acc(s.input); s.output = acc(s.output, { kind: path.get(i) === 'rotation' ? 'turn' : 'move' }) })
}
for (const im of j.images) im.bufferView = view(bytes(im.bufferView))
j.accessors = used; j.bufferViews = views
j.buffers = [{ byteLength: size }, { byteLength: plain, extensions: { EXT_meshopt_compression: { fallback: true } } }]
for (const k of ['extensionsUsed', 'extensionsRequired']) j[k] = [...new Set([...(j[k] ?? []), 'EXT_meshopt_compression'])]
let t = Buffer.from(JSON.stringify(j)); t = Buffer.concat([t, Buffer.alloc(-t.length & 3, 32)])
const head = Buffer.alloc(20), mid = Buffer.alloc(8)
head.write('glTF'); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + t.length + size, 8); head.writeUInt32LE(t.length, 12); head.write('JSON', 16)
mid.writeUInt32LE(size, 0); mid.write('BIN\0', 4)
const glb = Buffer.concat([head, t, mid, ...parts]), z = out.endsWith('.glb') ? glb : gzipSync(glb, { level: 9 })
writeFileSync(out, z)
console.log(out, (b.length / 1e6).toFixed(2), '→', (glb.length / 1e6).toFixed(2), z === glb ? '' : '→ gzip ' + (z.length / 1e6).toFixed(2), 'MB')
