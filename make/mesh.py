"""距離関数から網目を取り出し、目を切り抜き、耳・まぶた・眼球を作る。"""
import numpy as np
from skimage.measure import marching_cubes
import shape as S


def extract(fn, lo, hi, h):
    ax = [np.arange(a, b, h) for a, b in zip(lo, hi)]
    out = np.empty([len(a) for a in ax], np.float32)
    F, Z = np.meshgrid(ax[1], ax[2], indexing='ij')
    for i, x in enumerate(ax[0]):
        out[i] = fn(np.stack([np.full_like(F, x), F, Z], -1))
    v, t, _, _ = marching_cubes(out, 0, spacing=(h,) * 3)
    v = v + np.array(lo)
    # 面の向きを外向きにそろえる
    c = v[t]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    g = S.gradient(fn, c.mean(1)[::97])
    if (n[::97] * g).sum() < 0:
        t = t[:, ::-1]
    return v, t


def clip(v, t, val):
    """val>0 の側を残して三角形を切る。"""
    v = list(map(tuple, v))
    s = val > 0
    n = s[t].sum(1)
    out = [tuple(x) for x in t[n == 3]]
    cache = {}

    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in cache:
            w = val[a] / (val[a] - val[b])
            v.append(tuple(np.array(v[a]) + w * (np.array(v[b]) - np.array(v[a]))))
            cache[k] = len(v) - 1
        return cache[k]

    for f in t[(n > 0) & (n < 3)]:
        f = list(f)
        if s[f].sum() == 1:
            while not s[f[0]]:
                f = f[1:] + f[:1]
            out.append((f[0], cut(f[0], f[1]), cut(f[0], f[2])))
        else:
            while s[f[0]]:
                f = f[1:] + f[:1]
            a, b = cut(f[1], f[0]), cut(f[2], f[0])
            out += [(f[1], f[2], a), (f[2], b, a)]
    v, t = np.array(v), np.array(out)
    return compact(v, t)


def compact(v, t, *extra):
    u, i = np.unique(t, return_inverse=True)
    r = (v[u], i.reshape(t.shape))
    return r + tuple(e[u] for e in extra) if extra else r


def decimate(v, t, target):
    """Blenderの縮約で三角形を減らす。"""
    import bpy
    m = bpy.data.meshes.new('d')
    m.from_pydata(v.tolist(), [], t.tolist())
    m.validate()
    o = bpy.data.objects.new('d', m)
    bpy.context.collection.objects.link(o)
    w = o.modifiers.new('w', 'WELD'); w.merge_threshold = 0.02
    d = o.modifiers.new('d', 'DECIMATE'); d.ratio = min(1, target / len(t)); d.use_symmetry = False
    o.modifiers.new('t', 'TRIANGULATE')
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    a = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get('co', a)
    b = np.empty(len(e.polygons) * 3, np.int32); e.polygons.foreach_get('vertices', b)
    a, b = a.reshape(-1, 3).astype(float), b.reshape(-1, 3).astype(int)
    bpy.data.objects.remove(o)
    return a, b


def normals(v, t):
    c = v[t]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    o = np.zeros_like(v)
    for i in range(3):
        np.add.at(o, t[:, i], n)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)


def loops(t):
    """縁の辺をたどって輪にする。"""
    e = {}
    for a, b, c in t:
        for p, q in ((a, b), (b, c), (c, a)):
            e[(p, q)] = 1
    nxt = {p: q for (p, q) in e if (q, p) not in e}
    out = []
    while nxt:
        s = next(iter(nxt)); l = [s]; c = nxt.pop(s)
        while c != s and c in nxt:
            l.append(c); c = nxt.pop(c)
        out.append(l)
    return out


def lid_margin(v, t, side):
    """目の縁から眼球へ落ちるまぶたの厚み。"""
    eye = S.EYE * [side, 1, 1]
    for l in loops(t):
        p = v[l]
        if len(l) > 12 and np.linalg.norm(p.mean(0) - eye) < 16:
            break
    else:
        raise SystemExit('目の縁が見つからない')
    base = [np.array(l)]
    q = p - eye
    r = np.linalg.norm(q, axis=1, keepdims=True)
    new = []
    for k, rad in ((0.35, None), (1.0, S.EYE_R + 0.25)):
        # 目頭側は奥で球面に届くよう、中心へ寄せながら下ろす
        target = q.copy()
        for _ in range(12):
            target = target - S.eyeball(target)[:, None] * target / np.linalg.norm(target, axis=1, keepdims=True) * 0.9
        target = target * 0.985
        d = p + (eye + target - p) * k
        base.append(len(v) + sum(len(x) for x in new) + np.arange(len(l)))
        new.append(d)
    # 角膜の内側を虹彩の縁まで下りる壁。真横から見ても頭の中が透けない
    w = new[-1] - eye
    u = np.maximum(np.hypot(w[:, 0], w[:, 2]), 1e-6)
    w = np.c_[w[:, 0] / u * (LIMBUS + 0.5), np.full(len(w), np.sqrt(S.EYE_R**2 - LIMBUS**2) - 0.9), w[:, 2] / u * (LIMBUS + 0.5)]
    base.append(len(v) + sum(len(x) for x in new) + np.arange(len(l)))
    new.append(eye + w)
    v2 = np.vstack([v] + new)
    f = []
    n = len(l)
    for a, b in zip(base[:-1], base[1:]):
        for i in range(n):
            j = (i + 1) % n
            f += [(a[j], a[i], b[i]), (a[j], b[i], b[j])]
    return v2, np.vstack([t, f])


def grid(nu, nv, flip=False):
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing='ij')
    a = (i * nv + j).ravel(); b = a + nv; c = a + 1; d = b + 1
    f = np.vstack([np.c_[a, b, c], np.c_[b, d, c]])
    return f[:, ::-1] if flip else f


def ear(side, nu=19, nt=15):
    u = np.sin(np.linspace(-1, 1, nu) * np.pi / 2)
    t = np.linspace(0, 1, nt) ** 0.9
    U, T = np.meshgrid(u, t, indexing='ij')
    a, b = S.ear(U, T).reshape(-1, 3), S.ear(U, T, True).reshape(-1, 3)
    f = grid(nu, nt)
    n = normals(a, f)
    back = np.array([0.3, -0.9, 0.1])
    if (n @ back).mean() < 0:
        f = f[:, ::-1]
    v = np.vstack([a, b])
    k = len(a)
    tri = [f, f[:, ::-1] + k]
    rim = np.r_[np.arange(nt), [i * nt + nt - 1 for i in range(1, nu)], (nu - 1) * nt + np.arange(nt - 2, -1, -1)]
    e = np.c_[rim[:-1], rim[1:]]
    s = np.vstack([np.c_[e[:, 0], e[:, 1], e[:, 0] + k], np.c_[e[:, 1], e[:, 1] + k, e[:, 0] + k]])
    fe = {(x[i], x[(i + 1) % 3]) for x in f.tolist() for i in range(3)}
    if (int(e[0, 0]), int(e[0, 1])) in fe:
        s = s[:, ::-1]
    tri.append(s)
    tri = np.vstack(tri)
    inner = np.r_[np.zeros(k), np.ones(k)]
    uu, tt = np.tile(U.ravel(), 2), np.tile(T.ravel(), 2)
    v = v * [side, 1, 1]
    if side < 0:
        tri = tri[:, ::-1]
    return v, tri, inner, uu, tt


# --- 眼球：強膜・虹彩・瞳孔・角膜を実際の奥行きで作る ---------------------
LIMBUS, APEX = S.LIMBUS, S.APEX


def lathe(prof, seg):
    """prof: (半径, 前方) の列を前後軸のまわりに回す。"""
    prof = np.array(prof, float)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    p = np.stack([np.outer(prof[:, 0], np.cos(a)), np.repeat(prof[:, 1:], seg, 1), np.outer(prof[:, 0], np.sin(a))], -1)
    f = []
    for i in range(len(prof) - 1):
        for j in range(seg):
            k = (j + 1) % seg
            f += [(i * seg + j, i * seg + k, (i + 1) * seg + j), (i * seg + k, (i + 1) * seg + k, (i + 1) * seg + j)]
    p, f = p.reshape(-1, 3), np.array(f)
    c = p[f]; n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    if (n * c.mean(1)).sum() < 0:
        f = f[:, ::-1]
    return p, f


def pupil_edge(a, open_):
    """瞳孔の縁。上は丸く、下はやや尖る縦長。open_: 0細い 0.5写真の開き 1丸い"""
    w = np.interp(open_, [0, 0.5, 1], [0.085, 0.46, 0.80])
    h = np.interp(open_, [0, 0.5, 1], [0.80, 0.68, 0.84])
    c, s = np.cos(a), np.sin(a)
    sharp = np.interp(open_, [0, 0.5, 1], [1.7, 1.18, 1.0])
    x = np.sign(c) * np.abs(c) ** np.where(s < 0, sharp, np.interp(open_, [0, 0.5, 1], [1.5, 1.0, 1.0])) * w
    return np.stack([x, s * h], -1) * LIMBUS


def third_eyelid(side):
    """瞬膜。目頭の下から眼球にかぶさる薄い膜。戻り値は頭の座標の頂点・面と、縁からの幅（mm）。"""
    a = np.radians(np.linspace(95, 300, 34))
    d = np.stack([np.cos(a), np.sin(a)], -1)          # 左目で見た向き。-x が目頭
    c, r = np.array([1.6, 1.1]), 9.6                   # 縁は虹彩に沿う弧
    b = d @ c
    r0 = b + np.sqrt(b**2 - c @ c + r**2)
    w = np.array([0, 0.35, 0.8, 1.6, 2.8, 4.2])
    rr = np.minimum(r0[:, None] + w, 11.3)
    x, z = d[:, :1] * rr, d[:, 1:] * rr
    f = np.linspace(-2, 16, 700)
    s = S.eyeball(np.stack(np.broadcast_arrays(x[..., None], f, z[..., None]), -1)) - 0.30
    k = s.shape[-1] - 1 - np.argmax((s < 0)[..., ::-1], -1)
    v = np.stack([x, np.where((s < 0).any(-1), f[k], 0), z], -1)
    v[:, 0, 1] -= 0.35                                 # 縁は角膜へ密着
    n, m = len(a), len(w)
    i = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    t = np.vstack([np.c_[i, i + 1, i + m], np.c_[i + 1, i + m + 1, i + m]])
    v = (v.reshape(-1, 3) + S.EYE) * [side, 1, 1]
    if (normals(v, t)[:, 1].mean() < 0):
        t = t[:, ::-1]
    return v, t, np.tile(w, n)


def eye_parts(seg=48):
    R0 = S.EYE_R
    z0 = np.sqrt(R0**2 - LIMBUS**2)
    th = np.linspace(np.arcsin(LIMBUS / R0), np.radians(125), 12)
    sclera = lathe([(R0 * np.sin(t), R0 * np.cos(t)) for t in th], seg)
    # 虹彩：縁で強膜に付き、瞳孔へ向かってわずかに前へ出る円盤
    a = np.linspace(0, 2 * np.pi, seg + 1)
    rings = np.linspace(0, 1, 6)

    def iris(o):
        e = pupil_edge(a, o)
        rim = np.stack([np.cos(a), np.sin(a)], -1) * (LIMBUS + 0.05)
        p = np.stack([e + (rim - e) * r for r in rings], 0)
        f = z0 - 0.05 + 0.75 * (1 - np.linalg.norm(p, axis=-1) / LIMBUS)
        return np.stack([p[..., 0], f, p[..., 1]], -1).reshape(-1, 3)

    iv = {o: iris(o) for o in (0, 0.5, 1)}
    uv = np.stack(np.meshgrid(rings, a / (2 * np.pi), indexing='ij'), -1).reshape(-1, 2)[:, ::-1]
    f = grid(6, seg + 1)
    if normals(iv[0.5], f)[:, 1].mean() < 0:
        f = f[:, ::-1]
    # 瞳孔の奥の暗がり
    pit = lathe([(0.01, z0 - 2.2), (LIMBUS * 0.98, z0 - 0.6)], 24)
    if normals(*pit)[:, 1].mean() < 0:
        pit = (pit[0], pit[1][:, ::-1])
    sag = APEX - z0
    rc = (LIMBUS**2 + sag**2) / (2 * sag)
    ph = np.linspace(0.001, np.arcsin(min(1, LIMBUS / rc)), 12)
    cornea = lathe([(rc * np.sin(t), APEX - rc + rc * np.cos(t)) for t in ph], seg)
    return dict(sclera=sclera, iris=(iv, f, uv), pit=pit, cornea=cornea)


# --- 口 -------------------------------------------------------------
CORNER = -11.0      # 口角の前後位置（頭の座標）。横顔では目尻の真下、鼻先から頭の長さの4〜5割奥まで裂けている


def jaw_share(q, side=0):
    """皮膚が下顎につられる割合。口角より前は唇の線で上下にはっきり分かれ、後ろの頬はなだらかに伸びる。side：切り口の点が上(+1)か下(-1)か。"""
    u = S.lipline(q[:, 0]) - q[:, 2]
    low = np.where(np.asarray(side) == 0, u > 0, np.asarray(side) < 0)
    cheek = S.smooth(u, -5.5, 14.5)      # 口角は上顎寄り。上唇は牙から後ろへほぼまっすぐ走り、口角で折れて下唇へ降りる
    k = (1 - (1 - np.clip((q[:, 1] - CORNER + 1) / 20, 0, 1)) ** 2) ** 0.62      # 長くなだらかに分けると、開いた唇が横から見てCの字になる
    neck = (q[:, 1] + S.HEAD[1] - 188) * 0.7 + (q[:, 2] + S.HEAD[2] - 278) * 0.7      # 体の皮との継ぎ目では 0。口を開けても喉が裂けない
    return (cheek * (1 - k) + low * k) * S.smooth(q[:, 1], -34, -10) * S.smooth(neck, 5, 17)      # 喉の側は rig.throat が引き継ぐ


def refine(v, t, near, size):
    """near が真の点どうしを結ぶ、size より長い辺を二つに割る。隣の三角形とも食い違わない。"""
    v = list(map(tuple, v)); mid = {}
    P, ok = np.array(v), np.asarray(near)

    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            if not (ok[a] and ok[b]) or np.linalg.norm(P[a] - P[b]) <= size:
                mid[k] = -1
            else:
                mid[k] = len(v); v.append(tuple((P[a] + P[b]) / 2))
        return mid[k]
    out = []
    for a, b, c in t:
        x, y, z = m(a, b), m(b, c), m(c, a); n = (x >= 0) + (y >= 0) + (z >= 0)
        if n == 0:
            out.append((a, b, c)); continue
        if n == 3:
            out += [(a, x, z), (x, b, y), (z, y, c), (x, y, z)]; continue
        while not (x >= 0 and (n == 1 or y >= 0)):      # 割る辺が先頭に来るよう回す
            a, b, c, x, y, z = b, c, a, y, z, x
        out += [(a, x, c), (x, b, c)] if n == 1 else [(x, b, y), (a, x, y), (a, y, c)]
    return np.array(v), np.array(out)


def lips(v, t):
    """唇の線で皮を上下に切り分ける。切り口の点は同じ場所に上下二つ。"""
    for size in (3.2, 1.6):      # 唇のふちは大きく動くので細かく
        v, t = refine(v, t, (np.abs(v[:, 2] - S.lipline(v[:, 0])) < 6) & (v[:, 1] > CORNER - 5), size)
    s = v[:, 2] - S.lipline(v[:, 0]); s = np.where(np.abs(s) < 0.02, 0.02, s)
    a, ta = clip(v, t, s); b, tb = clip(v, t, -s)
    side = np.concatenate([np.ones(len(a), int), -np.ones(len(b), int)])
    return np.vstack([a, b]), np.vstack([ta, tb + len(a)]), side


def normals_welded(v, t):
    """同じ場所にある点の法線をそろえる（切り口に筋を出さない）。"""
    n = np.zeros_like(v); f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    _, k = np.unique(np.round(v, 3), axis=0, return_inverse=True); k = k.ravel()
    m = np.zeros((k.max() + 1, 3))
    for i in range(3):
        np.add.at(m, k[t[:, i]], f)
    n = m[k]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _facing(v, t, to):
    """面の表を点 to の側へ向ける。"""
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    return t if (n * (to - v[t].mean(1))).sum() > 0 else t[:, ::-1]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _grid(a, b):
    q = np.array([[i * b + k, (i + 1) * b + k, (i + 1) * b + k + 1, i * b + k + 1] for i in range(a - 1) for k in range(b - 1)])
    return np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def pads(q, side=0):
    """ひげ袋の重み（左, 右）。あくびで上唇ごと持ち上がる。下顎側にはかからない。"""
    q = np.asarray(q, float)
    up = np.where(np.asarray(side) == 0, S.smooth(q[:, 2] - S.lipline(q[:, 0]), -0.3, 0.3), np.asarray(side) > 0)
    d = ((np.abs(q[:, 0]) - 10.5) / 9.0) ** 2 + ((q[:, 2] + 25.5) / 8.5) ** 2 + (np.minimum(q[:, 1] - 12, 0) / 13.0) ** 2
    k = 0.95 * np.exp(-d) * up
    return k * S.smooth(q[:, 0], -2.5, 2.5), k * S.smooth(-q[:, 0], -2.5, 2.5)


def mouth(hv, side):
    """口の中：口蓋から喉、口の底までの一続きの袋、歯、舌。閉じている間は皮の内側に隠れる。返り値は（点, 面, 色, 下顎につられる割合, ひげ袋につられる割合）の列。"""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    lin = lambda *c: np.array(c, float)
    out = []
    e = hv[(side > 0) & (np.abs(hv[:, 2] - S.lipline(hv[:, 0])) < 0.06) & (hv[:, 1] > CORNER - 3)]
    e = e[np.argsort(np.arctan2(e[:, 0], e[:, 1] + 14))]
    e = e[np.r_[True, np.linalg.norm(np.diff(e, axis=0), axis=1) > 0.25]]
    front = lambda x: np.interp(x, e[:, 0], e[:, 1])      # 唇の前後位置
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]
    e = np.stack([np.interp(np.linspace(0, L[-1], 51), L, e[:, i]) for i in range(3)], 1)
    # 袋。列は唇に沿い、行は 上唇 → 口蓋 → 喉 → 口の底 → 下唇
    M_, s = 31, np.linspace(0, 1, 31)
    depth = np.sin(np.pi * s) ** 0.75
    C = np.c_[0.26 * e[:, 0], np.minimum(-24.0, e[:, 1] - 2), np.full(len(e), -30.5)]
    P = e[:, None] + (C - e)[:, None] * depth[None, :, None]
    room = S.smooth(e[:, 1], CORNER, 12)[:, None]
    P[:, :, 0] *= 1 - 0.16 * (1 - room) * np.sin(np.pi * s)[None]      # 頬の内側は皮より内へ
    P += _unit(C - e)[:, None] * (np.where(s < 0.5, 1.3, 2.8) * S.smooth(np.minimum(s, 1 - s), 0.0, 0.05))[None, :, None]      # 毛の根元が内側へ出ないよう、すぐ奥へ引く
    P[:, :, 2] += np.sin(2 * np.pi * s)[None] * np.where(s < 0.5, 1.6 + 6.0 * room, 1.2 + 3.4 * room)      # 口蓋は丸天井
    # 閉じている間に皮の外へのぞかないよう、ふち以外は必ず内側へ
    for _ in range(30):
        bad = S.head(P.reshape(-1, 3)).reshape(P.shape[:2]) > -(1.3 + 2.2 * (1 - S.smooth(e[:, 1], CORNER + 4, CORNER + 18)))[:, None] * S.smooth(np.minimum(s, 1 - s), 0.0, 0.04)[None] - 0.12
        if not bad.any():
            break
        P += bad[..., None] * _unit(np.array([0, -8.0, -30.0]) - P) * 0.3
    share = np.clip((s - 0.40) / 0.20, 0, 1); share = share * share * (3 - 2 * share)
    j0, j1 = jaw_share(e, 1), jaw_share(e, -1)
    deep_ = S.smooth(np.minimum(s, 1 - s), 0.0, 0.20)      # ふちは唇と一緒、奥は上顎か下顎と一緒。口角では頬の膜が上下に張る
    kj = (j0[:, None] * (1 - share) + j1[:, None] * share) * (1 - deep_) + share * deep_
    kp = np.stack(pads(e, 1), -1)[:, None] * (1 - S.smooth(s, 0.0, 0.12))[None, :, None]
    rim = np.minimum(s, 1 - s)
    lip, gum, deep = lin(.050, .026, .026), lin(.125, .024, .027), lin(.030, .004, .005)      # 写真では舌だけが明るく、頬の内側と奥はほとんど影
    a, b = S.smooth(rim, 0.015, np.where(s < 0.5, 0.05, 0.09))[:, None], S.smooth(rim, 0.27, 0.47)[:, None]
    col = np.broadcast_to((lip * (1 - a) + gum * a) * (1 - b) + deep * b, P.shape).copy()
    # 口蓋の横ひだ。前から奥へ7本ほど、中央で少し前へ弓なり
    x, f = P[:, :, 0], P[:, :, 1]
    fold = 0.5 + 0.5 * np.cos(2 * np.pi * (f + 0.035 * x**2) / 3.7)
    fold = fold * (s < 0.42) * S.smooth(rim, 0.06, 0.12)[None] * (1 - S.smooth(np.abs(x), 7, 11))
    col *= 1 - 0.38 * fold[..., None]; P[:, :, 2] += 0.35 * fold
    v = P.reshape(-1, 3); t = _grid(len(e), M_)
    up = np.tile(s < 0.5, len(e))[t].all(1)
    t = np.vstack([_facing(v, t[up], lin(0, 4, -60)), _facing(v, t[~up], lin(0, 4, 0))])
    # 口角の奥は頬の粘膜でふさぐ：両端の列の上半分と下半分を渡す
    for c in (0, len(e) - 1):
        r = c * M_ + np.arange(M_ // 2); o = c * M_ + M_ - 1 - np.arange(M_ // 2)
        t = np.vstack([t, _facing(v, np.vstack([np.c_[r[:-1], r[1:], o[1:]], np.c_[r[:-1], o[1:], o[:-1]]]), lin(0, 12, -30))])
    n = len(v); out.append((np.vstack([v, v]), np.vstack([t, t[:, ::-1] + n]), np.tile(col.reshape(-1, 3), (2, 1)), np.tile(kj.ravel(), 2), np.tile(kp.reshape(-1, 2), (2, 1))))      # 頬の内側は開くと折り返すので両面

    def surface(k):
        q = P[:, k].reshape(-1, 3); a, b = LinearNDInterpolator(q[:, :2], q[:, 2]), NearestNDInterpolator(q[:, :2], q[:, 2])
        return lambda x, f: float(b(x, f) if np.isnan(a(x, f)) else a(x, f))
    roof, floor = surface(s < 0.46), surface(s > 0.54)
    ivory, root = lin(.72, .64, .50), lin(.60, .30, .25)

    def tooth(x, f, r, h, back, low, flat=1.0, blunt=2.0):
        """歯ぐき（口蓋か口の底の面）から高さ h だけ出て、先が back だけ後ろへ反る歯。皮の外へ出ない所まで奥へ引く。"""
        k = np.sin(np.linspace(0, np.pi / 2, 8)); th = np.linspace(0, 2 * np.pi, 9)[:-1]
        for _ in range(24):
            z = floor(x, f) - 1.4 if low else roof(x, f) + 1.4
            tip = (z + 1.4 + h) if low else (z - 1.4 - h)
            ax = np.c_[np.full(8, x), f - back * k**2, z + (tip - z) * k]
            w = r * np.sqrt(np.clip(1 - k**blunt, 0, 1)) * (1 - 0.30 * k) + 0.05      # 先は丸い。針のように尖らせると怪物に見える
            v = (ax[:, None] + np.stack([np.cos(th)[None] * w[:, None], np.sin(th)[None] * w[:, None] * flat, np.zeros((8, 8))], -1)).reshape(-1, 3)
            if S.head(v).max() < -1.0:
                break
            f -= 0.4; h *= 0.98
        q = np.array([[i * 8 + a, i * 8 + (a + 1) % 8, (i + 1) * 8 + (a + 1) % 8, (i + 1) * 8 + a] for i in range(7) for a in range(8)])
        t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        if (n * (v[t].mean(1) - np.repeat(ax, 8, 0)[t].mean(1))).sum() < 0:
            t = t[:, ::-1]
        g = np.repeat(S.smooth(k, 0.10, 0.32), 8)[:, None]
        out.append((v, t, root * (1 - g) + ivory * g, np.full(len(v), float(low)), np.zeros((len(v), 2))))
    for sgn in (1, -1):
        tooth(sgn * 7.6, front(7.6) - 3.4, 1.65, 7.0, 1.3, 0, 1.15, 1.6)      # 上の犬歯
        tooth(sgn * 6.4, front(6.4) - 3.0, 1.4, 5.4, 0.7, 1, 1.15, 1.6)         # 下の犬歯（上の犬歯の前に入る）
        for x, f, r, h in ((9.2, 8.5, 1.1, 1.2), (10.4, 4.5, 1.7, 2.4), (11.2, 0.0, 1.8, 2.1)):       # 奥歯
            tooth(sgn * x, f, r, h, 0.3, 0, 1.6); tooth(sgn * (x - 0.6), f + 1.5, r * 0.9, h * 0.85, 0.2, 1, 1.6)
        for x in (0.85, 2.45, 3.95):      # 前歯
            tooth(sgn * x, front(x) - 2.4, 0.72, 1.2, 0.1, 0, 0.8, 4.0); tooth(sgn * x * 0.95, front(x) - 2.6, 0.64, 1.1, 0.1, 1, 0.8, 4.0)
    # 舌：喉の高い所から起き、口の底に沿って下の前歯まで届く長い帯。中央が浅い樋になり、先は丸く少し反る
    U, V_ = np.meshgrid(np.linspace(0, 1, 19), np.linspace(-1, 1, 11), indexing='ij')
    a, b = -22.0, front(0) - 3.6
    lz = S.lipline(np.array([0.0]))[0]
    half = (6.6 + 2.0 * S.smooth(U, 0.30, 0.75)) * np.sqrt(np.clip(1 - np.clip((U - 0.80) / 0.205, 0, 1) ** 2, 0, 1)) + 0.05
    wide = np.array([np.interp(f, *np.array([(y, np.linspace(0, 40, 161)[S.head(np.c_[np.linspace(0, 40, 161), np.full(161, y), np.full(161, lz)]) < -2.2].max(initial=0.05)) for y in np.linspace(-20, 24, 45)]).T) for f in a + (b - a) * U[:, 0]])      # 皮の内側に収まる幅
    half = np.minimum(half * 1.32, wide[:, None])
    z = lz - 1.0 + 11.0 * (1 - S.smooth(U, 0.0, 0.85)) + 3.2 * S.smooth(U, 0.84, 1.0) + 0.9 * V_**2 - 3.2 * V_**6
    v = np.stack([V_ * half, a + (b - a) * U, z], -1).reshape(-1, 3)
    c = lin(.29, .052, .060) * (0.16 + 0.84 * S.smooth(U, 0.05, 0.62))[..., None] * ((1 - 0.22 * np.exp(-(V_ / 0.12) ** 2)) * (1 - 0.35 * V_**4) * (1 + 0.10 * np.cos(U * 57) * np.cos(V_ * 9)))[..., None]      # 写真では毛の白さの4割ほどの暗い赤。縁は影、面は細かくざらつく
    out.append((v, _facing(v, _grid(19, 11), lin(0, 2, 10)), c.reshape(-1, 3), np.ones(len(v)), np.zeros((len(v), 2))))
    return out
