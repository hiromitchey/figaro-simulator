"""フィガロの体の形。単位はmm。x=猫の左、f=前、z=上。頭は両目の中点を原点に置く。

写真から測った比率（目の間隔42mm基準）と、成猫の骨格寸法をもとに、
滑らかにつなげた立体（距離関数）として全身を定義する。
"""
import numpy as np

HEAD = np.array([0.0, 238.0, 302.0])  # 立ち姿での頭（両目の中点）の位置 (x, f, z)
EYE = np.array([22.6, -12.6, 0.2])   # 眼球の中心
EYE_R = 11.2  # 白目の半径
LIMBUS = 9.3  # 角膜の縁の半径
APEX = 13.0   # 眼球の中心から角膜の頂点まで
_s = APEX - np.sqrt(EYE_R**2 - LIMBUS**2)
CORNEA_R = (LIMBUS**2 + _s**2) / (2 * _s)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def soft(x, k=8.0):
    """0 より下へ行かないよう、丸く止める。"""
    return k * np.logaddexp(0, x / k)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ellipsoid(p, c, r, pitch=0.0, yaw=0.0, power=2.0):
    """pitch は前が下がる向きを正とする。"""
    q = p - np.asarray(c, float)
    if yaw:
        s, co = np.sin(yaw), np.cos(yaw)
        q = np.stack([q[..., 0] * co - q[..., 1] * s, q[..., 0] * s + q[..., 1] * co, q[..., 2]], -1)
    if pitch:
        s, co = np.sin(pitch), np.cos(pitch)
        q = np.stack([q[..., 0], q[..., 1] * co - q[..., 2] * s, q[..., 1] * s + q[..., 2] * co], -1)
    r = np.asarray(r, float)
    u = np.abs(q) / r
    k0 = np.sum(u**power, -1) ** (1 / power)
    k1 = np.linalg.norm(q / r**2, axis=-1)
    return np.where(k1 > 1e-9, k0 * (k0 - 1) / np.maximum(k1, 1e-9), -r.min())


def capsule(p, a, b, ra, rb, flat=1.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    d = pa - h[..., None] * ba
    if flat != 1.0:
        d = d * np.array([1 / flat, 1, 1])
    return np.linalg.norm(d, axis=-1) - (ra + (rb - ra) * h)


def union(parts, k):
    out = parts[0]
    for d in parts[1:]:
        out = smin(out, d, k)
    return out


# --- 頭 -------------------------------------------------------------
# 正面と横顔の写真2枚から同時に解いた、正中線の輪郭（z, f）。毛の厚みを引いて地肌にしてある。
PROFILE = np.array([
    (-49, -5), (-46.5, 7), (-42.5, 15.5), (-37.5, 20.5), (-32, 23.8), (-27.6, 25.6), (-24.3, 26.6),
    (-21, 28.4), (-17.5, 29.3), (-14.5, 29.2), (-11.5, 27.6), (-7.5, 23.7), (-2.6, 19.2), (5.6, 15.0), (12, 12.6),
    (19, 10.2), (25, 6.8), (30, 1.5), (34, -7), (36.5, -17), (37.5, -28)], float)


def midline(z):
    return curve(z, PROFILE)


def lerp_z(z, table):
    return curve(z, np.array(table, float))


def curve(z, t):
    """折れ線の点を通る滑らかな曲線（端は止める）。"""
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(t[:, 0], t[:, 1])(np.clip(z, t[0, 0], t[-1, 0]))


def head(p):
    """目の中点が原点。左右対称なので |x| で評価する。"""
    q = p.copy()
    q[..., 0] = np.sqrt(q[..., 0] ** 2 + 0.05)
    x, f, z = q[..., 0], q[..., 1], q[..., 2]
    # 頭蓋。耳の間は平ら。
    d = ellipsoid(q, (0, -36, -1), (38.5, 42, 37), pitch=-0.3, power=2.3)
    # 頬骨から顎の付け根。目の高さがいちばん広く、下へ細る。
    d = smin(d, ellipsoid(q, (29, -30, -9), (17.5, 25, 21), pitch=0.15), 13)
    d = smin(d, capsule(q, (17, -34, -18), (5.5, 0, -36.5), 10, 6.0), 8)
    # 顔の前面。実測した正中線から、鼻梁の平らな幅を残して左右へ落ちる。
    flat = lerp_z(z, [(-46, 2), (-38, 5), (-30, 8.5), (-24, 8.0), (-14, 6.8), (-4, 5.4), (8, 5.5), (25, 6)])
    fall = lerp_z(z, [(-46, 0.6), (-38, 0.42), (-30, 0.2), (-22, 0.24), (-14, 0.4), (-4, 0.56), (6, 0.42), (14, 0.2), (28, 0.12)])
    side = np.sqrt(np.maximum(0, x - flat * 0.55) ** 2 + 4) - 2
    front = midline(z) - fall * side**1.45
    s = (f - front) * lerp_z(z, [(-46, 0.6), (-24, 0.72), (0, 0.72), (30, 0.7), (42, 0.35)])
    # 下顎はひげ袋より細く、下へ行くほどすぼまる。同じ幅のままだと、口の下にもう一つ顎があるように見える
    s = smax(s, (x - lerp_z(z, [(-46, 8.5), (-41, 11.5), (-36, 16.5), (-30, 23), (-25, 25)])) * 0.85, 7)
    s = smax(smax(s, z - 35, 8), -44.6 - z, 5)
    s = smax(s, -28 - f, 8)
    d = smin(d, s, 8)
    # ひげ袋は鼻の両脇で丸くふくらむ。前の端は鼻の下より奥で、鼻先→顎へ斜めに引いていく（横顔の写真に重ねて決めた）。
    d = smin(d, ellipsoid(q, (9.2, 10.6, -29.0), (11.0, 10.4, 8.6), pitch=-0.25, yaw=-0.3), 4.5)
    d = smin(d, ellipsoid(q, (0, 9.4, -38.9), (8.0, 9.0, 5.2)), 5.0)
    # 眉と下まぶたの土手。眼球の丸みを包む。
    d = smin(d, ellipsoid(q, (EYE[0], EYE[1] - 1.5, EYE[2]), (13.0, 12.6, 13.4)), 5)
    # まぶたは眼球に沿う。目頭の先だけは鼻側へ抜ける。
    lid = eyeball(np.stack([x, f, z], -1) - EYE) - 0.7
    ap = aperture(x, z)
    m = np.exp(-((np.maximum(ap, 0) / 3.6) ** 2)) * smooth(f, -14, -7) * smooth(eye_param(x), -1.35, -0.85)
    d = d + (lid - d) * m
    # 人中の溝と口の線
    groove = np.exp(-((x / 1.0) ** 2)) * smooth(-z, 19.5, 24) * smooth(z, -31, -28.5)
    d = d + 1.3 * groove * smooth(f, 6, 13)
    d = d + 0.35 * np.exp(-(((z - lipline(x)) / 0.9) ** 2)) * smooth(f, 2, 8) * (1 - smooth(x, 6, 12))
    # 鼻鏡：鼻先に載る逆三角形の盛り上がりと、外側へ切れ込む鼻孔
    n = nose_mask(x, z)
    d = d - 0.9 * n * smooth(f, 8, 15)
    d = d + 2.3 * nostril(x, z) * smooth(f, 8, 15)
    return d


def jawline(f):
    """下顎の下端の高さ（頭の座標）。顎先から耳の下へ向かって上がる。"""
    return -43.8 + 0.32 * np.clip(14 - f, 0, 50)


def eyeball(e):
    """眼球の表面まで（強膜の球と、前へ張り出す角膜の球の合わせ）。"""
    a = np.linalg.norm(e, axis=-1) - EYE_R
    b = np.linalg.norm(e - np.array([0, APEX - CORNEA_R, 0]), axis=-1) - CORNEA_R
    return smin(a, b, 1.0)


def lipline(x):
    return -30.4 - 3.0 * np.sin(np.clip(np.abs(x) / 11.0, 0, 1.4) * 1.9)


# 鼻の皮の輪郭：正面の写真を頭の面へ投影し直して測った、高さごとの半幅（mm）
NOSE = [(-26.2, 0.25), (-25.2, 0.45), (-24.0, 0.9), (-22.7, 1.7), (-21.5, 2.6), (-20.5, 3.3), (-19.7, 3.8), (-18.6, 4.4),
        (-17.4, 5.1), (-16.5, 5.8), (-16.0, 6.5), (-15.5, 7.4), (-15.0, 8.5), (-14.5, 9.2), (-14.0, 8.9), (-13.5, 8.2)]
# 鼻孔：小鼻の下をくぐって外へ細く抜ける勾玉形（x, z, 太さ）
NARIS = [(7.9, -15.4, 0.28), (6.2, -15.95, 0.5), (4.9, -16.6, 0.95), (4.0, -17.7, 0.95), (3.75, -19.2, 0.45)]


def nose_mask(x, z):
    """鼻鏡。横へ尖った小鼻、鼻孔の間の細い柱、下は黒いV字で人中へ続く。"""
    a = np.abs(x)
    top = -13.9 - 0.30 * smooth(a, 2, 7) + 0.25 * smooth(a, 7.5, 9.2)
    return smooth(lerp_z(z, NOSE) - a, -0.35, 0.5) * (1 - smooth(z, top - 0.25, top + 0.35)) * smooth(z, -26.4, -25.4)


def nostril(x, z):
    a = np.abs(x)
    out = np.zeros(np.broadcast(a, z).shape)
    for (x0, z0, r0), (x1, z1, r1) in zip(NARIS[:-1], NARIS[1:]):
        h = np.clip(((a - x0) * (x1 - x0) + (z - z0) * (z1 - z0)) / ((x1 - x0) ** 2 + (z1 - z0) ** 2), 0, 1)
        d = np.hypot(a - x0 - h * (x1 - x0), z - z0 - h * (z1 - z0))
        out = np.maximum(out, 1 - smooth(d / (r0 + (r1 - r0) * h), 0.55, 1.45))
    return out


# --- 目の開口 -------------------------------------------------------
NASAL, LATERAL = 10.2, 9.8


def corner(s):
    """目頭は低く、目尻はわずかに高い。"""
    return 1.4 * s * smooth(s, -0.2, 1) - 3.9 * smooth(-s, 0.05, 1.0)


def lid_curves(s):
    """s: 目頭 -1 〜 目尻 +1。上下まぶたの縁の高さ（mm、目の中心から）。"""
    s = np.clip(s, -1, 1)
    span = np.sqrt(np.maximum(0, 1 - s * s))
    return corner(s) - 8.3 * span, corner(s) + 8.5 * span


def eye_param(x):
    """目の中心からの横のずれを目頭 -1〜目尻 1 に直す。"""
    dx = np.abs(x) - EYE[0]
    return np.where(dx < 0, dx / NASAL, dx / LATERAL)


def aperture(x, z):
    """開口の縁で0、内側で負（mm相当）。"""
    s = eye_param(x)
    v = z - EYE[2] - corner(np.clip(s, -1, 1))
    return (np.hypot(s, v / 8.4) - 1) * 9.0


# --- 体（世界座標、mm） ----------------------------------------------
LEG = {
    'fore': [(28, 124, 182), (33, 90, 136), (33, 102, 50), (33, 113, 15), (33, 132, 7)],
    # 腿80・すね86・中足57mm。立つと膝がおよそ115度、かかとが120度（歩く猫の実測の範囲）
    'hind': [(26, -138, 206), (37, -104, 134), (34, -158, 68), (33, -140, 14), (33, -116, 7)],
}
TAIL = [(0, -170, 233), (0, -466, 243)]      # 背の線のすぐ下から生える。低いと、立てたときに尻の後ろへ段ができる


def tailness(p):
    """尾 1、胴 0。尻の後ろの面は尾に含めない。"""
    f = p[..., 1]
    r = np.hypot(p[..., 0], p[..., 2] - 233 - 10 * (-170 - f) / 296)
    return np.maximum(smooth(-f, 170, 204) * (1 - smooth(r, 28, 46)), smooth(-f, 220, 238))


def mane(p):
    """襟巻き（たてがみ）の下端から内側への深さ mm。耳の後ろから肩の横を通り、胸の前へ下りる弧。"""
    z = p[..., 2]
    k = np.clip((264 - z) / 112, 0, 1.25)
    return p[..., 1] - (102 + 60 * k**1.7 - 0.3 * np.maximum(z - 264, 0))


PAW = [(33, 113, 1.43), (33, -134, 1.31)]      # 前足・後ろ足の中心と大きさ。毛を含む前足の幅は、写真で両目の間隔の1.0〜1.1倍


def body(p):
    q = p.copy()
    q[..., 0] = np.abs(q[..., 0])
    d = ellipsoid(q, (0, 94, 176), (65, 86, 72), pitch=-0.06)
    d = smin(d, ellipsoid(q, (0, 130, 194), (53, 50, 56)), 24)
    d = smin(d, ellipsoid(q, (0, -34, 177), (70, 116, 67)), 34)
    d = smin(d, capsule(q, (0, 112, 214), (0, -128, 213), 43, 44), 24)   # 背は肩から腰まで平ら。長毛の下地の厚みを含む
    d = smin(d, ellipsoid(q, (0, -134, 190), (66, 70, 65)), 32)
    d = smin(d, capsule(q, (0, 132, 222), (0, 180, 268), 58, 47), 28)   # 襟巻きの毛の下地ごと太くする
    # 前脚：肩、上腕、前腕、手根
    s, e, w, m, t = LEG['fore']
    leg = union([
        ellipsoid(q, (36, 112, 184), (24, 36, 52), pitch=0.35),
        capsule(q, s, e, 29, 22),
        capsule(q, e, w, 21.5, 15.5),
        capsule(q, w, m, 15.5, 16),
    ], 9)
    d = smin(d, leg, 14)
    # 後ろ脚：腿、すね、中足
    h, k, a, m, t = LEG['hind']
    leg = union([
        ellipsoid(q, (36, -128, 172), (33, 54, 61), pitch=-0.25),
        capsule(q, h, k, 39, 27),
        capsule(q, k, a, 25, 14),
        capsule(q, (35, -122, 134), (34, -147, 92), 25, 14),   # ふくらはぎ
        capsule(q, a, m, 13.8, 13.8),
    ], 11)
    d = smin(d, leg, 15)
    for x, f, k in PAW:
        d = smin(d, paw(q, (x, f, 0), k), 7)
    # 尾は骨ごとにわずかにくびれさせ、間引いても曲げに要る輪が残るようにする（毛に隠れる）
    ring = 1.1 * np.cos(q[..., 1] * 2 * np.pi / 24.2) * (1 - smooth(q[..., 1], -225, -205))
    d = smin(d, capsule(q, (0, -146, 224), (0, -250, 236), 25, 14), 20)      # 付け根は太く、腰の上の線からなだらかに続く
    d = smin(d, capsule(q, TAIL[0], TAIL[1], 15, 12) + ring, 12)
    return d


def paw(q, c, k):
    """四本の指が並ぶ、短く丸い足先。床に着くのは指と真ん中の肉球だけで、その後ろは床から浮く。"""
    c = np.asarray(c, float)
    d = ellipsoid(q, c + np.array([0, 2.5, 12]) * k, np.array([14, 13, 11.5]) * k)
    for x, f in ((-10, 9.5), (-3.7, 15), (3.7, 15), (10, 9.5)):
        d = smin(d, ellipsoid(q, c + np.array([x, f, 7.8]) * k, np.array([5.5, 8.6, 7.6]) * k), 1.6)
    heel = 0.55 * np.maximum(0, c[1] - 3 * k - q[..., 1])      # 肉球より後ろは床から離れる
    return smax(d, (heel - q[..., 2]) * 0.88, 3)


def lean(p):
    """全身（夏毛の下地）。頭と体を首でなじませる。"""
    p = np.asarray(p, float)
    return smin(head(p - HEAD), body(p), 16)


def loft(p):
    """冬の下毛の厚み mm。長い毛の下に詰まって、輪郭を丸い一つの塊にする。顔・足先・すねは0。"""
    ax, f, z = np.abs(p[..., 0]), p[..., 1], p[..., 2]
    face = smooth(0.72 * (f - HEAD[1] + 46) + 0.70 * (z - HEAD[2] + 14), -26, 6)
    nape = smooth(z - 0.6 * ax, 205, 245)
    wide = smooth(ax, 22, 56)      # 襟巻きは前へ厚く、横へは広げない
    ruff = smooth(mane(p), -16, 22) * (17 - 9 * nape - 10 * wide * (1 - nape))
    fill = 13 * np.exp(-((f - 148) / 26) ** 2) * smooth(z - ax, 240, 290) * (1 - smooth(f, 166, 190))      # 耳の後ろから肩まで、上の線をくぼませない
    back = smooth(z - 0.4 * ax, 200, 235)
    torso = (9 - 4 * back) * (1 - 0.35 * wide * smooth(mane(p), -30, 10))
    belly = 12 * (1 - smooth(z, 112, 160)) * smooth(f, -110, -70) * (1 - smooth(f, 70, 100))
    thigh = 13 * smooth(-f, 70, 110) * smooth(ax, 15, 35) * (1 - smooth(z, 190, 225))
    legs = np.maximum(smooth(f, 62, 86), smooth(-f, 72, 92))      # 前脚・後ろ脚の範囲では、下へ行くほど薄く
    d = np.maximum(torso + belly + thigh, ruff) * (1 - legs * (1 - smooth(z, 84, 132)))
    d = d * smooth(z, 62, 86)      # 腹より下には足さない。足すと脚の後ろに皮の垂れができる
    t = np.clip((-f - 200) / 285, 0, 1)
    tail = tailness(p)
    d = d * (1 - tail) + tail * (6 + 6 * (1 - smooth(t, 0, 0.2)) + 11 * np.sin(np.pi * np.clip(0.12 + 0.80 * t, 0, 1)) ** 0.8)
    return d * (1 - face) + fill


def cat(p):
    """全身（冬毛の下地）。"""
    p = np.asarray(p, float)
    return lean(p) - loft(p)


def gradient(fn, p, h=0.35):
    g = np.empty_like(p)
    for i in range(3):
        e = np.zeros(3); e[i] = h
        g[..., i] = fn(p + e) - fn(p - e)
    return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)


def snap(fn, p, times=4):
    for _ in range(times):
        p = p - fn(p)[..., None] * gradient(fn, p) * 0.9
    return p


# --- 耳：薄い殻。u は内縁 -1〜外縁 +1、t は付け根 0〜先 1 -------------
EAR_IN = np.array([16.0, -25.0, 31.0])
EAR_OUT = np.array([47.5, -52.0, -2.0])
EAR_TIP = np.array([51.0, -35.0, 60.5])


def ear(u, t, inner=False):
    """左耳の面（頭の座標）。前へ開いた円錐の一部で、外側の下に小さな袋状の折れがある。"""
    u, t = np.broadcast_arrays(np.asarray(u, float), np.asarray(t, float))
    # 縁は先へ向かって丸くすぼまる。内縁はやや膨らむ。
    k = t
    # 先端は点ではなく、丸い弧で閉じる
    round_ = np.sqrt(np.maximum(0, 1 - np.clip((t - 0.88) / 0.12, 0, 1) ** 2))
    ti = EAR_TIP + np.array([-4.2, 0, -1.0])
    to = EAR_TIP + np.array([1.8, -1.0, -4.0])
    a = EAR_IN + (ti - EAR_IN) * k[..., None]
    b = EAR_OUT + (to - EAR_OUT) * k[..., None]
    mid = (a + b) / 2
    a = mid + (a - mid) * round_[..., None]
    b = mid + (b - mid) * round_[..., None]
    swell = np.sin(np.pi * np.clip(t, 0, 1) ** 0.85)
    a = a + swell[..., None] * np.array([1.2, 0.5, -1.0])
    b = b + swell[..., None] * np.array([2.6, 0.8, 0.0])
    m = (a + b) / 2
    h = (b - a) / 2
    half = np.linalg.norm(h, axis=-1, keepdims=True)
    back = np.array([-0.50, -0.85, -0.12]); back = back / np.linalg.norm(back)
    ang = u * np.pi / 2
    depth = half * (0.95 - 0.50 * t[..., None])
    p = m + h * np.sin(ang)[..., None] + back * depth * np.cos(ang)[..., None]
    # 外縁の付け根の袋
    pouch = np.exp(-(((u - 0.86) / 0.16) ** 2) - (((t - 0.16) / 0.1) ** 2))
    p = p + pouch[..., None] * np.array([2.6, -1.5, 0])
    # 外縁の付け根は頭の毛の中へ沈める
    sink = smooth(-t, -0.34, 0) * smooth(u, -0.1, 0.6)
    p = p + sink[..., None] * np.array([-27.0, 9.0, 12.0])
    if inner:
        c = m + back * depth * 0.1
        w = c - p
        p = p + w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-6) * 0.7 * np.minimum(1, (1 - t) * 8 + 0.15)[..., None]
    return p
