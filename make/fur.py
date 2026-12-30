"""毛を一房ずつ植える。毛流れ・長さ・ふくらみは部位ごとに決め、体の面に沿って寝かせる。"""
import numpy as np
from scipy.spatial import cKDTree
import shape as S
from strands import CELLS

H = S.HEAD
smooth = S.smooth


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def head_zone(p):
    """頭 1、体 0。"""
    q = p - H
    return smooth(0.72 * (q[..., 1] + 46) + 0.70 * (q[..., 2] + 14), -8, 16)


def throat(p):
    """顎先の裏から喉。戻り値は（効き具合、顎先からの距離 mm）。毛はここから切れ目なく伸びて、襟巻きの生え際にかぶさる。"""
    q = p - H
    s = np.hypot(q[..., 1] - 13, q[..., 2] + 43.3)
    below = smooth(S.jawline(q[..., 1]) - q[..., 2], -2.5, 1.5)
    return below * (1 - smooth(np.abs(q[..., 0]), 20, 38)) * smooth(q[..., 1], -75, -50) * (1 - smooth(s, 55, 85)), s


def bib(p):
    """胸の前掛け。前脚の間へ、先を細くして長く垂れる。"""
    x, f, z = np.abs(p[..., 0]), p[..., 1], p[..., 2]
    return smooth(f, 118, 158) * (1 - smooth(x, 14, 40)) * smooth(z, 108, 132) * (1 - smooth(z, 175, 222))


def under(p):
    """腹の下。夏も冬も長めに垂れる。"""
    f = p[..., 1]
    return smooth(f, -112, -78) * (1 - smooth(f, 70, 100)) * (1 - smooth(p[..., 2], 122, 160))


def length(p):
    """冬毛の長さ（mm）。夏毛は summer() で短くする。"""
    x, f, z = np.abs(p[..., 0]), p[..., 1], p[..., 2]
    torso = 68 + 12 * smooth(-f, -60, 160) + 26 * (1 - smooth(z, 120, 180)) * (1 - 0.8 * smooth(f, 40, 85))
    ruff = smooth(f, 95, 150) * smooth(z, 120, 200)
    m = S.mane(p)
    ring = smooth(m, -8, 8) * (1 - smooth(m, 40, 80)) * smooth(z, 115, 140)
    torso = torso + 14 * ruff * (1 - 0.7 * smooth(x, 24, 50)) + 8 * ring
    # 頬のすぐ後ろとうなじは中くらい。襟巻きの縁へ向かって長くなる
    top = z - 0.6 * x      # 背中側ほど大きく、首の横は小さい
    near = smooth(m, 34, 88) * smooth(top, 205, 238)
    torso = torso * (1 - near) + 44 * near
    # たてがみの背中側（うなじから肩の間）は短い
    nape = smooth(top, 212, 240) * smooth(f, 45, 92)
    torso = torso * (1 - nape) + np.minimum(torso, 34) * nape
    torso = torso * (1 - 0.22 * slim(p)) * (1 - 0.35 * smooth(-f, 160, 198) * (1 - smooth(z, 196, 216)))
    # 床へ垂れる長さまでは伸ばさない
    torso = np.minimum(torso, 10 + (0.5 + 0.28 * under(p)) * np.maximum(z - 40, 0) + 60 * smooth(z, 140, 180))
    b = bib(p)
    torso = torso * (1 - b) + np.minimum(132, 1.0 * (z - 42)) * b
    # 脚先へ短く。腿の後ろは長い飾り毛
    hind = 1 - smooth(f, -90, -60)
    leg = np.where(f > -20, 14 + 37 * smooth(z, 70, 165), 14 + 59 * smooth(z, 80, 146))
    low = 1 - smooth(z, 140, 185)
    onleg = smooth(x, 8, 18) * low * np.maximum(smooth(f, 60, 74), hind) * (1 - b)
    L = torso * (1 - onleg) + leg * onleg
    L = 7 + (L - 7) * smooth(z, 16, 44)
    tail = S.tailness(p)
    t = np.clip((-f - 188) / 290, 0, 1)
    L = L * (1 - tail) + tail * (60 + 20 * np.sin(np.pi * np.clip(t * 1.1, 0, 1)) - 10 * smooth(t, 0.9, 1))
    # 尾の付け根：背の毛が尾の前へかぶさって上がる長さ。立てたとき折れ目を隠す
    L = L + 40 * smooth(-f, 108, 145) * (1 - smooth(-f, 178, 205)) * smooth(z, 222, 240)
    # 頭：鼻先は極短、頬の後ろへ行くほど長い
    q = p - H
    g = head_zone(p)
    a = np.abs(q[..., 0])
    face = 2.6 + 4.2 * smooth(-q[..., 1], -14, 6) + 6 * smooth(-q[..., 1], 12, 38)
    cheek = smooth(-q[..., 1], 0, 42) * smooth(-q[..., 2], -32, -2) * smooth(a, 18, 36)
    jaw = smooth(-q[..., 1], 6, 38) * smooth(-q[..., 2], 34, 44)
    # 口まわりは極短毛。長いと鼻先が埋もれて凹んで見える
    snout = smooth(-q[..., 2], 12, 22) * smooth(q[..., 1], -12, 0)
    face = face * (1 - snout) + np.minimum(face, 2.4 + 1.0 * smooth(-q[..., 2], 35, 43)) * snout
    # 鼻のまわりはさらに短く。鼻先より前へ毛を出さない
    tip = smooth(q[..., 1], 17, 24) * smooth(-q[..., 2], 2, 9)
    face = face * (1 - tip) + np.minimum(face, 1.2) * tip
    # 額から頭頂は短くそろえる
    brow = smooth(q[..., 2], 16, 30) * (1 - smooth(a, 16, 30))
    face = face * (1 - 0.35 * brow)
    L2 = face + 8 * smooth(a, 22, 40) * smooth(-q[..., 1], 0, 26) + 34 * cheek + 18 * jaw
    out = L * (1 - g) + L2 * g
    # 下顎の縁は短毛。長い毛をかぶせると顎の線が消え、顔と襟巻きがつながって見える
    j = q[..., 2] - S.jawline(q[..., 1])
    edge = smooth(j, -4, 0) * (1 - smooth(j, 9, 19)) * smooth(q[..., 1], -30, -16)
    out = out * (1 - edge) + np.minimum(out, 6.5) * edge
    # 顎の真下だけは、顎先から離れるほどなだらかに長く。急に長くすると生え際が段になり、二重顎に見える
    k, s = throat(p)
    return out * (1 - k) + (7 + 62 * smooth(s, 2, 44)) * k


def summer(v, root, sdf):
    """冬毛の頂点 → 夏毛への差分。
    同じ猫の夏冬の比較写真では、長さの差は小さい。下毛が抜けて、毛が寝て、細い束に分かれて筋が見える。"""
    L0 = root
    root = root + (S.snap(sdf, root, 3) - root) * smooth(S.loft(root), 0.2, 1.5)[:, None]      # 下毛の厚みの分だけ、根元ごと沈む
    base = v
    v = v + root - L0
    q = v - root
    z, f = root[:, 2], root[:, 1]
    L = length(root)
    tail = S.tailness(L0)
    bel = under(root)
    cut = 0.13 * smooth(L, 14, 55) * (1 - bel) - 0.12 * bel
    cut = cut * (1 - 0.55 * tail)       # 尾は夏もふさふさ
    s = root + q * (1 - cut)[:, None]
    # 束：近くの毛の先を、束の中心の毛へ寄せる
    uq, ix = np.unique(root, axis=0, return_inverse=True); ix = ix.ravel()
    r = np.random.default_rng(91)
    zone = smooth(length(uq), 26, 50) * (1 - 0.6 * S.tailness(uq))
    mid = uq[r.permutation(len(uq))[:max(1, len(uq) // 9)]]
    dist, near = cKDTree(mid).query(uq)
    pull = (mid[near] - uq) * (zone * (1 - smooth(dist, 14, 26)))[:, None]
    # 寄せるのは横方向だけ。毛流れの向きにも寄せると、束の中心へ四方から集まって渦に見える
    along = flow(uq); nu = S.gradient(sdf, uq, 0.8); along = unit(along - (along * nu).sum(1, keepdims=True) * nu)
    pull = pull - (pull * along).sum(1, keepdims=True) * along
    t = np.clip(np.linalg.norm(q, axis=1) / np.maximum(L, 1), 0, 1)
    s = s + pull[ix] * (0.5 * t**1.3)[:, None]
    n = S.gradient(sdf, s, 0.8)
    h = sdf(s)
    # 下毛が抜けて、立ち上がりが低くなる。肌へはめり込ませない
    s = s - n * (0.42 * np.maximum(h - 2, 0) * smooth(L, 20, 60) * (1 - tail) * (1 - bel))[:, None]
    s = s - np.array([0, 0, 1.0]) * (12 * bel * t)[:, None]
    return s + n * np.clip(1.0 - sdf(s), 0, 12)[:, None] - base


def slim(p):
    """襟巻きの横から肩の前。ここを寝かせると、正面から見て胸の先へすぼまる盾の形になる。"""
    return smooth(np.abs(p[..., 0]), 22, 46) * smooth(p[..., 1], 62, 100) * smooth(p[..., 2], 105, 140) * (1 - smooth(p[..., 2], 245, 285)) * (1 - head_zone(p))


def rise(p):
    """ふくらみの倍率。襟巻きと尾はよく立ち、脚先は寝る。"""
    f, z = p[..., 1], p[..., 2]
    top = z - 0.6 * np.abs(p[..., 0])
    # 冬毛は長さでなく立ち上がりで厚くなる。襟巻きと胸は特に立てて、丸いクッションにする
    k, s = throat(p)      # 喉の生え際は寝かせる。立たせると顎の下に棚ができる
    return (1 - 0.42 * slim(p)) * (1 - 0.35 * k * (1 - smooth(s, 18, 48))) * (0.92 + 0.22 * smooth(S.mane(p), -6, 20) * smooth(z, 130, 165) * (1 - smooth(top, 205, 236)) * (1 - head_zone(p)) - 0.36 * smooth(top, 212, 242) * smooth(S.mane(p), 0, 20) * (1 - head_zone(p)) + 0.12 * S.tailness(p) + 0.12 * (1 - smooth(z, 60, 120)) + 0.20 * smooth(z, 110, 150))


def flow(p):
    """毛の向き（接線へ落とす前の世界方向）。"""
    x, f, z = p[..., 0], p[..., 1], p[..., 2]
    sx, ax = np.sign(x), np.abs(x)
    one = np.ones_like(x)
    side = smooth(ax, 8, 40)
    # 胴はほぼ真後ろへ、脇腹で少し下がる。座って胴が起きると、写真と同じ「背から真下、腿の前では前下がり」の扇形になる
    d = np.stack([0.18 * sx * side, -one, -0.08 - 0.12 * side - 0.95 * (0.35 + 0.65 * side) * (1 - smooth(z, 120, 190))], -1)
    # 首：頭から肩へ流れ、喉と胸は真下へ落ちる
    # 襟巻きは頭のまわりから放射状に広がって肩へかぶさり、胸では前へふくらんで落ちる
    neck = smooth(S.mane(p), -4, 16)[..., None]
    out = unit(p - (H + np.array([0, -34, -4.0])))
    out[..., 2] = np.minimum(out[..., 2], -0.12)      # うなじの毛は逆立てない
    out[..., 0] = out[..., 0] * (1 - 0.75 * smooth(ax, 18, 40) * (1 - smooth(z, 235, 275)))      # 横は外へ張らず、肩に沿って下へすぼまる
    front = smooth(f, 158, 190) * (1 - smooth(z, 225, 260))
    d = d * (1 - neck) + neck * (0.8 * out + np.stack([0.15 * sx * side, 0.40 * front, -0.60 * one], -1))
    low = smooth(ax, 8, 18) * np.maximum((1 - smooth(z, 150, 180)) * smooth(f, 60, 74), (1 - smooth(z, 92, 138)) * (1 - smooth(f, -90, -60)))
    d = d * (1 - low[..., None]) + low[..., None] * np.stack([0.05 * sx, -0.42 * one, -one], -1)
    paw = 1 - smooth(z, 18, 30)
    d = d * (1 - paw[..., None]) + paw[..., None] * np.stack([0 * one, one, -0.45 * one], -1)
    # 尻の後ろの面は真下へ垂れる
    hip = (smooth(-f, 160, 198) * smooth(z, 95, 125))[..., None]
    d = d * (1 - hip) + hip * np.stack([0.10 * sx * side, -0.30 * one, -one], -1)
    tail = S.tailness(p)
    d = d * (1 - tail[..., None]) + tail[..., None] * np.stack([0 * one, -one, 0.04 * one], -1)
    # 頭：鼻先から後ろへ放射
    q = p - H
    g = head_zone(p)[..., None]
    h = q - np.array([0, 28.5, -13.0])
    h = unit(h) + np.array([0, -0.35, 0])
    h = h + np.stack([0 * one, 0 * one, -0.7 * smooth(-q[..., 1], 16, 48) * smooth(ax, 12, 30)], -1)
    # 顎の下は喉へ向かって垂れる
    under = smooth(-q[..., 2], 34, 42)[..., None]
    h = unit(h) * (1 - under) + under * np.stack([0.25 * sx, -0.55 * one, -0.8 * one], -1)
    k = throat(p)[0][..., None]
    h = h * (1 - k) + k * np.stack([0.12 * sx, -0.22 * one, -one], -1)
    # 目のまわりは目を避けて外へ
    e = q - S.EYE * np.stack([sx, one, one], -1)
    near = np.exp(-((np.maximum(np.linalg.norm(e, axis=-1) - 13, 0) / 5) ** 2))[..., None]
    h = h + near * unit(e) * 0.9
    return d * (1 - g) + h * g


def sample(v, t, dens, rng, gain=1.0):
    """面積×密度に比例して根元を散らす。gain は三角形ごとの上乗せ。"""
    c = v[t]
    a = np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) / 2
    w = a * dens(c.mean(1)) * gain
    n = rng.poisson(w)
    i = np.repeat(np.arange(len(t)), n)
    r = np.sort(rng.random((len(i), 2)), 1)
    b = np.c_[r[:, 0], r[:, 1] - r[:, 0], 1 - r[:, 1]]
    return np.einsum('nk,nkc->nc', b, c[i])


def grow(p, L, W, lift, sag, seg, rng, sdf, clump=0.25, spread=0.12, wild=0.0):
    """根元 p から毛束の帯を伸ばす。体の距離関数で高さを保ち、めり込ませない。"""
    n0 = S.gradient(sdf, p, 0.8)
    d = unit(flow(p) + rng.normal(0, spread, p.shape))
    # 低い周波数の乱れで、毛が割れて房になる
    from coat import noise
    sw = np.stack([noise(p / 17, 40 + i) for i in range(3)], -1)
    d = unit(d + 0.12 * sw * np.minimum(1, L / 30)[:, None])
    pts, nor = [p], [n0]
    step = L / seg
    hang = bib(p)[:, None]
    q = p.copy()
    for k in range(seg):
        t = (k + 1) / seg
        n = S.gradient(sdf, q, 0.8)
        dt = unit(d - (d * n).sum(1, keepdims=True) * n)
        h = sdf(q)
        goal = L * lift * np.sin(np.minimum(1, t * 0.9) * np.pi / 2)
        up = np.clip((goal - h) / step, -0.55, 1.3)
        dirv = dt + n * up[:, None]
        dirv = dirv + np.array([0, 0, -1.0]) * (sag * t**1.5)[:, None] * (h > 2)[:, None]
        dirv = dirv * (1 - 0.85 * hang * t) + 0.85 * hang * t * np.array([0, -0.20, -1.0])      # 前掛けは体の丸みに沿わず、まっすぐ垂れる
        if wild:
            dirv = dirv + rng.normal(0, wild, p.shape)
        q = q + unit(dirv) * step[:, None]
        h = sdf(q)
        q = q + n * np.maximum(0, 0.6 - h)[:, None]
        pts.append(q)
        nor.append(n)
    P, Nn = np.stack(pts, 1), np.stack(nor, 1)
    tan = np.gradient(P, axis=1)
    # 帯のねじれ：面に沿うものを主に、少し起きたものを混ぜて厚みを出す
    roll = rng.normal(0, 0.7, len(p))[:, None, None]
    s0 = unit(np.cross(unit(tan), Nn))
    side = unit(s0 * np.cos(roll) + Nn * np.sin(roll))
    return P, Nn, side


def cards(P, Nn, side, W, cell, col, root=0.42, tip=1.06, wtip=0.8, fade=None, round_=0.3, slim=1.0):
    """帯を三角形にする。戻り値は位置・法線・UV・色・面・根元番号。"""
    m, k = P.shape[:2]
    t = np.linspace(0, 1, k)
    slim = np.reshape(slim, (-1, 1))
    half = (W[:, None] * (1 - (1 - wtip) * t) * (slim + (1 - slim) * np.clip(t * 2.2, 0, 1)) / 2)[..., None]      # slim：根元を細く。四角い切り口を見せない
    v = np.stack([P - side * half, P + side * half], 2)
    # 影は体の面のなだらかな法線を主に使い、帯の縁でわずかに丸める
    nn = unit(np.stack([Nn - round_ * side, Nn + round_ * side], 2))
    c = np.array([CELLS[x] for x in cell])
    uv = np.empty((m, k, 2, 2))
    uv[:, :, 0, 0], uv[:, :, 1, 0] = c[:, None, 0], c[:, None, 2]
    uv[..., 1] = (c[:, 1, None] + (c[:, 3] - c[:, 1])[:, None] * t)[..., None]
    shade = root + (tip - root) * np.clip(t * 1.5, 0, 1) ** 0.8
    if col.ndim == 2:
        col = np.repeat(col[:, None], k, 1)
    # 白い毛は光を中へ通すので、根元の影が浅い
    white = smooth(col.mean(-1, keepdims=True), 0.45, 0.75)
    shade = shade[None, :, None] * (1 - 0.75 * white) + 0.75 * white * np.maximum(shade[None, :, None], 1.0)
    cc = np.repeat(np.minimum(col * shade, 1)[:, :, None], 2, 2)
    base = np.arange(m)[:, None] * (2 * k)
    f = []
    for i in range(k - 1):
        a = 2 * i
        f += [np.c_[base + a, base + a + 1, base + a + 2], np.c_[base + a + 1, base + a + 3, base + a + 2]]
    return v.reshape(-1, 3), nn.reshape(-1, 3), uv.reshape(-1, 2), cc.reshape(-1, 3), np.vstack(f), np.repeat(np.arange(m), 2 * k)


def hairs(P, W, col, n=None, wtip=0.15):
    """ひげ・耳の飾り毛など、一本ずつの毛。"""
    m, k = P.shape[:2]
    tan = np.gradient(P, axis=1)
    ref = np.array([0.31, 0.2, 0.93])
    side = unit(np.cross(tan, ref))
    t = np.linspace(0, 1, k)
    half = (W[:, None] * (1 - (1 - wtip) * t) / 2)[..., None]
    v = np.stack([P - side * half, P + side * half], 2)
    nn = np.repeat((unit(np.cross(side, tan)) if n is None else np.repeat(n[:, None], k, 1))[:, :, None], 2, 2)
    c = CELLS['hair']
    uv = np.empty((m, k, 2, 2))
    uv[..., 0] = (0.02 + 0.9 * t)[None, :, None]
    uv[:, :, 0, 1], uv[:, :, 1, 1] = c[1], c[3]
    cc = np.repeat(np.repeat(col[:, None], k, 1)[:, :, None], 2, 2)
    base = np.arange(m)[:, None] * (2 * k)
    f = []
    for i in range(k - 1):
        a = 2 * i
        f += [np.c_[base + a, base + a + 1, base + a + 2], np.c_[base + a + 1, base + a + 3, base + a + 2]]
    return v.reshape(-1, 3), nn.reshape(-1, 3), uv.reshape(-1, 2), cc.reshape(-1, 3), np.vstack(f), np.repeat(np.arange(m), 2 * k)


def comb(v, n, card, fw, poses, col, free, folds, fix):
    """櫛入れ。毛束を各姿勢へ実際に動かし、まわりの流れを横切る束・突き出す束を抜き、隣どうしの色をなじませる。

    v, n, col は帯の頂点、card は束の番号、fw は骨の重み、poses は（骨の変換、形の補正の効き）の並び、fix は束ごとの形の補正。free が偽の束（頭など）は触らない。
    戻り値は残す束の印と、なじませた色。
    """
    from scipy.spatial import cKDTree
    a = np.unique(card, return_index=True)[1]; b = np.r_[a[1:], len(card)] - 1
    top = np.argsort(-fw, 1)[:, :4]
    wt = np.take_along_axis(fw, top, 1); wt = wt / wt.sum(1, keepdims=True)
    bad = np.zeros(len(a), bool); tone = np.add.reduceat(col, a) / (b - a + 1)[:, None]
    new = np.zeros_like(tone); why = np.zeros(3, int)
    long_ = np.linalg.norm(v[b] - v[a], axis=1)
    for j, (M, t, k_) in enumerate(poses):
        go = lambda i: np.einsum('nk,nkij,nj->ni', wt[i], M[top[i]], v[i] + np.einsum('ncj,c->nj', fix, k_)) + np.einsum('nk,nki->ni', wt[i], t[top[i]])
        r, e = (go(a) + go(a + 1)) / 2, (go(b) + go(b - 1)) / 2
        A = np.einsum('nk,nkij->nij', wt[a], M[top[a]])
        nn = unit(np.einsum('nji,nj->ni', np.linalg.pinv(A), n[a] + n[a + 1]))
        d = e - r; L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-6)[:, None]
        dist, ix = cKDTree(r).query(r, 20, workers=2)
        same = ((nn[ix] * nn[:, None]).sum(-1) > 0.4) * np.exp(-(dist / 14) ** 2) * (~bad[ix])
        same[:, 0] = 0
        s = same.sum(1)
        mean = (u[ix] * same[..., None]).sum(1) / np.maximum(s, 1e-6)[:, None]
        order = np.linalg.norm(mean, axis=1)      # まわりがそろっている度合い
        turn = np.degrees(np.arccos(np.clip((u * unit(mean + 1e-9)).sum(1), -1, 1)))
        h = (d * nn).sum(1); high = h - (h[ix] * same).sum(1) / np.maximum(s, 1e-6)
        cross, poke, pull = (turn > 48) & (order > 0.6), high > np.maximum(11, 0.42 * long_), L > 2.0 * long_
        thick = s > 2.2
        hit = free & thick & ~bad & (cross | poke | pull)
        why += [int((hit & x).sum()) for x in (cross, poke, pull)]
        bad |= hit
        if j in (0, 1):      # 0 は立ち、1 は座り
            who = (~folds) if j == 0 else folds
            c = (tone[ix] * same[..., None]).sum(1) / np.maximum(s, 1e-6)[:, None]
            k = (free & who & (s > 0.8))[:, None] * (0.5 if j == 0 else 0.75)
            new += k * (c - tone)
    print('  comb', int(bad.sum()), '/', int(free.sum()), '横切り・突き出し・伸び', why.tolist())
    return ~bad, np.clip(col + new[card], 0, 1)
