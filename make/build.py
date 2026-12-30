"""フィガロを組み立てて GLB に書き出す。  python build.py [出力先] [--lite] [--motion]"""
import io
import os
import sys
import tempfile
import numpy as np
from PIL import Image
from scipy import ndimage as ni
import shape as S
import coat
import mesh as M
import rig
import fur
from glb import Glb, axis, STEP
from strands import atlas

H = S.HEAD
smooth = S.smooth
ARGS = [a for a in sys.argv[1:] if a and not a.startswith('--')]
LITE = '--lite' in sys.argv         # スマホやゲーム用：毛束を太く少なく
OUT = ARGS[0] if ARGS else '../dist/figaro-lite.glb' if LITE else '../dist/figaro.glb'
CACHE = os.path.join(tempfile.gettempdir(), 'figaro-static-lite.pkl' if LITE else 'figaro-static.pkl')
TEX = 1024 if LITE else 2048
CORE = np.array([0, -38.0, -6.0])   # 頭の展開図の中心
SPREAD = 2.75                       # 展開図の端が表す角度（ラジアン）


def neck_side(p):
    q = p - np.array([0, 188, 278.0])
    return q[..., 1] * 0.7 + q[..., 2] * 0.7


def head_uv(q):
    """頭の座標 → 正面中心の展開図。"""
    d = q - CORE
    th = np.arccos(np.clip(d[..., 1] / np.maximum(np.linalg.norm(d, axis=-1), 1e-9), -1, 1))
    r = th / SPREAD * 0.5
    a = np.arctan2(d[..., 2], d[..., 0])
    return np.stack([0.5 + r * np.cos(a), 0.5 - r * np.sin(a)], -1)


def head_surface(n):
    """展開図の各画素に当たる頭の表面の位置。"""
    g = (np.arange(n) + 0.5) / n - 0.5
    X, Y = np.meshgrid(g, -g)
    r = np.hypot(X, Y)
    th = np.minimum(r / 0.5 * SPREAD, 3.1)
    a = np.arctan2(Y, X)
    d = np.stack([np.sin(th) * np.cos(a), np.cos(th), np.sin(th) * np.sin(a)], -1).reshape(-1, 3)
    t = np.full(len(d), 92.0)
    for _ in range(34):
        t = t - np.clip(S.head(CORE + d * t[:, None]), -8, 8) * 0.8
    return (CORE + d * t[:, None]).reshape(n, n, 3)


def eyelid_colour(c, p):
    """アイライン・目頭・涙筋。p は頭の座標。"""
    x, z = p[..., 0], p[..., 2]
    a = S.aperture(x, z) + 0.35 * coat.noise(p / 1.6, 71)
    s = S.eye_param(x)
    front = smooth(p[..., 1], -20, -12)
    ink = coat.hexc(0x2a1c17)
    c = coat.mix(c, ink, front * 0.95 * (1 - smooth(a, 0.25, 1.15)))
    # 目頭の奥は灰桃色
    pink = coat.hexc(0xa58681)
    c = coat.mix(c, pink, front * 0.55 * (1 - smooth(a, -1.6, -0.2)) * (1 - smooth(s, -0.95, -0.68)))
    return c


def nose_colour(c, p):
    x, f, z = p[..., 0], p[..., 1], p[..., 2]
    fr = smooth(f, 10, 15)
    n = S.nose_mask(x, z) * fr
    a = np.abs(x)
    brick = coat.mix(coat.hexc(0xc48d80), coat.hexc(0xa26a5e), (1 - smooth(a, 2.5, 6.0)) * smooth(-z, 14.0, 16.5))     # 小鼻は明るく、柱は濃い
    brick = coat.mix(brick, coat.hexc(0x774a43), smooth(-z, 17.5, 21.5))
    brick = brick * (1 + 0.10 * coat.noise(p / 0.9, 72))[..., None]
    # 下端のV字と真ん中の溝は黒い
    dark = np.maximum(smooth(-z, 20.6, 23.0), np.exp(-((x / 0.75) ** 2)) * smooth(-z, 17.0, 21.0))
    brick = coat.mix(brick, coat.hexc(0x2b1f1e), 0.92 * dark)
    c = coat.mix(c, brick, smooth(n, 0.25, 0.7))
    rim = np.exp(-(((n - 0.35) / 0.2) ** 2)) * (n > 0.03) * smooth(-z, 14.4, 15.4)      # 縁取りは下側だけ
    c = coat.mix(c, coat.hexc(0x5e3a34), 0.6 * rim)
    c = coat.mix(c, coat.hexc(0x231413), 0.95 * smooth(S.nostril(x, z), 0.25, 0.8) * fr)
    cleft = np.exp(-((x / 0.6) ** 2)) * smooth(-z, 22, 25) * smooth(z, -30.5, -27.5) * fr
    c = coat.mix(c, coat.hexc(0x3c2622), 0.7 * cleft)
    lip = np.exp(-(((z - S.lipline(x)) / 0.8) ** 2)) * smooth(f, 0, 7) * (1 - smooth(np.abs(x), 5, 11))
    c = coat.mix(c, coat.hexc(0x6b524c), 0.30 * lip)
    # 下唇から顎へ落ちる、やわらかな影色
    chin = np.exp(-((x / 8.0) ** 2) - (((z + 33.5) / 2.6) ** 2)) * smooth(f, 2, 9)
    return coat.mix(c, coat.hexc(0x9a8782), 0.28 * chin)


def streaks(p, n, base):
    """地肌に描く短い毛。毛流れに沿ってぼかした粒。"""
    d = fur.flow(p + H)
    d = fur.unit(d - (d * n).sum(-1, keepdims=True) * n)
    s = np.zeros(p.shape[:-1])
    for k in range(-4, 5):
        s += coat.noise((p + d * k * 0.42) / 0.34, 81, 1)
    s = s / 9
    return base * np.clip(1 + 1.15 * s, 0.45, 1.5)[..., None]


def png(a):
    b = io.BytesIO()
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype('uint8')).save(b, 'PNG', optimize=True)
    return b.getvalue()


def iris_texture(w=512, h=128):
    """u=角度、v=瞳孔の縁0〜虹彩の縁1。内側が金、外が黄緑、外周に暗い輪。"""
    rng = np.random.default_rng(5)
    v = ((np.arange(h) + 0.5) / h)[:, None]
    u = np.arange(w) / w * 2 * np.pi
    f = np.zeros((h, w))
    for k, amp in ((23, 0.35), (47, 0.4), (90, 0.45), (160, 0.35)):
        g = ni.gaussian_filter1d(rng.normal(0, 1, (6, w)), w / k / 5, axis=1, mode='wrap')
        g = g / g.std()
        f += amp * ni.zoom(g, (h / 6, 1), order=1)
    f *= 0.55
    gold, lime, moss, ring = (coat.hexc(c) for c in (0x94701f, 0x857720, 0x595419, 0x17130b))
    c = coat.mix(np.broadcast_to(gold, (h, w, 3)), lime, np.broadcast_to(smooth(v, 0.08, 0.45), (h, w)))
    c = coat.mix(c, moss, np.broadcast_to(0.75 * smooth(v, 0.5, 0.95), (h, w)))
    c = c * np.clip(1 + 0.42 * f * smooth(v, 0.02, 0.25), 0.4, 1.7)[..., None]
    c = c * (1 - 0.38 * np.clip((np.sin(u) - 0.05), 0, 1))[None, :, None]
    c = coat.mix(c, ring, np.broadcast_to(smooth(v, 0.88, 0.985), (h, w)))
    c = coat.mix(c, coat.hexc(0x3a3014), np.broadcast_to(0.8 * (1 - smooth(v, 0.0, 0.06)), (h, w)))
    return png(coat.srgb(c))


def blink(p, side):
    """まぶたを閉じたときの移動量。p は頭の座標。"""
    q = p * [side, 1, 1]
    s = S.eye_param(q[:, 0]) * np.where(q[:, 0] > 0, 1, 0) + np.where(q[:, 0] > 0, 0, 9)
    lo, hi = S.lid_curves(s)
    meet = lo + 0.24 * (hi - lo)
    a = np.maximum(S.aperture(q[:, 0], q[:, 2]), 0)
    z = q[:, 2] - S.EYE[2]
    mid = S.corner(np.clip(s, -1, 1))
    upper = z > mid
    edge = np.clip(1 - np.maximum(np.abs(s) - 0.9, 0) / 0.5, 0, 1)
    fall = np.where(upper, np.exp(-((a / 8.5) ** 2)), np.exp(-((a / 5.0) ** 2))) * edge * smooth(q[:, 1], -24, -14)
    dz = np.where(upper, meet - hi, meet - lo) * fall
    new = q.copy()
    new[:, 2] += dz
    # 眼球の丸みに沿わせる
    e = new - S.EYE
    r0 = np.linalg.norm(q - S.EYE, axis=1)
    rc = S.CORNEA_R + 0.9
    f = np.maximum(np.sqrt(np.maximum(rc**2 - e[:, 0] ** 2 - e[:, 2] ** 2, 0)) + S.APEX - S.CORNEA_R, np.sqrt(np.maximum((S.EYE_R + 0.9) ** 2 - e[:, 0] ** 2 - e[:, 2] ** 2, 0)))
    k = np.clip(np.abs(dz) / 3, 0, 1) * smooth(18 - np.hypot(e[:, 0], e[:, 2]), 0, 5)
    new[:, 1] += k * np.maximum(0, S.EYE[1] + f - new[:, 1])
    return (new - q) * [side, 1, 1]


def shrink(b):
    if not LITE:
        return b
    im = Image.open(io.BytesIO(b)); o = io.BytesIO()
    im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(o, 'PNG', optimize=True)
    return o.getvalue()


def lay(parts):
    """帯の組をひとつの網にまとめる。"""
    off, out = 0, [[] for _ in range(6)]
    n = 0
    for v, no, uv, c, f, r in parts:
        for i, a in enumerate((v, no, uv, c, f + off, r + n)):
            out[i].append(a)
        off += len(v)
        n += r.max() + 1
    return [np.concatenate(a) for a in out]


def main():
    rng = np.random.default_rng(20)
    g = Glb()
    g.j['asset']['extras'] = dict(name='フィガロ', unit='m', up='+Y', front='+Z')
    # --- 地肌 ---
    print('head'); v, t = M.extract(S.cat, (-56, 122, 236), (56, 276, 352), 0.9)      # うなじの後ろまで。足りないと体との間に穴があく
    v, t = M.clip(v, t, neck_side(v) + 9)
    q = v - H
    fine = (v - H, t)
    ap = np.where(q[:, 1] > S.EYE[1] - 6, S.aperture(q[:, 0], q[:, 2]), 9)
    hv, ht = M.clip(v, t, np.clip(ap, -9, 9) + 1e-6)
    hv, ht = M.decimate(hv, ht, 6000 if LITE else 9000)
    hv = hv - H
    for s in (1, -1):
        hv, ht = M.lid_margin(hv, ht, s)
    hv, ht, hside = M.lips(hv, ht)
    print('body'); v, t = M.extract(S.cat, (-108, -522, -2), (108, 280, 334), 2.6)
    v, t = M.clip(v, t, 5 - neck_side(v))
    bv, bt = M.decimate(v, t, 8000 if LITE else 15000)
    print('head tris', len(ht), 'body tris', len(bt))
    import skinfit
    skinfit.settle(bv, bt, smooth(5 - neck_side(bv), 6, 45) * (1 - smooth(S.tailness(bv), 0.2, 0.6)))

    print('coat'); hc = coat.HeadCoat(*fine)
    n = 512
    sp = head_surface(n)
    sn = S.gradient(S.head, sp)
    base = hc(sp, sn)
    big = lambda a: np.stack([ni.zoom(a[..., i], TEX / n, order=1, grid_mode=True, mode='nearest') for i in range(3)], -1)
    P, Nn, C = big(sp), fur.unit(big(sn)), big(base)
    # 写真に写る所は毛の一本一本まで写し、写らない所は毛流れに沿って描く
    C = streaks(P, Nn, C)
    raw = np.concatenate([hc(P[i:i + 256], Nn[i:i + 256], True) for i in range(0, TEX, 256)])
    has = np.concatenate([hc.cover(P[i:i + 256], Nn[i:i + 256]) for i in range(0, TEX, 256)])
    C = coat.mix(C, raw, has)
    C = nose_colour(eyelid_colour(C, P), P)
    C[-24:, :24] = 1.0
    white = np.array([12 / TEX, 1 - 12 / TEX])
    jb = io.BytesIO(); Image.fromarray((coat.srgb(C) * 255).round().astype('uint8')).save(jb, 'JPEG', quality=88, subsampling=0)
    tex = g.image(jb.getvalue(), 'image/jpeg', name='head')

    # 地肌の色
    def pads(p, c):
        """肉球：桃色に濃い斑。"""
        ax, f, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
        m = np.zeros(len(p))
        for cx, cf, k in S.PAW:
            u, w = (ax - cx) / k, (f - cf) / k
            for a, b, rx, rf in ((0, 0.5, 7.4, 5.2), (-10, 10.5, 3.1, 4.0), (-3.7, 16, 3.1, 4.2), (3.7, 16, 3.1, 4.2), (10, 10.5, 3.1, 4.0)):
                m = np.maximum(m, 1 - smooth(np.hypot((u - a) / rx, (w - b) / rf), 0.8, 1.15))
        m = m * (1 - smooth(z, 2.0, 5.0))
        bean = coat.mix(np.broadcast_to(coat.hexc(0xc08078), c.shape), coat.hexc(0x4a2c2a), smooth(coat.noise(p / 5.0, 91), 0.1, 0.5))
        return coat.mix(c, bean, m), m

    bn = M.normals(bv, bt)
    bc, _ = pads(bv, coat.body_colour(bv) * 0.85)
    def chin_lit(q, n, k=1.0):
        """顎の裏は白い毛が光を通して明るい。面の向きを前上へ寄せ、口を開けて下を向いても灰色に沈ませない。"""
        a = 0.70 * k * smooth(-q[:, 2], 30, 37) * smooth(q[:, 1], -42, -24) * (1 - smooth(np.abs(q[:, 0]), 26, 40))
        return fur.unit(n + a[:, None] * np.array([0, 0.62, 0.78]))
    hn = chin_lit(hv, M.normals_welded(hv, ht))
    # 首の継ぎ目は体の色へなじませる
    W = [rig.weights(bv)]
    ew, et, en, ec, ewt = [], [], [], [], []
    off = 0
    for side, name in ((1, 'earL'), (-1, 'earR')):
        a, f, inner, uu, tt = M.ear(side)
        nn = M.normals(a, f)
        out = coat.mix(np.broadcast_to(coat.CHAR, a.shape), coat.SILVER, np.clip(0.35 * (1 - smooth(tt, 0.1, 0.6)) + 0.9 * smooth(np.abs(uu), 0.6, 0.9), 0, 1))
        pink = coat.mix(np.broadcast_to(coat.hexc(0xb89d90), a.shape), coat.hexc(0x80625a), smooth(1 - tt, 0.35, 1.0) * (1 - 0.6 * np.abs(uu)))
        pink = coat.mix(pink, coat.hexc(0xcf9a8c), 0.7 * np.exp(-(((uu - 0.86) / 0.2) ** 2) - (((tt - 0.16) / 0.14) ** 2)))
        c = coat.mix(out, pink, inner)
        c = coat.mix(c, coat.hexc(0xc0ad9c), 0.8 * smooth(np.abs(uu), 0.8, 0.98) * inner)
        w = np.zeros((len(a), len(rig.NAMES)))
        k = smooth(tt, 0.0, 0.3)
        w[:, rig.INDEX[name]], w[:, rig.INDEX['head']] = k, 1 - k
        ew.append(w); et.append(f + off); en.append(nn); ec.append(c); ewt.append(a)
        off += len(a)
    for side in (1, -1):
        a, f, d = M.third_eyelid(side)
        c = coat.mix(np.broadcast_to(coat.hexc(0x2b1d1c), a.shape), coat.hexc(0xb59a9b), smooth(d, 0.2, 0.8))
        c = coat.mix(c, coat.hexc(0x9c7675), 0.7 * smooth(d, 1.8, 4.0))
        w = np.zeros((len(a), len(rig.NAMES))); w[:, rig.INDEX['head']] = 1
        ew.append(w); et.append(f + off); en.append(M.normals(a, f)); ec.append(c); ewt.append(a)
        off += len(a)
    for a, f, c, kj, kp in M.mouth(hv, hside):
        w = np.zeros((len(a), len(rig.NAMES))); w[:, rig.INDEX['jaw']] = kj * (1 - kp.sum(1)); w[:, rig.INDEX['head']] = (1 - kj) * (1 - kp.sum(1)); w[:, [rig.INDEX['padL'], rig.INDEX['padR']]] = kp
        ew.append(w); et.append(f + off); en.append(M.normals(a, f)); ec.append(c); ewt.append(a)
        off += len(a)
    ev = np.vstack(ewt); en, ec, ew, et = np.vstack(en), np.vstack(ec), np.vstack(ew), np.vstack(et)
    sv = np.vstack([hv + H, bv, ev + H])
    snn = np.vstack([hn, bn, en])
    sc = np.vstack([np.ones_like(hv), bc, ec])
    suv = np.vstack([head_uv(hv), np.tile(white, (len(bv) + len(ev), 1))])
    st = np.vstack([ht, bt + len(hv), et + len(hv) + len(bv)])

    def head_weights(q, side=0):
        w = rig.weights(q + H)
        # 口のまわりの皮は首に引かれない。上唇だけ引かれると、座ったとき口角が細く割れる
        h = (smooth(q[:, 1], M.CORNER - 16, M.CORNER - 3) * (1 - smooth(np.abs(q[:, 2] - S.lipline(q[:, 0])), 6, 24)))[:, None]
        w = w * (1 - h); w[:, rig.INDEX['head']] += h[:, 0]
        j = M.jaw_share(q, side)[:, None]
        e = np.zeros_like(w); e[:, rig.INDEX['jaw']] = 1
        w = w * (1 - j) + e * j
        for n, k in zip(('padL', 'padR'), M.pads(q, side)):
            w = w * (1 - k[:, None]); w[:, rig.INDEX[n]] += k
        return w
    sw = np.vstack([head_weights(hv, hside), rig.weights(bv), ew])
    morph = {'blinkL': np.zeros_like(sv), 'blinkR': np.zeros_like(sv), 'summer': np.zeros_like(sv)}
    k = len(hv) + len(bv)
    morph['summer'][:k] = (S.snap(S.lean, sv[:k], 4) - sv[:k]) * smooth(S.loft(sv[:k]), 0.2, 1.5)[:, None]      # 夏は下毛が抜けて痩せる
    for k, s in (('blinkL', 1), ('blinkR', -1)):
        morph[k][:len(hv)] = blink(hv, s)
    for i, k in enumerate(('fold', 'lick')):
        morph[k] = np.zeros_like(sv); morph[k][len(hv):len(hv) + len(bv)] = rig.FIX[1][i]
    # 座ると面の向きも変わる。影の付き方を合わせる
    import motion as mo_
    A_, _ = mo_.carry(bv, mo_.sitting()); want = np.einsum('nij,nj->ni', np.linalg.pinv(A_, rcond=0.15), M.normals(mo_.posed(bv, mo_.sitting()), bt))
    bent = np.zeros_like(sv); bent[len(hv):len(hv) + len(bv)] = (fur.unit(want) - M.normals(bv, bt)) * smooth(np.linalg.norm(rig.FIX[1][0], axis=1), 1, 6)[:, None]

    # --- 毛 ---
    print('fur')
    sdf = S.cat
    parts, colours, folds = [], None, set()

    def colour(p, tone, fine=False):
        q = p - H
        gz = fur.head_zone(p)[:, None]
        nrm = S.gradient(S.head, q)
        pr = S.snap(S.head, q, 3)
        c = coat.body_colour(p) * (1 - gz) + hc(pr, nrm, fine) * gz
        u = S.jawline(q[:, 1]) - q[:, 2]
        under = smooth(u, 0, 3) * (1 - smooth(u, 8, 26)) * smooth(q[:, 1], -36, -16) * (1 - smooth(q[:, 1], 6, 16))
        return np.clip(c * (tone * (1 - 0.30 * under * (1 - 0.9 * fur.throat(p)[0])))[:, None], 0, 1)      # 顎の下の影

    def plant(v, t, cover, width, lift, sag, seg, cells, seed, L=None, keep=None, root=0.42, wild=0.0, spread=0.12, lmul=1.0, tip=1.06, vary=0.06, along=False, field=False, puff=True, fine=False, gain=1.0, own=False):
        r = np.random.default_rng(seed)
        if LITE:
            fat = 1.35 if fine else 1.45
            cover, width, seg = cover * (0.95 if fine else 1.35), width * fat, max(2, seg - 1)
        LL = (lambda p: fur.length(p) * lmul)
        dens = lambda p: cover / (np.maximum(LL(p), 0 if fine or along else 17) * np.maximum(1.4 if fine or along else 2.6, LL(p) * width)) * (1 + 0.7 * S.tailness(p))   # 細い尾は外側ほど毛がまばらになるぶん足す
        p = fur.sample(v, t, dens, r, gain)
        p = S.snap(sdf, p, 2)
        if keep is not None:
            p = p[keep(p)]
        l = LL(p) * r.uniform(0.84, 1.12, len(p))
        w = np.maximum(1.4 if fine or along else 2.6, LL(p) * width) * r.uniform(0.8, 1.25, len(p))
        P, Nn, sd = fur.grow(p, l, w, np.broadcast_to(lift, l.shape) * (fur.rise(p) if puff else 1), np.broadcast_to(sag, l.shape), seg, r, sdf, spread=spread, wild=wild)
        # くぼみは暗く
        ao = np.clip(sdf(p + Nn[:, 0] * 45) / 45, 0, 1)
        tone = (1.0 if along else 0.72 + 0.28 * ao) * r.normal(1, vary, len(p)).clip(0.72, 1.3)
        if own:
            c = np.repeat(colour(P[:, 0], tone)[:, None], P.shape[1], 1)
        elif along or field:
            c = np.stack([colour(P[:, k], tone, fine) for k in range(P.shape[1])], 1)
        else:
            # 色は体の上の場所で決まる。束の境目で色が飛ばないよう、毛先の位置の色も混ぜる
            c = np.stack([colour(P[:, k], tone) for k in range(P.shape[1])], 1)
        parts.append(fur.cards(P, Nn, sd, w, r.choice(cells, len(p)), c, root=root, tip=tip, round_=0.08 if along else 0.14, slim=1 - 0.6 * fur.throat(p)[0] * (1 - smooth(fur.throat(p)[1], 22, 45))))      # 喉は根元を細く。切り口が並ぶと生え際の線になる
        print('  cards', len(p))

    def off_eye(p):
        q = p - H
        a = S.aperture(q[:, 0], q[:, 2])
        eye = (a < 2.4) & (q[:, 1] > S.EYE[1] - 8)
        nose = (S.nose_mask(q[:, 0], q[:, 2]) > 0.05) & (q[:, 1] > 10)
        u = S.lipline(q[:, 0]) - q[:, 2]
        mouth = (u > -0.9) & (u < 1.8) & (q[:, 1] > M.CORNER)      # 唇のふちに植えると、口を開けたとき中へ浮く
        return ~(eye | nose | mouth)

    def off_pad(p):
        return p[:, 2] > 2.4

    pick = np.random.default_rng(77)
    tear = lambda p: smooth(np.abs(p[:, 0]), 6, 9) * (1 - smooth(np.abs(p[:, 0]), 22, 27)) * smooth(p[:, 1] - H[1], -16, -8) * (1 - smooth(p[:, 2] - H[2], -9, -5))
    # 写真の細部が乗る顔の前面は毛をまばらに。頬へ向かって短毛→中毛→長毛と少しずつ入れ替える
    # 鼻筋は極短毛。束を置くと斑点に見えるので地肌の絵にまかせる。口元は専用の毛を植える
    bare = lambda p: np.maximum((1 - smooth(np.abs(p[:, 0]), 8, 12)) * smooth(p[:, 1] - H[1], 6, 11), smooth(-(p[:, 2] - H[2]), 13, 24) * smooth(p[:, 1] - H[1], -20, -8))
    face = lambda p: off_eye(p) & (pick.random(len(p)) > bare(p)) & (pick.random(len(p)) < (0.30 + 0.70 * smooth(fur.length(p), 3.5, 8)) * (1 - tear(p)) * (1 - smooth(fur.length(p), 12, 20)))
    mid = lambda p: off_eye(p) & (pick.random(len(p)) < smooth(fur.length(p), 5, 10) * (1 - smooth(fur.length(p), 18, 28)) * (1 - 0.8 * fur.throat(p)[0]))
    ruff = lambda p: off_eye(p) & (pick.random(len(p)) < smooth(fur.length(p), 9, 20) * (1 - 0.8 * fur.throat(p)[0]))
    long4, short4 = ['long0', 'long1', 'long2', 'long0'], ['short0', 'short1', 'short2']
    fv, ft = fine[0] + H, fine[1]
    plant(fv, ft, 3.4, 0.8, 0.26, 0.0, 3, ['short2', 'short3', 'short3'], 1, keep=face, root=0.93, tip=1.04, spread=0.16, vary=0.03, along=True, fine=True)
    # 口元の白い短毛。ひげ袋と顎の輪郭をやわらかくする
    muzzle = lambda p: off_eye(p) & (pick.random(len(p)) < smooth(-(p[:, 2] - H[2]), 13, 24) * smooth(p[:, 1] - H[1], -26, -8) * (1 - smooth(fur.length(p), 9, 16)))
    plant(fv, ft, 3.2, 0.30, 0.16, 0.05, 3, long4, 8, keep=muzzle, root=0.97, tip=1.02, spread=0.16, vary=0.012, along=True)
    plant(fv, ft, 4.6, 0.17, 0.25, 0.08, 4, long4, 6, keep=mid, root=0.88, spread=0.2, vary=0.03, along=True)
    plant(fv, ft, 6.2, 0.13, 0.30, 0.18, 4, long4, 2, keep=ruff, root=0.78, spread=0.18, along=True)
    # 顎の裏から喉：細い毛を密に。頭の皮と首の皮の両方に植えて、継ぎ目をまたぐ
    beard = lambda p: off_eye(p) & (pick.random(len(p)) < fur.throat(p)[0])
    plant(fv, ft, 9.0, 0.085, 0.26, 0.10, 5, long4, 26, keep=beard, root=0.97, tip=1.03, spread=0.13, vary=0.03, along=True)
    plant(bv, bt, 5.0, 0.085, 0.34, 0.20, 5, long4, 27, keep=beard, root=0.97, tip=1.03, spread=0.13, vary=0.03, along=True)
    # 体：下毛、上毛、はねた毛の三層。座りで大きく伸びる所は別に植える（伸びた束は板に見える）
    import motion
    area = lambda v: np.linalg.norm(np.cross(v[bt[:, 1]] - v[bt[:, 0]], v[bt[:, 2]] - v[bt[:, 0]]), axis=1)
    grown = area(motion.posed(bv, motion.sitting())) / np.maximum(area(bv), 1e-6)
    slack = 1 - smooth(grown, 2.6, 4.0)
    # 尾を立てると、付け根の裏の皮が伸びて毛がまばらになる。伸びるぶん多く植える
    rear = smooth(-bv[bt].mean(1)[:, 1], 150, 175)
    lifted = 1 + rear * (np.clip(area(motion.posed(bv, motion.stand())) / np.maximum(area(bv), 1e-6), 1, 3.2) - 1)
    slack = slack * lifted * (1 - rear) + lifted * rear
    # 膝の上で畳まれる皮。毛先を腿につないだ毛（下の flank）で橋を渡す
    c_ = bv[bt].mean(1)
    slack = np.maximum(slack, 0.8 * smooth(c_[:, 1], -58, -34) * (1 - smooth(c_[:, 1], 30, 60)) * smooth(np.abs(c_[:, 0]), 12, 26) * smooth(c_[:, 2], 86, 96) * (1 - smooth(c_[:, 2], 150, 175)))
    plant(bv, bt, 3.0, 0.26, 0.20, 0.10, 3, ['long0', 'long1'], 3, keep=lambda p: off_pad(p) & (pick.random(len(p)) > 0.85 * smooth(p[:, 2] - 0.6 * np.abs(p[:, 0]), 212, 240) * smooth(p[:, 1], 60, 100)), root=0.77, spread=0.08, lmul=0.75, field=True, puff=False, gain=slack)
    withers = smooth(c_[:, 2] - 0.6 * np.abs(c_[:, 0]), 196, 226) * smooth(c_[:, 1], 20, 70)      # 肩の後ろは下毛を減らしてあるので、本数で補う
    plant(bv, bt, 6.4, 0.14, 0.36, 0.30, 4, long4, 4, keep=off_pad, root=0.80, spread=0.10, vary=0.08, field=True, gain=slack * (1 + 0.6 * withers) * (1 + 0.45 * smooth(S.mane(bv[bt].mean(1)), -4, 16) * smooth(bv[bt].mean(1)[:, 2], 130, 160)))
    # 襟巻きの縁：根元の色のまま毛先まで伸ばし、体の上へかぶせる
    rim = lambda p: off_pad(p) & (S.mane(p) > 5) & (p[:, 2] > 128) & (pick.random(len(p)) > smooth(p[:, 2], 205, 235)) & (pick.random(len(p)) < 1 - smooth(S.mane(p), 35, 75))
    plant(bv, bt, 1.9, 0.12, 0.50, 0.46, 5, long4, 12, keep=rim, root=0.84, tip=1.04, spread=0.09, vary=0.06, lmul=1.05, own=True)
    # 座ると皮が伸びて広がる所（腿の付け根）は、座った形の上で毛を植え、立ち姿へ戻して持たせる。立つと畳まれて隠れる
    def fold(pose, cover, L, W, lift, seed, flank=False, thr=(1.4, 2.4), under=False, loaf=False, apron=False):
        r = np.random.default_rng(seed)
        q = motion.posed(bv, pose)
        big = np.linalg.norm(np.cross(q[bt[:, 1]] - q[bt[:, 0]], q[bt[:, 2]] - q[bt[:, 0]]), axis=1) / 2
        c0 = bv[bt].mean(1)
        w = big * (smooth(big / np.maximum(area(bv) / 2, 1e-6), *thr) * (1 - smooth(-c0[:, 1], 165, 185)) * (1 - smooth(c0[:, 1], 42, 66) if under else 1 - smooth(c0[:, 1], 30, 58))) * (smooth(c0[:, 2], 78, 92) * smooth(c0[:, 1], -85, -65) * (1 - smooth(grown, 1.7, 2.5)) if under else smooth(c0[:, 2], 88, 110)) * cover / (L * W)      # すね下には植えない（立つとかかとから飛び出す）
        if loaf:      # 香箱で外へ出る膝と腿の前。毛は後ろ下がりに寝て、膝の丸みに沿う
            w = big * smooth(np.abs(q[bt].mean(1)[:, 0]), 26, 40) * smooth(c0[:, 1], -125, -100) * (1 - smooth(c0[:, 1], -20, 0)) * smooth(c0[:, 2], 84, 98) * (1 - smooth(c0[:, 2], 165, 190)) * smooth(M.normals(q, bt)[bt].mean(1)[:, 0] * np.sign(c0[:, 0]), 0.0, 0.4) * cover / (L * W)
        if flank:      # 腿の上端へ垂れかかる脇腹の毛。伸びない皮だけに植える。白い所は除く
            dark = 1 - smooth(coat.body_colour(c0).mean(1), 0.60, 0.72)
            w = big * dark * smooth(np.abs(c0[:, 0]), 22, 36) * smooth(c0[:, 1], -50, -25) * (1 - smooth(c0[:, 1], 18, 38)) * smooth(c0[:, 2], 118, 134) * (1 - smooth(c0[:, 2], 182, 208)) * (1 - smooth(grown, 1.9, 2.8)) * cover / (L * W)
        if apron:     # 座ると腿の間へ丸く落ちる腹。長い白い毛が下へ流れる
            side = M.normals(bv, bt)[bt].mean(1)[:, 0] * np.sign(c0[:, 0])
            w = big * smooth(c0[:, 1], -212, -192) * (1 - smooth(c0[:, 1], 20, 44)) * smooth(c0[:, 2], 58, 74) * (1 - smooth(c0[:, 2], 150, 170)) * (1 - smooth(side, 0.1, 0.55)) * cover / (L * W)
        # 上を向いた棚のような面は、脇腹から橋を渡した毛で覆うので植えない
        w = w * (1 - 0.9 * smooth(M.normals(q, bt)[bt].mean(1)[:, 2], 0.3, 0.75))
        k = r.choice(len(bt), int(w.sum()), p=w / w.sum())
        a = r.dirichlet([1, 1, 1], len(k))[..., None]
        p, n = (bv[bt[k]] * a).sum(1), fur.unit((M.normals(q, bt)[bt[k]] * a).sum(1))
        A, o = motion.carry(p, pose)
        inv = np.linalg.inv(A)
        ok = (np.linalg.norm(inv, axis=(1, 2)) < (3.0 if flank else 40 if apron else 6)) & off_pad(p)
        p, n, A, o, inv = p[ok], n[ok], A[ok], o[ok], inv[ok]
        x = np.einsum('nij,nj->ni', A, p) + o
        d = np.stack([0.12 * np.sign(p[:, 0]), np.full(len(p), 0.32), np.full(len(p), -1.0)], -1) + r.normal(0, 0.10, p.shape)
        if loaf:
            d = np.stack([0.25 * np.sign(p[:, 0]), np.full(len(p), -0.80), np.full(len(p), -0.62)], -1) + r.normal(0, 0.10, p.shape)
        shelf = smooth(n[:, 2], 0.25, 0.7) * (0 if loaf else 1)      # 棚の上の毛は外へ寝て、縁を越えて垂れる
        d = d * (1 - shelf[:, None]) + shelf[:, None] * (np.stack([1.0 * np.sign(p[:, 0]), np.full(len(p), 0.22), np.full(len(p), -1.0)], -1) + r.normal(0, 0.16, p.shape))
        d = fur.unit(d - (d * n).sum(1, keepdims=True) * n)
        lid = 1 - 0.55 * smooth(n[:, 2], 0.35, 0.8)      # 上を向いた面では細く。太い束は板のふたに見える
        l, wd = L * (1.0 - 0.3 * apron * (1 - smooth(x[:, 2], 15, 60))) * (1 - 0.2 * shelf) * r.uniform(0.75, 1.2, len(p)), W * lid * r.uniform(0.8, 1.25, len(p))
        t = np.linspace(0, 1, 4)[None, :, None]
        P = x[:, None] + l[:, None, None] * (d[:, None] * t + n[:, None] * (lift * (1 - 0.35 * shelf))[:, None, None] * np.sin(t * 1.5) + (-0.10 - 0.55 * shelf)[:, None, None] * np.array([0, 0, 1.0]) * t**2)
        if apron:      # 毛先は床に触れて寝る
            P[..., 2] = np.maximum(P[..., 2], 3 + 0.1 * np.maximum(P[..., 2], 0))
        roll = r.normal(0, 0.3, len(p))[:, None]
        sd = fur.unit(np.cross(d, n)) * np.cos(roll) + n * np.sin(roll)
        back = lambda v: np.einsum('nij,nkj->nki', inv, v)
        # 立つ・座る姿で、周りの毛より上へ飛び出す束と、毛流れを横切る束は植えない
        ends = back(P[:, -1:] - o[:, None])[:, 0]
        sit = motion.sitting(); As, os_ = motion.carry(p, sit)
        now = np.linalg.norm(np.einsum('nij,nj->ni', As, ends - p), axis=1)
        fl = fur.flow(p); ns = S.gradient(sdf, p); fl = fur.unit(fl - (fl * ns).sum(1, keepdims=True) * ns)
        along = (fur.unit(ends - p) * fl).sum(1)
        hi = np.maximum(sdf(ends), sdf(back(P[:, 2:3] - o[:, None])[:, 0]))
        ok = (hi < 24) & ((along > 0.6) if flank else (along > 0.5) | ((hi < 16) & (p[:, 1] < 0)))
        if under:
            ok = (hi < 24) & ((along > 0.55) | (hi < 5)) & (now < 1.5 * l)
        ok &= (along > 0.80) | (p[:, 1] < -5)      # 前脚の後ろで流れを横切る棒毛
        if apron:      # 立つと脚の間に畳まれて隠れる。腹の下へ長く垂れるものだけ除く
            ok = ((hi < 34) | (np.abs(ends[:, 0]) < 28)) & (ends[:, 2] > 46)
        if loaf:
            ok = (hi < 22) & (along > 0.35) & (now < 1.6 * l)
        elif not under and not apron:      # 香箱で外を向き、縦や前へ逆立つ毛は植えない
            al, ol = motion.carry(p, motion.lying())
            v_ = fur.unit(np.einsum('nij,nj->ni', al, ends - p)); x_ = np.einsum('nij,nj->ni', al, p) + ol
            ok &= (v_ @ np.array([0, -0.77, -0.64]) > -0.1) | (np.abs(x_[:, 0]) < 30)
        ok &= rig.weights(p)[:, [i for i, b in enumerate(rig.NAMES) if b[:5] in ('upper', 'forea', 'scapu')]].sum(1) < 0.2      # 前脚につられて刃のように開く
        ok &= ends[:, 2] > np.minimum(p[:, 2] - 4, 40 if under or apron else 64)
        p, n, A, o, inv, x, d, l, wd, P, sd, roll = (a[ok] for a in (p, n, A, o, inv, x, d, l, wd, P, sd, roll))
        if not len(p):
            return
        P0_, sd0 = back(P - o[:, None]), back(np.repeat(sd[:, None], 4, 1))
        n0 = fur.unit(np.einsum('nji,nkj->nki', A, np.repeat(n[:, None], 4, 1)))
        # 狭い皮から生えるので色が単調になる。座った形の上で、毛流れに沿った濃淡をつける
        streak = 1 + 0.34 * coat.noise(np.stack([x[:, 0] / 12, (x[:, 1] - 0.3 * x[:, 2]) / 11, x[:, 2] / 44], -1), 31) + 0.16 * coat.noise(x / 26, 32)
        c = colour(p, (streak * r.normal(0.95, 0.06, len(p))).clip(0.55, 1.3))
        spot = coat.noise(np.stack([x[:, 0] / 30, (x[:, 1] - 0.3 * x[:, 2]) / 24, x[:, 2] / 34], -1), 35) + 0.5 * coat.noise(np.stack([x[:, 0] / 9, (x[:, 1] - 0.3 * x[:, 2]) / 8, x[:, 2] / 40], -1), 36)
        tint = coat.mix(coat.SILVER, coat.CHAR, np.clip(0.5 + 0.95 * spot, 0, 1))
        grey = 1 - smooth(c.mean(1), 0.42, 0.62)      # 白い毛には斑を入れない
        # 腹の白い皮が伸びて腿の外側へ回る所は、腿の色にする
        outer = smooth(np.abs(x[:, 0]), 30, 46) * (smooth(x[:, 2], 8, 24) if loaf else smooth(x[:, 2], 62, 88))
        # 白い皮から生える束は、濃い灰にすると白の中で櫛の歯に見える。明るい灰だけでなじませる
        pale = coat.mix(coat.SILVER, coat.CHAR, np.clip(0.12 + 0.30 * spot, 0, 0.45))
        tint = coat.mix(pale, tint, grey)
        if seed == 9:      # 腿の前。まわりが白いので濃い束は隙間に見える
            tint = pale; grey = 1.4 * grey
        if apron:
            white = coat.hexc(0xf4efe8) * (streak * r.normal(1.0, 0.03, len(p))).clip(0.86, 1.06)[:, None]
            c = coat.mix(c, white, 0.9 * (1 - smooth(np.abs(x[:, 0]), 48, 70))); tint = c
        c = coat.mix(c, tint, np.full(len(c), 0.72) if flank else np.maximum((0.35 if loaf else 0.6) * grey, (0.62 if loaf else 0.8) * outer * (1 - grey)))
        folds.add(len(parts))
        parts.append(fur.cards(P0_, n0, sd0, wd, r.choice(['long0', 'long1'], len(p)), c, root=0.86, tip=1.04, round_=0.14, slim=0.3))
        print('  fold cards', len(p))

    fold(motion.sitting(), 5.5, 40, 7.0 if LITE else 4.5, 0.42, 9)
    fold(motion.sitting(), 3.2, 66, 5.0 if LITE else 3.6, 0.30, 10, True)
    fold(motion.sleeping(), 5.0, 50, 7.0 if LITE else 4.8, 0.42, 13, thr=(0.7, 1.1), under=True)      # 丸まって寝ると伸びる外側の脇腹
    fold(motion.stretching()[int(2.3 * motion.FPS)], 5.0, 44, 6.0 if LITE else 4.4, 0.24, 19, thr=(1.05, 1.7), under=True)      # のびで胸を落とすと伸びる、ひじの後ろから腹
    fold(motion.sitting(), 11.0, 40, 6.0 if LITE else 4.4, 0.30, 23, apron=True)
    fold(motion.lying(), 13.0, 36, 4.2 if LITE else 3.2, 0.26, 17, loaf=True)
    plant(bv, bt, 0.9, 0.15, 0.42, 0.28, 4, ['long2', 'long3', 'long3'], 5, keep=lambda p: off_pad(p) & (fur.length(p) > 16), root=0.82, wild=0.01, spread=0.10, lmul=1.02, tip=1.05, vary=0.08, field=True, gain=1 - smooth(grown, 1.6, 2.4))

    # 繕い：首をすくめる・座るなどで皮がふくらみ、毛より外へ出る所を探して、その姿の上で毛を足す。
    # 足す毛は、全長にわたって真下の皮についていく（cling）。根元の皮だけにつけると、別の姿で棒のように突き出す
    follow = lambda root, reach: 0.6 * fur.throat(root)[0] * fur.head_zone(root) * smooth(reach, 8, 45)      # 喉の毛先が、下の皮の動きにつれる割合
    cling = {}
    def mend(pose, seed, L=46, W=4.2 if LITE else 3.0, seg=7):
        from scipy.spatial import cKDTree
        r = np.random.default_rng(seed)
        q = motion.posed(bv, pose); n0, n1 = M.normals(bv, bt), M.normals(q, bt)
        c0, c1, nq = bv[bt].mean(1), q[bt].mean(1), n1[bt].mean(1)
        # 襟と胸の白い所だけ。前脚につれる皮は除く
        limb = rig.weights(c0)[:, [i for i, b in enumerate(rig.NAMES) if b[:5] in ('upper', 'forea')]].sum(1)
        zone = smooth(c0[:, 1], 78, 100) * smooth(c0[:, 2], 128, 150) * smooth(coat.body_colour(c0).mean(1), 0.60, 0.72) * (1 - smooth(limb, 0.15, 0.4))
        Mh, bh = (a[rig.INDEX['head']] for a in motion.bones(pose))      # 頭の中に隠れている皮は除く。首をすくめて外へ出た皮は残す
        zone = zone * smooth(S.head((c1 - bh) @ np.linalg.inv(Mh).T - H), -1, 2)
        pts, way, wide = [], [], []
        for a, (v, _, _, _, _, i) in enumerate(parts):
            k = len(v) // (i.max() + 1) // 2
            m = v.reshape(-1, k, 2, 3); mid = m.mean(2); wd = np.linalg.norm(m[:, :, 1] - m[:, :, 0], axis=-1)
            on = mid[:, 0, 1] > 60
            if not on.any():
                continue
            mid, wd = mid[on], wd[on]
            t = np.linspace(0, k - 1, 9); j = np.minimum(t.astype(int), k - 2); u = (t - j)[None, :, None]
            line = mid[:, j] * (1 - u) + mid[:, j + 1] * u
            if a in cling:
                g_ = cling[a][on][:, np.round(t).astype(int)].reshape(-1, 3)
                A, o = motion.carry(g_, pose); y = (np.einsum('nij,nj->ni', A, line.reshape(-1, 3)) + o).reshape(-1, 9, 3)
            else:
                A, o = motion.carry(mid[:, 0], pose)
                y = np.einsum('nij,nkj->nki', A, line) + o[:, None]
                own = fur.throat(mid[:, 0])[0] > 0.02
                if own.any():
                    p = line[own]; A, o = motion.carry(p.reshape(-1, 3), pose)
                    m = follow(p[:, :1], np.linalg.norm(p - p[:, :1], axis=-1))[..., None]
                    y[own] = y[own] * (1 - m) + (np.einsum('nij,nj->ni', A, p.reshape(-1, 3)) + o).reshape(-1, 9, 3) * m
            d = np.gradient(y, axis=1)
            pts.append(y.reshape(-1, 3)); way.append(d.reshape(-1, 3)); wide.append((np.linalg.norm(d, axis=-1) * (wd[:, j] * (1 - u[..., 0]) + wd[:, j + 1] * u[..., 0]) * (1 - 0.65 * np.linspace(0, 1, 9))).ravel())      # 毛先ほど透ける
        pts, way, wide = np.vstack(pts), np.vstack(way), np.concatenate(wide)
        R = 9.0
        look = np.nonzero(zone > 0.02)[0]
        dist, ix = cKDTree(pts).query(c1[look], 60, distance_upper_bound=26, workers=2)
        ok = np.isfinite(dist); ix = np.where(ok, ix, 0)
        e = pts[ix] - c1[look][:, None]; h = (e * nq[look][:, None]).sum(-1)
        side = np.linalg.norm(e - h[..., None] * nq[look][:, None], axis=-1)
        cover = ((ok & (h > 1.5) & (side < R)) * wide[ix]).sum(1) / (np.pi * R * R)
        need = np.zeros(len(bt)); need[look] = zone[look] * (1 - smooth(cover, 1.0, 3.0))
        flow_ = np.zeros((len(bt), 3)); flow_[look] = (way[ix] * np.where(ok, np.exp(-(np.where(ok, dist, 0) / 14) ** 2), 0)[..., None]).sum(1)
        big = np.linalg.norm(np.cross(q[bt[:, 1]] - q[bt[:, 0]], q[bt[:, 2]] - q[bt[:, 0]]), axis=1) / 2
        # 皮の上をたどるための点（動かした位置、立ち姿の位置、両方の法線）
        w = big * (c0[:, 1] > 55); kd = r.choice(len(bt), 90000, p=w / w.sum()); a = r.dirichlet([1, 1, 1], len(kd))[..., None]
        X, Q, N1, N0 = ((g_[bt[kd]] * a).sum(1) for g_ in (q, bv, n1, n0)); N1, N0 = fur.unit(N1), fur.unit(N0)
        skin_ = cKDTree(X)
        def step(x, n):
            dd, g_ = skin_.query(x, 12, workers=2)
            return g_[np.arange(len(x)), np.argmin(dd + 30 * ((N1[g_] * n[:, None]).sum(-1) < 0.2), 1)]
        w = big * need * 8.0 / (L * W); m = int(w.sum())
        k = r.choice(len(bt), m, p=w / w.sum())
        x, n = (q[bt[k]] * r.dirichlet([1, 1, 1], m)[..., None]).sum(1), fur.unit(nq[k])
        aim = fur.unit(fur.unit(flow_[k]) * 0.8 + np.array([0, 0.05, -0.6]) + r.normal(0, 0.09, (m, 3)))
        l = L * r.uniform(0.75, 1.25, m); ds = l / (seg - 1)
        lie_ = lambda d, n: fur.unit(d - (d * n).sum(1, keepdims=True) * n)
        g_ = step(x, n)
        for _ in range(3):      # 根元は、足りない所より少し上流に置く
            g_ = step(X[g_] - lie_(aim, N1[g_]) * (0.13 * l)[:, None], N1[g_])
        path = [g_]
        for _ in range(seg - 1):
            g_ = step(X[g_] + lie_(aim, N1[g_]) * ds[:, None], N1[g_]); path.append(g_)
        path = np.stack(path, 1)
        # 折れた皮をまたいで飛ぶ束、別の姿で伸びきる束は植えない
        long_ = lambda y: np.linalg.norm(np.diff(y, axis=1), axis=-1)
        ok = (long_(X[path]) < 1.9 * ds[:, None]).all(1)
        for other in rests + [None]:
            y = Q[path] if other is None else motion.posed(Q[path].reshape(-1, 3), other).reshape(m, seg, 3)
            ok &= (long_(y) < 2.4 * ds[:, None]).all(1) & (long_(y).sum(1) < 1.6 * l)
        path, l = path[ok], l[ok]; m = len(l)
        print('  mend', round(float((big * need).sum()) / 100, 1), 'cm2', m, '/', len(ok))
        smoothen = lambda y: np.concatenate([y[:, :1], (y[:, :-2] + 2 * y[:, 1:-1] + y[:, 2:]) / 4, y[:, -1:]], 1)
        root_, nr = smoothen(Q[path]), fur.unit(smoothen(N0[path]))
        t = np.linspace(0, 1, seg)[None, :, None]
        P = root_ + nr * (2.0 + 8.0 * np.sin(np.pi * np.minimum(t * 0.75, 1)) * r.uniform(0.6, 1.3, (m, 1, 1)))
        d = np.gradient(P, axis=1)
        roll = r.normal(0, 0.25, m)[:, None, None]
        sd = fur.unit(np.cross(d, nr)) * np.cos(roll) + nr * np.sin(roll)
        A, _ = motion.carry(root_.reshape(-1, 3), pose)      # 皮が伸びるぶん、立ち姿では細く持つ
        grow_ = np.linalg.norm(np.einsum('nij,nj->ni', A, sd.reshape(-1, 3)), axis=1).reshape(m, seg, 1)
        sd = sd / np.clip(grow_, 0.8, 2.0)
        tone = r.normal(1.0, 0.04, m)
        c = np.stack([colour(root_[:, i], tone) for i in range(seg)], 1)
        folds.add(len(parts)); cling[len(parts)] = root_
        parts.append(fur.cards(P, nr, sd, W * r.uniform(0.8, 1.25, m), r.choice(long4, m), c, root=0.96, tip=1.04, round_=0.10, slim=0.3))
    rests = [motion.lying(), motion.sitting(), motion.stand()]
    for i, k in enumerate((0, 0, 0, 1, 1, 2, 2)):      # 足りなくなるまで数回
        mend(rests[k], 40 + i)
    anchor = np.concatenate([np.repeat(cling[i].reshape(-1, 3), 2, 0) if i in cling else np.full((len(a[0]), 3), np.nan) for i, a in enumerate(parts)])
    fv0, fn0, fuv, fc, ff, fr = lay(parts)
    # --- 耳の毛：裏は短く、縁は薄く、内側は淡い長毛がまばらに ---
    def ear_fur(side):
        r = np.random.default_rng(60)
        out = []
        m = 760
        u, tt = r.uniform(-0.96, 0.96, m), r.uniform(0.02, 0.93, m) ** 0.9
        p = S.ear(u, tt); up = fur.unit(S.ear(u, np.minimum(tt + 0.06, 1)) - p)
        du = S.ear(np.minimum(u + 0.05, 1), tt) - S.ear(np.maximum(u - 0.05, -1), tt)
        n = fur.unit(np.cross(du, up)); n = n * np.sign((n * [0.3, -0.9, 0.1]).sum(1, keepdims=True))
        L = 6.5 + 13 * (1 - smooth(tt, 0.0, 0.32))
        P = np.stack([p + (up * k + n * 0.16 * np.sin(k * 1.6)) * L[:, None] for k in (0, 0.5, 1.0)], 1)
        lim = 1.0
        c = coat.mix(np.broadcast_to(coat.CHAR, p.shape), coat.SILVER, np.clip(0.55 * (1 - smooth(tt, 0.05, 0.5)) + 0.12 * r.random(m) + 0.95 * smooth(np.abs(u), 0.5, 0.82), 0, 1)) * 1.15
        out.append(fur.cards(P, np.repeat(n[:, None], 3, 1), fur.unit(np.cross(up, n))[:, None].repeat(3, 1), np.full(m, 6.0), r.choice(['short0', 'short1'], m), c, root=0.85))
        # 飾り毛：内縁の根元から外へ、扇のように
        m = 420
        tt = r.uniform(0.02, 0.92, m); u = -0.99 + 1.35 * r.random(m) ** 1.5
        p = S.ear(u, tt, True)
        across = fur.unit(S.ear(np.full(m, 0.7), tt) - p)
        opening = np.array([0.28, 0.92, 0.12])
        d = fur.unit(across * r.uniform(0.6, 1.0, (m, 1)) + opening * r.uniform(0.25, 0.65, (m, 1)) + np.array([0.1, 0, 0.5]) * r.uniform(0.2, 1, (m, 1)))
        L = r.uniform(17, 32, m) * (1 - 0.45 * tt)
        P = np.stack([p + d * (L * k)[:, None] + np.array([0.15, -0.25, 0.1]) * (L * k * k * 0.6)[:, None] for k in (0, 0.33, 0.66, 1.0)], 1)
        c = coat.mix(np.broadcast_to(coat.hexc(0xfbf8f3), p.shape), coat.CREAM, 0.45 * r.random(m))      # 耳の中の長い毛は白い
        sd = fur.unit(np.cross(d, opening))[:, None].repeat(4, 1)
        out.append(fur.cards(P, np.tile(fur.unit(np.array([0, 0.85, 0.5])), (m, 4, 1)), sd, r.uniform(2.6, 4.8, m), r.choice(['long3', 'long3', 'long2'], m), c, root=0.92, tip=1.1))
        v, no, uv, c, f, rr = lay(out)
        return (v * [side, 1, 1] + H, no * [side, 1, 1], uv, c, f, rr)
    ears = [ear_fur(1), ear_fur(-1)]
    # --- ひげと眉毛 ---
    def whiskers(side):
        r = np.random.default_rng(70)
        rows = []
        for row in range(4):
            for k in range(5):
                rows.append((8.5 + 2.4 * k + 0.6 * row, -23.5 - 2.5 * row - 0.2 * k, r.uniform(38, 66) * (0.7 + 0.12 * k), row))
        root, dirs, L = [], [], []
        for x, z, l, row in rows:
            fr = np.linspace(-10, 26, 400)
            d = S.head(np.stack([np.full_like(fr, x), fr, np.full_like(fr, z)], -1))
            root.append((x, fr[np.where(d < 0)[0].max()] - 0.3, z)); L.append(l)
            dirs.append((1, 0.28 - 0.03 * x, 0.16 - 0.15 * row))
        for k in range(5):
            root.append((13 + 2.0 * k, 4 - 1.2 * k, 14.5 + 0.6 * k)); dirs.append((0.35 + 0.1 * k, 0.55, 0.9)); L.append(r.uniform(24, 38))
        root = np.array(root); root[-5:] = S.snap(S.head, root[-5:], 5)
        dirs, L = fur.unit(np.array(dirs) + r.normal(0, 0.05, (len(dirs), 3))), np.array(L)
        k = np.linspace(0, 1, 7)[None, :, None]
        bend = np.array([0.0, -0.55, -0.42])
        P = root[:, None] + dirs[:, None] * L[:, None, None] * k + bend * L[:, None, None] * k**2 * 0.55
        return fur.hairs(P * [side, 1, 1] + H, np.full(len(L), 0.62), np.tile(coat.hexc(0xfbf6ee), (len(L), 1)))
    wh = lay([whiskers(1), whiskers(-1)])

    root = np.unique(fr, return_index=True)[1]
    rp = (fv0[root] + fv0[root + 1]) / 2
    hz = fur.head_zone(rp)
    w = rig.weights(rp)
    hw = head_weights(rp - H)
    w = w * (1 - hz[:, None]) + hw * hz[:, None]
    fw = w[fr]
    # 尾の付け根：根元は背、毛先は尾の骨につける。尾を立てると背の毛が尾へ沿って曲がり、流れが途切れない
    ids = np.concatenate([np.full(a[5].max() + 1, i in folds) for i, a in enumerate(parts)])
    k = np.repeat((fv0[::2] + fv0[1::2]) / 2, 2, 0)
    held = smooth(w[:, [rig.INDEX[f'tail{i + 1}'] for i in range(rig.TAILS)]].sum(1), 0.5, 0.9)      # 尾に生える毛
    # 顎の下から襟巻きへかぶさる毛も、毛先は喉と胸の動きにつれる
    a = np.nonzero((fur.throat(rp)[0] * ~ids)[fr] > 0.02)[0]
    m = follow(rp[fr[a]], np.linalg.norm(k[a] - rp[fr[a]], axis=1))[:, None]
    fw[a] = fw[a] * (1 - m) + rig.weights(k[a]) * m
    # 脇腹の毛も毛先は腿の骨へ。座ると脇腹から腿へ橋を渡し、膝の上の折れ目を覆う
    flank = smooth(rp[:, 1], -58, -34) * (1 - smooth(rp[:, 1], 40, 70)) * smooth(np.abs(rp[:, 0]), 10, 24) * smooth(rp[:, 2], 86, 96) * (1 - smooth(rp[:, 2], 200, 225))
    on = np.maximum(smooth(-rp[:, 1], 88, 112) * smooth(rp[:, 2], 220, 238), held) * (~ids)
    a = np.nonzero(on[fr] > 0)[0]
    m = on[fr[a]][:, None]
    fw[a] = fw[a] * (1 - m) + rig.weights(k[a]) * m
    a = np.nonzero((flank * ~ids)[fr] > 0)[0]
    tip = rig.weights(k[a])
    for s in 'LR':      # 毛先が腿にかかる分だけ flank の骨へ
        j = [rig.INDEX['thigh' + s], rig.INDEX['haunch' + s]]
        m = (flank[fr[a]] * np.maximum(0, tip[:, j].sum(1) - w[fr[a]][:, j].sum(1)))[:, None]
        fw[a] = fw[a] * (1 - m); fw[a, rig.INDEX['flank' + s]] += m[:, 0]
    held_ = np.isfinite(anchor[:, 0]); fw[held_] = rig.weights(anchor[held_])
    # 櫛入れ：よく見る姿で毛流れを横切る束を抜き、色をなじませる
    M_ = motion
    clip = M_.clips(); at_ = lambda k, *ts: [clip[k][int(t * M_.FPS)] for t in ts]
    look = [M_.stand(), M_.sitting(), M_.lying(), M_.sleeping()] + at_('groom', 2.05, 6.75) + at_('stretch', 2.3) + at_('walk', 0, 0.27, 0.53)
    keep, fc = fur.comb(fv0, fn0, fr, fw, [(*M_.bones(p), M_.folded(p)) for p in look], fc, (hz < 0.2) & (w[:, [rig.INDEX[f'tail{i + 1}'] for i in range(rig.TAILS)]].sum(1) < 0.3), ids, rig.fix(rp) * (1 - hz[:, None, None]))
    kv = keep[fr]; at = np.cumsum(kv) - 1
    ff = at[ff[kv[ff[:, 0]]]]; fr = (np.cumsum(keep) - 1)[fr[kv]]
    fv0, fn0, fuv, fc, fw = (x[kv] for x in (fv0, fn0, fuv, fc, fw)); anchor = anchor[kv]; held_ = held_[kv]; rp, hz, w, ids = rp[keep], hz[keep], w[keep], ids[keep]
    for e, name in zip(ears, ('earL', 'earR')):
        a = np.zeros((len(e[0]), len(rig.NAMES))); a[:, rig.INDEX[name]] = 1; fw = np.vstack([fw, a])
    a = np.zeros((len(wh[0]), len(rig.NAMES))); i = np.unique(wh[5], return_index=True)[1]; c = wh[0][i][wh[5]] - H
    for n, k in (('padL', c[:, 0] > 0), ('padR', c[:, 0] <= 0)):      # ひげはひげ袋と一緒に動き、眉の毛は頭のまま
        a[:, rig.INDEX[n]] = 0.95 * k * (c[:, 2] < 0)
    a[:, rig.INDEX['head']] = 1 - a.sum(1); fw = np.vstack([fw, a])
    fn0 = chin_lit((rp - H)[fr], fn0, hz[fr])
    nfur = len(fv0)
    fv0, fn0, fuv, fc, ff, fr2 = lay([(fv0, fn0, fuv, fc, ff, fr)] + ears + [wh])
    r0 = np.unique(fr2, return_index=True)[1]
    reach = np.linalg.norm(fv0 - fv0[r0][fr2], axis=1) / 80
    sway = np.c_[reach * (1 - 0.85 * (np.arange(len(fv0)) >= nfur)), np.random.default_rng(3).random(len(r0))[fr2]]
    fmorph = {}
    for k, sd in (('blinkL', 1), ('blinkR', -1)):
        d = np.zeros_like(fv0)
        rd = blink(rp - H, sd) * (hz > 0.5)[:, None]
        d[:nfur] = rd[fr]
        fmorph[k] = d
    lidded = (np.abs(fmorph['blinkL']) + np.abs(fmorph['blinkR'])).max(1) > 0.02
    onface = lidded[ff].any(1)
    print('fur verts', len(fv0), 'tris', len(ff))

    # --- 骨 ---
    nodes = []
    for i, (name, par, pos) in enumerate(rig.JOINTS):
        rel = np.array(pos, float) - (rig.POS[rig.PARENT[i]] if par else 0)
        nodes.append(g.node(nodes[rig.PARENT[i]] if par else None, name=name, translation=(axis(rel) * 0.001).tolist()))
    ibm = np.tile(np.eye(4), (len(nodes), 1, 1))
    ibm[:, :3, 3] = -axis(rig.POS) * 0.001
    ibm[:, :3, :3] *= STEP
    g.j['skins'].append(dict(joints=nodes, skeleton=nodes[0], inverseBindMatrices=g.acc(ibm.transpose(0, 2, 1).astype('f4'), 'MAT4')))
    skin = g.material(name='skin', pbrMetallicRoughness=dict(baseColorTexture=dict(index=tex), metallicFactor=0, roughnessFactor=0.72))
    ft_ = g.image(shrink(atlas()), name='strands')
    hair = g.material(name='fur', pbrMetallicRoughness=dict(baseColorTexture=dict(index=ft_), metallicFactor=0, roughnessFactor=0.85), alphaMode='MASK', alphaCutoff=0.35, doubleSided=True)
    j, w4 = rig.top4(sw)
    g.node(name='figaro_skin', mesh=g.mesh('skin', sv, snn, st, skin, suv, sc, j, w4, morph, bend=dict(fold=bent)), skin=0)
    j, w4 = rig.top4(fw)
    # 夏毛への変形。耳とひげは変えない
    rc = (fv0[r0] + fv0[r0 + 1]) / 2
    warm = np.zeros_like(fv0); warm[:nfur] = fur.summer(fv0[:nfur], rc[fr2[:nfur]], S.lean)
    shift = np.zeros((len(fv0), 2, 3)); shift[:nfur] = (rig.fix(rp) * (1 - hz[:, None, None]))[fr2[:nfur]]      # 毛は根元の皮と一緒に動く
    shift[:nfur][held_] = rig.fix(anchor[held_]); warm[:nfur][held_] = 0
    # 座った形の上で植えた束は、もう座りの向きを持っている
    tilt = np.zeros_like(fv0); tilt[:nfur] = (rig.near(rp, bent[len(hv):len(hv) + len(bv)]) * ((~ids) * (1 - hz))[:, None])[fr2[:nfur]]
    for nm, tri, mo in (('fur', ff[~onface], False), ('furFace', ff[onface], True)):
        u, i = np.unique(tri, return_inverse=True)
        g.node(name='figaro_' + nm, mesh=g.mesh(nm, fv0[u], fn0[u], i.reshape(-1, 3), hair, fuv[u], fc[u], j[u], w4[u], {k: d[u] for k, d in fmorph.items()} if mo else dict(summer=warm[u], fold=shift[u, 0], lick=shift[u, 1]), sway[u], None if mo else dict(fold=tilt[u])), skin=0)

    # --- 目 ---
    E = M.eye_parts()
    iris = g.image(iris_texture(), name='iris')
    g.j['samplers'].append(dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=33071)); g.j['textures'][iris]['sampler'] = 1
    m_scl = g.material(name='sclera', pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1], metallicFactor=0, roughnessFactor=0.3))
    m_iris = g.material(name='iris', pbrMetallicRoughness=dict(baseColorTexture=dict(index=iris), metallicFactor=0, roughnessFactor=0.55))
    m_pit = g.material(name='pupil', pbrMetallicRoughness=dict(baseColorFactor=[0.004, 0.004, 0.005, 1], metallicFactor=0, roughnessFactor=1))
    m_cor = g.material(name='cornea', pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1], metallicFactor=0, roughnessFactor=0.03), alphaMode='BLEND')
    sv_, sf = E['sclera']
    d = np.hypot(sv_[:, 0], sv_[:, 2])
    c = coat.mix(np.broadcast_to(coat.hexc(0x8f7168), sv_.shape), coat.hexc(0x3a2a24), 1 - smooth(sv_[:, 1], 3.0, 5.6) * 0 - smooth(d, 9.0, 10.2))
    ms = g.mesh('sclera', sv_, M.normals(sv_, sf), sf, m_scl, col=c)
    iv, f, uv = E['iris']
    n5 = M.normals(iv[0.5], f)
    mi = g.mesh('iris', iv[0.5], n5, f, m_iris, uv=uv, morphs=dict(pupilSlit=iv[0] - iv[0.5], pupilWide=iv[1] - iv[0.5]))
    mp = g.mesh('pupil', E['pit'][0], M.normals(*E['pit']), E['pit'][1], m_pit)
    cv = E['cornea'][0]
    d = np.hypot(cv[:, 0], cv[:, 2]) / M.LIMBUS
    # 上まぶたの落とす影と、縁の暗がり
    al = np.maximum(0.62 * smooth(cv[:, 2] / M.LIMBUS, 0.30, 0.92), 0.25 * smooth(d, 0.9, 1.0)) + 0.02
    mc = g.mesh('cornea', cv, M.normals(*E['cornea']), E['cornea'][1], m_cor, col=np.c_[np.tile([0.012, 0.010, 0.010], (len(cv), 1)), al])
    for s in 'LR':
        b = nodes[rig.INDEX['eye' + s]]
        for nm, me in (('sclera', ms), ('iris', mi), ('pupil', mp), ('cornea', mc)):
            g.node(b, name=nm + s, mesh=me)
    # --- 舌 --- 口の中に畳んでおき、なめるときだけ伸ばす
    U, V = np.meshgrid(np.linspace(0, 1, 13), np.linspace(-1, 1, 9), indexing='ij')
    half = 6.6 * np.sqrt(np.clip(1 - np.clip((U - 0.72) / 0.29, 0, 1) ** 2, 0, 1)) * (0.86 + 0.14 * np.sin(np.pi * U))
    top = np.stack([V * half, 40 * U, 4.2 * S.smooth(U, 0.0, 0.32) - 9 * U**2.4 - 1.1 * (1 - V**2) * (0.3 + 0.7 * U)], -1).reshape(-1, 3)
    n0 = len(top); bot = top - [0, 0, 1]; bot[:, 2] -= 1.6 * (1 - V.ravel() ** 2)
    q = np.array([[i * 9 + k, (i + 1) * 9 + k, (i + 1) * 9 + k + 1, i * 9 + k + 1] for i in range(12) for k in range(8)])
    tt = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); tt = np.vstack([tt, tt[:, ::-1] + n0]); tv = np.vstack([top, bot])
    m_ton = g.material(name='tongue', pbrMetallicRoughness=dict(baseColorFactor=[0.31, 0.050, 0.060, 1], metallicFactor=0, roughnessFactor=0.45), doubleSided=True)
    g.j['nodes'][nodes[rig.INDEX['tongue']]]['scale'] = [0.001] * 3
    g.node(nodes[rig.INDEX['tongue']], name='tongueMesh', mesh=g.mesh('tongue', tv, M.normals(tv, tt), tt, m_ton))
    import pickle
    pickle.dump((g, nodes), open(CACHE, 'wb'))
    finish(g, nodes, len(st) + len(ff))


def finish(g, nodes, tris=0):
    import motion
    import os
    motion.write(g, nodes)
    g.save(OUT)
    print('saved', OUT, round(os.path.getsize(OUT) / 1e6, 2), 'MB  tris', tris)


if __name__ == '__main__':
    if '--motion' in sys.argv:      # 形と毛はそのまま、動きだけ作り直す
        import pickle
        finish(*pickle.load(open(CACHE, 'rb')))
    else:
        main()
