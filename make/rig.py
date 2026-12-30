"""骨格。名前・親・位置（世界mm）と、皮膚の重みづけ。"""
import numpy as np
import shape as S

H = S.HEAD
F, K = S.LEG['fore'], S.LEG['hind']
JOINTS = [
    ('root', None, (0, 0, 0)),
    ('hips', 'root', (0, -128, 200)),
    ('spine1', 'hips', (0, -72, 204)),
    ('spine2', 'spine1', (0, -10, 204)),
    ('chest', 'spine2', (0, 52, 206)),
    ('neck1', 'chest', (0, 128, 216)),
    ('neck2', 'neck1', (0, 160, 246)),
    ('head', 'neck2', tuple(H + [0, -52, -14])),
    ('jaw', 'head', tuple(H + [0, -36, -22])),      # 顎の関節は耳の穴のすぐ前。下顎の長さは関節から唇まで約60mm
]
for s, k in (('L', 1), ('R', -1)):
    m = lambda p: (k * p[0], p[1], p[2])
    JOINTS += [
        ('ear' + s, 'head', tuple(H + [k * 33, -40, 20])),
        ('eye' + s, 'head', tuple(H + S.EYE * [k, 1, 1])),
        ('scapula' + s, 'chest', (k * 17, 92, 230)),
        ('upperarm' + s, 'scapula' + s, m(F[0])),
        ('forearm' + s, 'upperarm' + s, m(F[1])),
        ('hand' + s, 'forearm' + s, m(F[2])),
        ('fingers' + s, 'hand' + s, m(F[3])),
        ('thigh' + s, 'hips', m(K[0])),
        ('shin' + s, 'thigh' + s, m(K[1])),
        ('foot' + s, 'shin' + s, m(K[2])),
        ('toes' + s, 'foot' + s, m(K[3])),
    ]
TAILS = 12
a, b = np.array(S.TAIL, float)
for i in range(TAILS):
    JOINTS.append((f'tail{i + 1}', 'hips' if i == 0 else f'tail{i}', tuple(a + (b - a) * i / TAILS)))
# ふくらみの骨。座ると腹と腿の肉・毛が横へ張り出す。息づかいにも使う（伸縮だけ、子は持たない）
JOINTS += [('belly', 'spine1', (0, -30, 206)), ('haunchL', 'thighL', (24, -160, 176)), ('haunchR', 'thighR', (-24, -160, 176)),
           ('rump', 'hips', (0, -118, 172)),
           ('nape', 'neck2', (0, 150, 290)),
           ('flankL', 'spine1', (24, -160, 176)), ('flankR', 'spine1', (-24, -160, 176)),
           ('tongue', 'jaw', tuple(H + [0, 14, -32.5])), ('padL', 'head', tuple(H + [10, 10, -24])), ('padR', 'head', tuple(H + [-10, 10, -24]))]      # うなじ。首を畳むと沈み、頭の後ろにこぶを作らない。flank は脇腹の毛先用：立つ・歩くと胴に、座ると腿につく
NAMES = [j[0] for j in JOINTS]
INDEX = {n: i for i, n in enumerate(NAMES)}
PARENT = [INDEX[j[1]] if j[1] else -1 for j in JOINTS]
POS = np.array([j[2] for j in JOINTS], float)

# 重みを計る線分：骨、始点、終点、その骨のまわりの肉の太さ
SEG = [('hips', (0, -185, 205), (0, -100, 200), 46), ('spine1', (0, -100, 200), (0, -41, 190), 46), ('spine2', (0, -41, 190), (0, 21, 186), 46),
       ('chest', (0, 21, 186), (0, 122, 196), 48), ('neck1', (0, 122, 212), (0, 158, 242), 42), ('neck2', (0, 158, 242), (0, 182, 270), 36),
       ('head', tuple(H + [0, -42, -4]), tuple(H + [0, -8, -8]), 38)]
for s, k in (('L', 1), ('R', -1)):
    m = lambda p: (k * p[0], p[1], p[2])
    SEG += [('scapula' + s, (k * 24, 88, 226), (k * 30, 112, 190), 20), ('upperarm' + s, m(F[0]), m(F[1]), 19), ('forearm' + s, m(F[1]), m(F[2]), 13),
            ('hand' + s, m(F[2]), m(F[3]), 11), ('fingers' + s, m(F[3]), m(F[4]), 11),
            ('thigh' + s, (k * 32, -140, 184), m(K[1]), 30), ('shin' + s, m(K[1]), m(K[2]), 15), ('foot' + s, m(K[2]), m(K[3]), 10), ('toes' + s, m(K[3]), m(K[4]), 11)]
for i in range(TAILS):
    SEG.append((f'tail{i + 1}', tuple(a + (b - a) * i / TAILS), tuple(a + (b - a) * (i + 1) / TAILS), 13 - 0.2 * i))


def NAPE(p):
    top = p[:, 2] - 0.55 * np.abs(p[:, 0])
    return 0.86 * np.exp(-(((p[:, 1] - 151) / np.where(p[:, 1] > 151, 27, 30)) ** 2)) * S.smooth(top, 226, 276)


FIT = None      # skinfit で直した分（皮の頂点の木、重みの差）


def weights(p):
    """点 p の骨の重み。皮の頂点で解き直した差を、近い皮から写し取って足す。"""
    w = plain(p)
    if FIT is not None:
        d, i = FIT[0].query(p, 6)
        k = 1 / (d + 0.7) ** 4; k /= k.sum(1, keepdims=True)
        w = np.maximum(w + (FIT[1][i] * k[..., None]).sum(1), 0)
        w /= w.sum(1, keepdims=True)
    return w


FIX = None      # 形の補正（皮の頂点の木、補正ごとの立ち姿での差分 補正×頂点×3）


def fix(p):
    """点 p の、形の補正ごとの差分（立ち姿の座標）。点×補正×3。"""
    if FIX is None:
        return np.zeros((len(p), 2, 3))
    d, i = FIX[0].query(p, 6)
    k = 1 / (d + 0.7) ** 4; k /= k.sum(1, keepdims=True)
    return np.einsum('nk,cnki->nci', k, FIX[1][:, i])


def near(p, x):
    """皮の頂点ごとの値 x を点 p へ写し取る。"""
    d, i = FIX[0].query(p, 6)
    k = 1 / (d + 0.7) ** 4; k /= k.sum(1, keepdims=True)
    return (x[i] * k[..., None]).sum(1)


def plain(p, soft=7.0):
    d = np.full((len(p), len(NAMES)), 1e3)
    for n, s, e, r in SEG:
        s, e = np.array(s, float), np.array(e, float)
        pa, ba = p - s, e - s
        t = np.clip(pa @ ba / (ba @ ba), 0, 1)
        q = np.linalg.norm(pa - t[:, None] * ba, axis=1) - r
        if n[-1] in 'LR':
            q = q + np.maximum(0, 10 - p[:, 0] * (1 if n[-1] == 'L' else -1)) * 1.5
        if n[:5] in ('upper', 'forea') or n[:4] == 'hand':      # 肘より後ろの腹の皮は前脚につられない
            q = q + np.maximum(0, 72 - p[:, 1]) * 0.8
        if n[:5] in ('thigh', 'shinL', 'shinR'):
            ax = p[:, 0] * (1 if n[-1] == 'L' else -1)
            q = q + np.maximum(0, 20 - ax) * 1.6 * (1 - S.smooth(-p[:, 1], 120, 150)) * S.smooth(p[:, 2], 70, 90)      # 股の間の腹は腿につられない（座ると膝から膝へ棚が張る）
            q = q + np.maximum(0, p[:, 1] + 74) * 1.3      # 膝より前の脇腹の皮も。畳むと膝先が角になって飛び出す
        if n.startswith('tail'):
            q = q + np.maximum(0, p[:, 1] + 160) * 0.5
        i = INDEX[n]
        d[:, i] = np.minimum(d[:, i], q)
    m = d.min(1, keepdims=True)
    # 腿と脇腹はゆるい皮でつながる。境目を広くなじませ、座っても溝を作らない
    loose = S.smooth(p[:, 2], 112, 150) * (1 - S.smooth(p[:, 1], -40, 0)) * (1 - S.smooth(-p[:, 1], 138, 172))
    base = S.smooth(-p[:, 1], 130, 165) * (1 - S.smooth(-p[:, 1], 205, 250)) * S.smooth(p[:, 2], 190, 215)      # 尾の付け根もなだらかに曲げる
    w = np.exp(-((d - m) / (soft + 13 * loose[:, None] + 13 * base[:, None])))
    w[d > 900] = 0
    w = w / w.sum(1, keepdims=True)
    # 胴と腿の一部をふくらみの骨へ分ける
    k = 0.75 * np.exp(-(((p[:, 1] + 34) / 58) ** 2)) * (1 - S.smooth(p[:, 2], 215, 245))
    for n in ('hips', 'spine1', 'spine2'):
        i = INDEX[n]
        w[:, INDEX['belly']] += w[:, i] * k
        w[:, i] *= 1 - k
    i = INDEX['hips']
    k = 0.85 * (1 - S.smooth(np.abs(p[:, 1] + 140), 30, 75)) * S.smooth(p[:, 2], 150, 185)
    w[:, INDEX['rump']] = w[:, i] * k
    w[:, i] *= 1 - k
    k = NAPE(p)
    w = w * (1 - k[:, None]); w[:, INDEX['nape']] = k
    k = throat(p - H)
    w = w * (1 - k[:, None]); w[:, INDEX['jaw']] += k
    for s in 'LR':
        i = INDEX['thigh' + s]
        k = 0.8 * S.smooth(p[:, 2], 118, 160)
        w[:, INDEX['haunch' + s]] = w[:, i] * k
        w[:, i] *= 1 - k
    return w


def throat(q):
    """喉の皮と襟毛が下顎に押される割合（頭の座標）。口を開けると、下顎の骨が喉の柔らかい皮を下へ押しのける。"""
    return 0.94 * S.smooth(q[:, 1], -32, -6) * (1 - S.smooth(np.abs(q[:, 0]), 34, 72)) * S.smooth(-q[:, 2], 36, 46) * (1 - S.smooth(-q[:, 2], 46, 185))


def top4(w):
    i = np.argsort(-w, 1)[:, :4]
    v = np.take_along_axis(w, i, 1)
    v = np.where(v < 0.02, 0, v)
    return np.where(v > 0, i, 0), v / v.sum(1, keepdims=True)
