"""皮の付き方を整える。

骨への重みを位置だけで決めると、足を畳んだときに腹と腿の境が角ばった棚になり、前足を上げるとひじと胸の間に膜が張る。
本物の皮はゆるくつながり、張力でなめらかにならされる。そこで
  1. いろいろな姿勢へ動かした皮を、立ち姿の起伏を残したままならす（これが目標）
  2. どの姿勢でも目標に近づくよう、頂点ごとに骨の重み（4本まで）を解き直す
実行時の計算は増えない。毛も同じ重みを使うので、皮と一緒に動く。
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import nnls
from scipy.sparse.linalg import splu
import shape as S


# 座った腹の正中の線。胸の下から、くびれずに丸く下り、後ろ足の奥（股のほう）で床に近づく。
# 立ち姿の前後の位置 → 座り姿の（前後、高さ）。毛のない猫（スフィンクス）の座り姿を見て決めた形
BELLY = np.array([(60, -88, 88), (25, -89, 82), (-20, -90, 71), (-60, -93, 58), (-100, -100, 42), (-135, -111, 26), (-165, -125, 14), (-190, -138, 7), (-215, -146, 1)], float)


def spread(v, t):
    """面のつながりに沿って隣とならす行列。近い隣ほど強くひく。"""
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = np.unique(np.sort(np.vstack([e, e[:, ::-1]]), 1), axis=0)
    w = 1 / np.maximum(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), 1.0)
    A = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(v), len(v))).tocsr()
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A, e


def frames(v, t):
    f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, t[:, i], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def relax(P, times):
    return lambda x: _rep(P, x, times)


def _rep(P, x, times):
    for _ in range(times):
        x = 0.5 * x + 0.5 * (P @ x)
    return x


def ripple(v, t, e_, base=None):
    """隣りあう面の折れ角（度）。"""
    f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
    k = {}
    a, b = [], []
    for i, tri in enumerate(t):
        for x, y in ((0, 1), (1, 2), (2, 0)):
            q = (min(tri[x], tri[y]), max(tri[x], tri[y]))
            if q in k:
                a.append(k[q]); b.append(i)
            else:
                k[q] = i
    return np.degrees(np.arccos(np.clip((f[a] * f[b]).sum(1), -1, 1))), np.array(a), np.array(b)


def fit(v, t, W0, poses, imp, tuck, seat, times=24, near=9, rounds=(20, 60, 120, 200), last=5, wide=5, puff=14):
    """v,t 皮 ／ W0 もとの重み ／ poses 骨の変換の並び ／ imp 姿勢の重さ ／ tuck 腿を腹へ畳んでいる度合い。戻り値：直した重み（全部の骨ぶん）。"""
    P, _ = spread(v, t)
    ease = lambda x: _rep(P, x, times)
    # 腹〜腿の付け根、ひじ〜わきは、とくに皮がゆるい所。広い幅でならす
    q = v * [1, 1, 1]; loose = np.maximum(S.smooth(q[:, 1], -185, -140) * (1 - S.smooth(q[:, 1], 5, 45)) * S.smooth(q[:, 2], 84, 108) * (1 - S.smooth(q[:, 2], 215, 245)),
                       S.smooth(q[:, 1], 25, 45) * (1 - S.smooth(q[:, 1], 112, 135)) * S.smooth(q[:, 2], 96, 116) * (1 - S.smooth(q[:, 2], 170, 200)) * 0.8)
    loose = _rep(P, loose, 4)[:, None]
    far = lambda x: ease(x) * (1 - loose) + _rep(P, x, times * wide) * loose
    s0 = far(v); d0 = v - s0
    # 座ると、腹の下と内腿の皮は腿の間へ丸く落ちる。ひざからひざへ張る膜にも、薄いへりにもならない。
    # この範囲だけは立ち姿の形を捨て、まわりの皮（胸の下・腿の外・股）から張りなおし、中から軽くふくらませる
    n0 = frames(v, t); side = np.sign(v[:, 0]) * n0[:, 0]
    inner = S.smooth(v[:, 1], -205, -180) * (1 - S.smooth(v[:, 1], 36, 58)) * S.smooth(v[:, 2], 58, 74) * (1 - S.smooth(v[:, 2], 128, 150)) * (1 - S.smooth(side, -0.05, 0.35)) * (1 - S.smooth(v[:, 1], -5, 25) * S.smooth(np.abs(v[:, 0]), 26, 42))
    inside = _rep(P, inner, 3) > 0.45
    lip = np.clip(_rep(P, inside.astype(float), 5) * 1.6, 0, 1)[:, None]
    Q = sp.diags(inside.astype(float)) @ P; D = sp.identity(len(v)) - Q

    line = lambda k: np.interp(-v[:, 1], -BELLY[:, 0], BELLY[:, k])

    def drape(x, seated):
        y = splu(D.tocsc()).solve(np.where(inside[:, None], 0, x))
        n = frames(y, t); depth = splu(D.tocsc()).solve(inside * 1.0)[:, None]; depth = np.sqrt(depth / max(depth.max(), 1e-9))
        y = y + puff * depth * n
        if seated:      # 左右には樽のように丸く、底はU字に
            d1 = _rep(P, np.minimum(1, 1.8 * depth[:, 0]) * inside, 2)[:, None]; u = np.minimum(np.abs(y[:, 0]) / 80, 1) ** 2
            y = y * (1 - d1) + d1 * np.c_[y[:, 0], line(1) - 20 * u, line(2) + 26 * u * S.smooth(-line(2), -50, -10)]
            y = y * (1 - d1) + _rep(P, y, 14) * d1      # 底に寄るしわをならす
        return y
    goal, Tv = [], []
    for (M, b), fold, seated in zip(poses, tuck, seat):
        each = np.einsum('kij,nj->nki', M, v) + b            # 頂点×骨
        x = np.einsum('nk,nki->ni', W0, each)
        A = np.einsum('nk,kij->nij', _rep(P, W0, 24), M)      # 立ち姿の起伏を回して戻す
        u, _, vt = np.linalg.svd(A); Rr = u @ vt
        y = far(x) + np.einsum('nij,nj->ni', Rr, d0)
        if fold:
            y = y * (1 - fold * lip) + drape(y, seated) * fold * lip
        goal.append(y); Tv.append(each)
    goal, Tv = np.stack(goal, 1), np.stack(Tv, 1)            # 頂点×姿勢×3 ／ 頂点×姿勢×骨×3
    # 頂点ごとに解いては隣とならす、を繰り返す。だんだん「隣と同じ」を強め、ばらつきを残さない
    g = np.sqrt(np.asarray(imp))[:, None]; Ws = _rep(P, W0, 10)
    for turn, hold in enumerate(rounds):
        out = np.zeros_like(W0)
        for i in range(len(v)):
            c = np.argsort(-Ws[i])[:near]; c = c[Ws[i][c] > 0.004]
            A = (Tv[i][:, c] * g[..., None]).transpose(0, 2, 1).reshape(-1, len(c)); y = (goal[i] * g).ravel()
            x, _ = nnls(np.vstack([A, 300 * np.ones(len(c)), hold * np.eye(len(c))]), np.r_[y, 300, hold * Ws[i][c]])
            out[i, c] = x / x.sum()
        Ws = _rep(P, out, 4 if turn < len(rounds) - 1 else last)
    out = Ws / Ws.sum(1, keepdims=True)
    # 書き出しは4本まで。5本目以降を捨てる段差が出ないよう、小さい重みをなめらかに0へ落とす
    cut = np.sort(out, 1)[:, -5][:, None]; out = np.maximum(out - _rep(P, cut, 3), 0) * (out > cut)
    out /= out.sum(1, keepdims=True)
    return out, goal


def settle(v, t, free):
    """皮 v,t に合わせて rig の重みを直す。free が 0 の所（首の継ぎ目、尾）は元のまま。"""
    from scipy.spatial import cKDTree
    import motion as m, rig
    c = m.clips(); at = lambda k, *ts: [c[k][min(len(c[k]) - 1, int(x * (60 if k in ('run', 'jump') else m.FPS)))] for x in ts]
    #        姿勢、重さ、腿の畳み
    looks = [(m.stand(), 6, 0), (m.sitting(), 4, 1), (m.lying(), 2, 1.0), (m.sleeping(), 2, 0.8)] + [(p, 3, 1) for p in at('groom', 0.7, 2.05, 6.75)] \
        + [(p, 1, 0) for p in at('walk', 0, 0.27, 0.53) + at('run', 0, 0.12, 0.24) + at('stretch', 2.3)]
    rig.FIT = rig.FIX = None
    W0 = rig.plain(v)
    W, goal = fit(v, t, W0, [m.bones(p) for p, _, _ in looks], [i for _, i, _ in looks], [k for _, _, k in looks], [k in (1, 4, 5, 6) for k in range(len(looks))])
    rig.FIT = (cKDTree(v), (W - W0) * free[:, None])
    # 骨の重みだけでは届かない残りを、形の補正として持つ（0 座り、1 前足を顔へ）
    P, _ = spread(v, t); rig.FIX = None; g = {}
    names = {1: looks[1][0], 5: looks[5][0], 6: looks[6][0]}
    arm_ = W[:, [rig.INDEX['upperarmL'], rig.INDEX['forearmL']]].sum(1)

    def snug(k, y):
        """前足を上げたとき、ひじの下へたるむ皮を、骨のまわりの太さまで引き寄せる。"""
        X = m.solve(names[k])[1]; s, e, h = (X[rig.INDEX[n]] for n in ('upperarmL', 'forearmL', 'handL')); near = None
        for a, b in ((s, e), (e, h)):
            u = np.clip((y - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)[:, None]; c = a + u * (b - a); d = np.linalg.norm(y - c, axis=1)
            near = (c, d) if near is None else (np.where((d < near[1])[:, None], c, near[0]), np.minimum(d, near[1]))
        c, d = near; r = np.where(d > 14, 14 + 0.2 * (d - 14), d); k_ = _rep(P, S.smooth(arm_, 0.25, 0.6), 2)[:, None]
        return y + k_ * (c + (y - c) * (r / np.maximum(d, 1e-6))[:, None] - y)

    def rest(k, base):
        A, b = m.carry(v, names[k]); return np.einsum('nij,nj->ni', np.linalg.pinv(A, rcond=0.15), (snug(k, goal[:, k]) if k > 1 else goal[:, k]) - np.einsum('nij,nj->ni', A, v + base) - b)
    trim = lambda d: _rep(P, d * np.minimum(1, 85 / np.maximum(np.linalg.norm(d, axis=1), 1e-6))[:, None], 2)
    sit = trim(rest(1, 0)) * free[:, None]
    arm = _rep(P, S.smooth(v[:, 0], 6, 20) * S.smooth(v[:, 1], 5, 35) * (1 - S.smooth(v[:, 1], 118, 145)) * S.smooth(v[:, 2], 66, 86) * (1 - S.smooth(v[:, 2], 185, 215)), 3)[:, None]
    lick = trim((rest(5, sit) + rest(6, sit)) / 2 * arm) * free[:, None]
    rig.FIX = (rig.FIT[0], np.stack([sit, lick]))
    print('  補正の大きさ', [round(float(np.linalg.norm(d, axis=1).max()), 1) for d in (sit, lick)])
    _, e = spread(v, t)
    j = m.posed(v, m.sitting()); rig_was = rig.FIT, rig.FIX; rig.FIT = rig.FIX = None; k = m.posed(v, m.sitting()); rig.FIT, rig.FIX = rig_was
    print('  skin 座りの折れ', [int((ripple(x, t, e)[0] > 50).sum()) for x in (k, j)])
