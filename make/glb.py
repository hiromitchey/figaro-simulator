"""GLB（glTF 2.0）を直接書き出す小さな書き手。内部はmm・x左/f前/z上、書き出しはm・y上・+z前。"""
import json
import struct
import numpy as np


def axis(v):
    """(x左, f前, z上) → glTF (x, y上, z前)。x左が+x、右手系。"""
    v = np.asarray(v, float)
    return np.stack([v[..., 0], v[..., 2], v[..., 1]], -1)


STEP = 2e-5   # 皮膚と毛の位置の刻み（m）。整数で持ち、骨の逆行列に縮尺を含めて戻す


def pad(a, w=4):
    return np.c_[a, np.zeros((len(a), w - a.shape[1]), a.dtype)]


class Glb:
    def __init__(self):
        self.bin = bytearray()
        self.j = dict(asset=dict(version='2.0', generator='figaro'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[],
                      accessors=[], bufferViews=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
                      skins=[], animations=[])

    def view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target:
            v['target'] = target
        self.bin += data
        self.j['bufferViews'].append(v)
        return len(self.j['bufferViews']) - 1

    def acc(self, a, kind, target=None, normalized=False, tight=False):
        a = np.ascontiguousarray(a)
        raw, stride = a, None
        if tight:   # 4バイト境界に詰め物をした頂点属性
            raw = pad(a, {1: 4, 2: 4 if a.shape[1] > 2 else 2}[a.itemsize])
            stride = raw.shape[1] * a.itemsize
        ct = {'f': 5126, 'u1': 5121, 'u2': 5123, 'u4': 5125, 'i1': 5120, 'i2': 5122}[a.dtype.str[1:] if a.dtype.str[1:] != 'f4' else 'f']
        d = dict(bufferView=self.view(raw.tobytes(), target), componentType=ct, count=len(a), type=kind)
        if stride:
            self.j['bufferViews'][-1]['byteStride'] = stride
        if normalized:
            d['normalized'] = True
        if kind == 'VEC3' and ct in (5126, 5122) or kind == 'SCALAR' and ct == 5126:
            b = a.reshape(len(a), -1)
            d['min'], d['max'] = b.min(0).tolist(), b.max(0).tolist()
        self.j['accessors'].append(d)
        return len(self.j['accessors']) - 1

    def sparse(self, d, turn=False):
        """動く頂点だけを持つ差分。"""
        i = np.nonzero(np.abs(d).max(1) > 0.02)[0]
        if not len(i):
            i = np.array([0])
        a = (axis(d[i]).clip(-1, 1) * 127).round().astype('i1') if turn else (axis(d[i]) * 0.001 / STEP).round().astype('i2'); b = np.r_[a, [[0, 0, 0]]]
        ct, dt = (5125, 'u4') if len(d) > 65535 else (5123, 'u2')
        self.j['accessors'].append(dict(componentType=5120 if turn else 5122, count=len(d), type='VEC3', normalized=turn, min=b.min(0).tolist(), max=b.max(0).tolist(),
            sparse=dict(count=len(i), indices=dict(bufferView=self.view(i.astype(dt).tobytes()), componentType=ct), values=dict(bufferView=self.view(a.tobytes())))))
        return len(self.j['accessors']) - 1

    def image(self, data, mime='image/png', name=None):
        self.j['images'].append(dict(bufferView=self.view(data), mimeType=mime, name=name))
        self.j['textures'].append(dict(sampler=0, source=len(self.j['images']) - 1))
        return len(self.j['textures']) - 1

    def material(self, **k):
        self.j['materials'].append(k)
        return len(self.j['materials']) - 1

    def node(self, parent=None, **k):
        self.j['nodes'].append(k)
        i = len(self.j['nodes']) - 1
        if parent is None:
            self.j['scenes'][0]['nodes'].append(i)
        else:
            self.j['nodes'][parent].setdefault('children', []).append(i)
        return i

    def mesh(self, name, pos, nor, tri, mat, uv=None, col=None, joints=None, weights=None, morphs=None, uv1=None, bend=None):
        """pos/nor は内部座標。morphs は {名前: 位置の差分}。"""
        small = joints is not None
        if small:
            self.j['extensionsUsed'] = self.j['extensionsRequired'] = ['KHR_mesh_quantization']
        place = (lambda v: self.acc((axis(v) * 0.001 / STEP).round().astype('i2'), 'VEC3', 34962, tight=True)) if small else (lambda v: self.acc((axis(v) * 0.001).astype('f4'), 'VEC3', 34962))
        nor = axis(nor); nor = nor / np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
        A = dict(POSITION=place(pos), NORMAL=self.acc((nor * 127).round().astype('i1'), 'VEC3', 34962, True, True) if small else self.acc(nor.astype('f4'), 'VEC3', 34962))
        if uv is not None:
            A['TEXCOORD_0'] = self.acc((np.clip(uv, 0, 1) * 65535).round().astype('u2'), 'VEC2', 34962, True, True) if small else self.acc(uv.astype('f4'), 'VEC2', 34962)
        if uv1 is not None:
            A['TEXCOORD_1'] = self.acc((np.clip(uv1, 0, 1) * 255).round().astype('u1'), 'VEC2', 34962, True, True)
        if col is not None:
            c = np.clip(col, 0, 1)
            if c.shape[1] == 3:
                c = np.c_[c, np.ones(len(c))]
            A['COLOR_0'] = self.acc((c * 65535).round().astype('u2'), 'VEC4', 34962, True)
        if joints is not None:
            w = (weights * 255).round().astype(int)
            w[:, 0] += 255 - w.sum(1)
            A['JOINTS_0'] = self.acc(joints.astype('u1'), 'VEC4', 34962)
            A['WEIGHTS_0'] = self.acc(w.astype('u1'), 'VEC4', 34962, True)
        # 座標の入れ替えは鏡映なので、面の向きを裏返して保つ
        t = tri[:, ::-1].astype('u4' if len(pos) > 65535 else 'u2').ravel()
        p = dict(attributes=A, indices=self.acc(t, 'SCALAR', 34963), material=mat)
        m = dict(name=name, primitives=[p])
        if morphs:
            p['targets'] = [dict(POSITION=self.sparse(d) if small and (np.abs(d).max(1) > 0.02).mean() < 0.6 else place(d)) for d in morphs.values()]
            if bend:      # 面の向きの差分。持たない変形には 0 を入れてそろえる
                for x, k in zip(p['targets'], morphs):
                    x['NORMAL'] = self.sparse(bend.get(k, np.zeros_like(pos)), True)
            m['weights'] = [0.0] * len(morphs)
            m['extras'] = dict(targetNames=list(morphs))
        self.j['meshes'].append(m)
        return len(self.j['meshes']) - 1

    def save(self, path):
        while len(self.bin) % 4:
            self.bin.append(0)
        j = {k: v for k, v in self.j.items() if v != []}
        j['buffers'] = [dict(byteLength=len(self.bin))]
        t = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode()
        t += b' ' * (-len(t) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(t) + 8 + len(self.bin)))
            f.write(struct.pack('<II', len(t), 0x4E4F534A) + t)
            f.write(struct.pack('<II', len(self.bin), 0x004E4942) + bytes(self.bin))
