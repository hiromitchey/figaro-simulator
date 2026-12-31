# フィガロシミュレーター

灰茶と白の長毛猫フィガロ（ノルウェージャンフォレスト♂）の3D素材。骨格・毛・19の動き入り。ホームページ、ゲーム、動画など、どこでも同じ猫を使うためのもの。

**[ブラウザで見る](https://hiromitchey.github.io/figaro-simulator/)**

手元で見る時は、このフォルダで `python3 -m http.server` を動かして `http://localhost:8000/` を開く。最初に出るのがシミュレーター。

## 中身

| ファイル | 内容 |
|---|---|
| `dist/figaro.glb` | 本体。約25万三角形、21.9MB。静止画・動画・大写し用 |
| `dist/view.html` | シミュレーター（入口のページ）。あらゆる角度から見る、止める、写真と比べる |
| `dist/figaro-lite.glb` | 軽い版。約18万三角形、18.2MB。ブラウザ・スマホ・ゲーム用 |
| `dist/figaro-web.bin` | 軽い版をさらに縮めた配信用。3.7MB。見た目と動きは同じ。three.js 専用 |
| `dist/figaro.js` | three.js 用の動かす部品（材質、歩行、視線、まばたき、尾と毛の慣性） |
| `dist/index.html` | 見本ページ |
| `make/` | 素材を作り直すための道具一式 |
| `REPRODUCE.md` | 猫を再現するための資料。骨の長さ、関節の角度、歩き方、毛、色、検査の目安 |

GLB は m 単位、上が +Y、前が +Z。骨格・皮膚・19の動作入り。`KHR_mesh_quantization` 対応の読み手が必要。
three.js 0.187 / 0.188 と Blender 5 で読み込みを確認。Unity・Godot は未確認。

## 使い方（three.js）

```js
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'
import { Figaro, Whim } from './figaro.js'

const cat = await Figaro.load('figaro-web.bin', new GLTFLoader().setMeshoptDecoder(MeshoptDecoder))
scene.add(cat.object)
// 毎コマ（dt は秒）
cat.fit(camera, renderer.domElement.height)   // 遠い時だけ毛の本数を減らす（省略可）
cat.update(dt)
```

| 呼び方 | 動き |
|---|---|
| `cat.play('sit')` | `idle` `sit` `lie_out`（前足を出した伏せ）`lie`（香箱。伏せて数秒してから、前足を片方ずつしまう）`sleep` `groom` `stretch`（4割はあくび入り。`{ yawn: true }` か `false` で指定）`yawn`（伏せ・香箱中はそのまま）`jump` `walk` `trot` `run`。離れた姿勢へは、立つ・座るなどの間の動作を自動で通る |
| `cat.play('jump', { height: 1.2, distance: 0.8 })` | 高さと距離（m）を指定した跳躍（省略時 0.6 と 0.45）。滞空時間は重力から決まる |
| `cat.play('hop_off')` | 高さ約40cmの椅子から降りる。`cat.object` を座面の高さに置いて呼ぶと、前へ約66cm、下へ40.5cm 動いて床に立つ |
| `cat.play('turn_l135')` | その場で一度に向きを変える。足踏みはしない。立って左へ `turn_l45` `turn_l135`、座ったまま `turn_l112`（左）`turn_r112`（右）。数字は角度 |
| `cat.nook = (点, 寄せ) => {}` | 椅子や箱の中など、狭い所に置く時に使う。尾の節ごとに呼ばれるので、物に重なる点を外へ動かす。座る・寝る間は、尾が体に沿う。`寄せ` は座る・寝る間に 1 へ近づく |
| `cat.goTo({ x, z }, 速さ)` | 床の点へ移動。着くと `arrive` |
| `cat.move(速さ, 曲がり)` | ゲームの操作用。m/s と rad/s。約 0.56 までは歩き、約 1.4 まで速歩、それ以上は走り（標準 2.45） |
| `cat.lookAt(点)` / `cat.lookAt(null)` | 目と首で追う |
| `cat.season(1)` | 毛の季節。1 が冬毛（もっさり）、0 が夏毛（短め）、間は換毛期。`cat.season(Figaro.seasonOf(new Date()), true)` で日付どおり |
| `cat.fit(カメラ, 描画の高さ)` | 映る大きさに合わせて毛の本数を選ぶ（遠いと半分）。`figaro-web.bin` 用 |
| `cat.detail = 0.5` | 毛の本数を自分で決める。0〜1 |
| `cat.soft = false` | 毛先の柔らかい縁を止める。描く量は半分になるが、毛の束が見えて荒くなる |
| `cat.puppet([['walk', 0.3, 1]], { speed: 0.39 })` | 台本どおりに演じさせる。`[動作, 秒, 重み]` の並びと、体の位置・向きを毎コマ渡す。まばたき・視線・尾・毛は自分で続ける。`null` で自由に戻る |
| `cat.nuzzle(0〜1, -1〜1)` | なでる。目を細め、手のほうへ頭を寄せる |
| `cat.watch(カメラの位置)` | 毎コマ渡すと、ときどき見返してくる。目が合うと瞳が一瞬だけぱっと開き、`eyecontact` を知らせる |
| `cat.blink(5)` | ゆっくりまばたき |
| `cat.light = 0〜1` | 明るさ（1 がまぶしい＝瞳が細い）。ふだんは `null` で、場面の照明と環境光から自分で測る |
| `cat.excite = 0〜1` | 興奮。瞳孔の開き、まぶた、耳 |
| `cat.on('arrive' / 'settle' / 'action' / 'eyecontact', 関数)` | 知らせ |
| `new Whim(cat, { radius: 1 })` | 気まま。`whim.update(dt)` を毎コマ |

## 作り直し

`make/photos/front.jpg` と `side.jpg`（`cams.json` を解いたときの写真）を置くか、`FIGARO_PHOTOS` でフォルダを指定。写真は素材に含めない。

```
pip install bpy numpy scipy scikit-image pillow
cd make
python build.py            # figaro.glb
python build.py --lite     # figaro-lite.glb
python build.py --motion   # 動きだけ作り直す（--lite と併用可）
npm i meshoptimizer && node pack.mjs ../dist/figaro-lite.glb ../dist/figaro-web.bin   # 配信用
python motion.py           # 足先が床と目標からずれていないかの検査
python check.py            # 後ろ脚の角度と足跡の検査
```

顔の毛色は写真2枚から作った絵で、GLB の中に入っている。

## これからの計画

1. 実機のスマホで重さを測る
2. 動きの追加：猫パンチ、伏せて狙う、段差への跳び乗り・跳び降り
3. 猫が動くゲームの試作
4. 腿の上に残る毛の段を直す
5. 走り・歩きの動画が手に入れば、コマごとの関節角と突き合わせる

これまでの経緯は [HISTORY.md](HISTORY.md)。

## ライセンス

[MIT](LICENSE)。コードも猫の素材（形、毛色、動き）も同じ。モデルになった猫はノルウェージャンフォレストのフィガロ。
表示に使う [three.js](https://threejs.org/)（MIT）は CDN から読み込む。このリポジトリには含まない。
