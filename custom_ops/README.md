# custom_ops — SnakeFused カスタムop（Rust）

DACVAE デコーダの Snake 活性化チェーン

```
Mul -> Sin -> Pow(2) -> Mul(1/alpha) -> Add
```

を単一のカスタムop `SnakeFused`（ドメイン `irodori.custom`）に融合し、デコーダの推論を高速化するための追加コンポーネントです。計算内容は

```
y = x + sin^2(alpha_c * x) / alpha_c      (alpha はチャンネルごと)
```

で、元の5opチェーンと等価です。

## 前提

- **ONNX Runtime 1.32.0**（ORT_API_VERSION 32）。このopのFFIレイアウトは同バージョンの `OrtApi` / `OrtCustomOp` 構造体に合わせてあるため、他のバージョンではそのまま使えません（レイアウトの再確認が必要です）。
- 対象グラフは、このリポジトリで配布している DACVAE デコーダ（`models/int8/dacvae_decode.onnx`）です。
- ビルドには Rust ツールチェイン（rustup）が必要です。外部クレート依存はありません。
- x86-64 環境向けです。ベースライン ISA は x86-64-v3 で、AVX-512 はランタイムに CPU を判定して使います（無い環境ではスカラーパスに落ちます）。
- グラフ融合スクリプトの実行には Python の `onnx` パッケージが必要です。

## ビルド

```sh
sh build_rust.sh
```

`custom_ops/libirodori_snake_op_rust.so` が生成されます。

## グラフの融合

デコーダグラフに含まれる29か所の Snake チェーンを `SnakeFused` ノードに置き換えたグラフを生成します。

```sh
python3 make_fused_graph.py \
    --src models/int8/dacvae_decode.onnx \
    --out models/int8/dacvae_decode_snake_fused.onnx
```

チェーンの配置（どのノードがチェーンを構成するか）は `chains.json` に記述されており、配布されているデコーダグラフ用に用意したものが同梱されています。別のグラフに適用する場合は `--chains` で対応する JSON を指定してください。

## 推論セッションへの組み込み

融合グラフを使うセッションでは、セッション作成前にライブラリを登録します。

```python
import onnxruntime as ort

so = ort.SessionOptions()
so.register_custom_ops_library("custom_ops/libirodori_snake_op_rust.so")
dec = ort.InferenceSession("models/int8/dacvae_decode_snake_fused.onnx",
                           so, providers=["CPUExecutionProvider"])
```

このリポジトリの `scripts/infer_onnx.py` に組み込む場合は、共有の `SessionOptions` に上記の登録を追加し、デコーダの読み込み先を融合グラフに差し替えます。

### フォールバック

このopは最適化専用です。ライブラリが読み込めない環境では、融合前の元のグラフ（`dacvae_decode.onnx`）を通常のセッションで読み込めば、速度は戻りますが合成そのものはそのまま動作します。なお、融合グラフをライブラリ未登録のセッションで読み込むとセッション作成に失敗するので、フォールバックは「元のグラフに戻す」形になります。

## 検証方法

### 小さいグラフでの確認

参照チェーンと融合版の2つの小グラフを生成し、出力が一致するか比べます。

```sh
python3 make_test_graphs.py --out-dir build
```

```python
import numpy as np, onnxruntime as ort

x = np.random.default_rng(3).standard_normal((1, 96, 500)).astype(np.float32)
ref = ort.InferenceSession("build/test_ref.onnx", providers=["CPUExecutionProvider"])
so = ort.SessionOptions()
so.register_custom_ops_library("custom_ops/libirodori_snake_op_rust.so")
fus = ort.InferenceSession("build/test_fused.onnx", so, providers=["CPUExecutionProvider"])
err = float(np.abs(ref.run(None, {"x": x})[0] - fus.run(None, {"x": x})[0]).max())
print("max abs err:", err)  # 浮動小数点の丸め程度（1e-6 以下）であること
```

### 実測値の要約（導入環境での参考値）

導入環境（CPU共有のVM、ONNX Runtime 1.32.0）での実測です。絶対値は環境依存なので目安としてください。

- テンソルレベル: 融合デコーダ（floatグラフ）出力の参照実装との最大絶対誤差は 5.5e-07。本番構成の int8 グラフでは C 実装版とビット一致。
- デコーダ単体（実潜在 T=202）: 融合により約 17.2 秒 → 約 10.5 秒。Rust 版は C 版と同等（float で +0.6%、int8 で −4.6%）。
- エンドツーエンドの合成音声: 固定文で C 版とバイト一致（PCM 差分 0）。

## 注意

- ドメイン名 `irodori.custom` は、ライブラリ側の登録名とグラフ側の opset import が一致している必要があります。片方だけ変更すると融合グラフが読み込めなくなります。
- 並列実行はセッションの intra-op スレッドプールへ委譲しており、このライブラリ自体はスレッドを作りません。
