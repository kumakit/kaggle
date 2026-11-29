# 計算環境の選択と学習の実行

## 計算先を選ぶ

| 環境 | 向いている作業 | 実行前の確認 |
|---|---|---|
| ローカルN100 | 編集、軽量EDA、単発の動作確認 | [ローカル上限とオフロード基準](../../AGENTS.md)を適用。ライブラリのスレッド数も制限する。 |
| OCI A1（ARM64、GPUなし） | データ取得、大きな前処理、CPU版GBDT、多Fold CV、Optuna、OOF最適化 | `ssh oci` または `orca --environment oci`。作業場所は `~/dev/kaggle`、大容量データは `/mnt/data/kaggle`。空き容量を確認し、並列は4まで。 |
| Kaggle Kernel | オフライン推論、特徴抽出、無料枠で収まる中規模学習 | 現在の割当GPU・利用枠とコンペの制限時間を確認する。[Kernel操作](kaggle-operations.md)を参照。 |
| Colab | T4で疎通、L4で通常のGPU学習、A100で大規模学習 | 実機のVRAMとCUを確認し、[事前承認条件](../../AGENTS.md)を適用する。 |

OCIの非対話SSHではリモート側で `export PATH="$HOME/.local/bin:$PATH"` を設定し、リポジトリで `uv run` を使う。大きなCSV・ParquetはPolarsの `scan_csv`・`scan_parquet` で必要な行と列だけ読み、精度を保てる列は `float32`・`int32` に縮小する。

WindowsではPowerShell 7とUTF-8を使う。依存の同期は `uv sync`、追加は `uv add <package>`、実行は `uv run python <script.py>`。

## Colabの起動・停止

1. `colab usage` と `colab sessions` で残高・レート・既存セッションを確認する。実行時間×消費レートでCUを見積もり、承認が必要な場合は投入前に提示する。
2. スモークテストでCUDA、データ読み込み、結果の保存まで確認する。
3. 本学習は予算に合うタイムアウトを秒単位で指定する。Code Competitionでは、先に提出環境での全件推論時間とGPUごとのピークVRAMを見積もる。
4. 異常時は対象セッションを確認して停止する。終了後は成果物とセッションの終了を確認する。

```powershell
# 短時間の確認
colab run --gpu T4 --timeout 600 <script.py> -- --smoke-test

# 本学習の例。A100は事前承認後に実行する
colab run --gpu L4 --timeout 3600 <script.py>
colab run --gpu A100 --timeout 7200 <script.py>

# 異常時の停止
colab stop -s <session-name>
```

A100を2回連続で確保できない場合は、L4で4-bit NF4 QLoRA、勾配チェックポイント、勾配蓄積を使う構成を見積もり直す。ブラウザ上のColab操作が必要な場合は、利用可能なら `open_colab_browser_connection` を使う。

## 長時間学習と回収

- 各Stage・Foldの完了時に重みと中間OOFをDriveまたはKaggle Private Datasetへ保存する。`--resume` は保存済みFoldをスキップする。進捗ログを定期的に `flush=True` で出す。
- 可変長入力は長さ別バッチと動的パディングを使う。メモリ断片化には `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` を検討する。fp16でNaNになるDeBERTa-v3系はfp32でロードし、対応GPUではbf16 autocast、T4推論ではfp32を試す。
- CSV提出型は `/content/drive/MyDrive` に保存し、同期先（Windowsの例は `G:\マイドライブ`）から回収する。学習と推論を分ける場合は重みをPrivate Datasetに置き、Driveにバックアップする。
- OOFは実験番号を付けてDrive経由で回収する。同期できず、出力先の閲覧範囲が成果物に適している場合に限り、既存スクリプトのBase64出力を使う。提出CSVは `===BASE64_SUBMISSION_START===` から `===BASE64_SUBMISSION_END===`、OOFは `===BASE64_OOF_START===` から `===BASE64_OOF_END===` を取り出す。Base64は暗号化ではない。回収先は各コンペの `data/` とする。
