# Kaggleの調査・アップロード・提出

以下のコマンドはリポジトリ直下で実行し、山括弧の部分を対象コンペの値に置き換える。認証にはローカルの `~/.kaggle/kaggle.json`、環境変数、またはColab Secretsを使う。

## 調査とデータ取得

```powershell
uv run kaggle competitions topics list -c <competition-name> --page-size 20
uv run kaggle competitions topics show <topic_id>
uv run kaggle competitions files -c <competition-name>
uv run kaggle competitions download -c <competition-name> -p <comp>/data/
```

対象コンペの規約で外部データ・モデル・インターネット利用の可否を確認する。読み取りのみの調査ではトピックやファイル一覧の取得で足りる。

## 重みをPrivate Datasetに置く

新規作成前に `dataset-metadata.json` の所有者・ID、対象ディレクトリの内容、非公開の設定を確認する。更新時は既存Datasetの公開範囲も確認する。このリポジトリではタイトルと更新メッセージを6〜50文字に収め、バンドルの生成時に `assert 6 <= len(DATASET_TITLE) <= 50` で確認する。

```powershell
uv run kaggle datasets status <owner>/<dataset-slug>
# 新規の場合
uv run kaggle datasets create -p <export-dir> -r zip -t
# 既存Datasetを更新する場合
uv run kaggle datasets version -p <export-dir> -m "<short-message>" -r zip -t
```

## Kernelを実行して出力を回収する

オフライン推論では `kernel-metadata.json` の `enable_internet` を無効にし、必要な重みを入力として指定する。学習前に提出環境で全テストを推論する時間と各GPUのピークVRAMを見積もり、実験ログに残す。T4が2枚でも1枚に32 GBは載らない。複数FoldのLoRAはベースモデルを一度だけロードし、アダプタを切り替える。

```powershell
uv run kaggle kernels push -p <kernel-dir>
uv run kaggle kernels status <owner>/<kernel-slug>
uv run kaggle kernels logs <owner>/<kernel-slug> -p <comp>/data/<exp>/
uv run kaggle kernels output <owner>/<kernel-slug> -p <comp>/data/<exp>/
```

## 本番提出と結果の確認

[提出の依頼と承認条件](../../AGENTS.md)を確認する。対象コンペ、実験番号、提出ファイル（Code Competitionでは完了したKernelの出力）を照合し、直前に残り枠を取得する。以下の提出方法から該当する方だけを実行する。

```powershell
uv run kaggle competitions submission-limits -c <competition-name>
```

**CSVを提出する場合**

```powershell
uv run kaggle competitions submit -c <competition-name> -f <path-to-submission.csv> -m "Exp #0XX: <description>"
```

**Kernelの出力を提出する場合**

```powershell
uv run kaggle competitions submit -c <competition-name> -k <owner>/<kernel-slug> -f <output-file-name> -m "Exp #0XX: <description>"
```

**提出後**は状態を確認し、確定したPublic LB・順位を[実験ログ](experiments.md)に記録する。応答が途切れた場合も、再提出の前に提出一覧を確認する。

```powershell
uv run kaggle competitions submissions -c <competition-name>
uv run kaggle competitions leaderboard -c <competition-name> --show
```
