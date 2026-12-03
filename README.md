# 台湾旅行 おすすめ地域診断アプリ

旅行の日数・予算・好み（グルメ、自然、歴史など）を入力すると、
台湾の22地域の中からおすすめの地域TOP3と、その地域の観光スポットを表示するアプリです。

## ファイル
- `train.ipynb` : モデルの学習（Google Colaboratory で実行）
- `train.py` : train.ipynb と同じ内容のスクリプト
- `model.pth` : 学習済みモデル
- `app.py` : Streamlit アプリ
- `data/taiwan_travelers.csv` : 学習用データ（旅行者の条件・好み → 選んだ地域）
- `data/taiwan_spots.csv` : 地域ごとの観光スポット一覧
- `requirements.txt` : Streamlit Community Cloud 用のライブラリ一覧
- `requirements-local.txt` / `start_mac.sh` : Mac で動かすとき用

## モデル
PyTorch Lightning で作った全結合ニューラルネットワーク（BatchNorm → 全結合(13→32) → ReLU → 全結合(32→22)）。

## Mac で動かす
```
bash start_mac.sh
```
Python 3.12 の環境づくりとライブラリのインストールを自動で行い、ブラウザでアプリが開きます。

## Streamlit Community Cloud にデプロイ
1. このリポジトリを GitHub に push する
2. https://share.streamlit.io で「Create app」→ リポジトリ・ブランチ（main）・`app.py` を選ぶ
3. 「Advanced settings」で **Python version を 3.12** にする
4. 「Deploy」

## データについて
学習データは、講座の参考プロジェクトに含まれていたデモ用の合成データ（synthetic_demo）です。実在の人物のデータは含みません。
