#!/bin/bash
# Mac でアプリを起動するスクリプト
# 使い方：ターミナルで  bash start_mac.sh  を実行するだけ
# （必要なもののインストールも自動でやります。2回目以降はすぐ起動します）

set -e
cd "$(dirname "$0")"

# 1. uv（Python とライブラリを入れるツール）がなければ入れる
if command -v uv >/dev/null 2>&1; then
  UV="uv"
elif [ -x "$HOME/.local/bin/uv" ]; then
  UV="$HOME/.local/bin/uv"
else
  echo "uv をインストールします..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi

# 2. Python 3.12 の環境（.venv）を作る。3.12 以外の .venv があれば作り直す
if ! .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null; then
  echo "Python 3.12 の環境を作ります..."
  rm -rf .venv
  "$UV" venv --python 3.12 .venv
fi

# 3. ライブラリを入れる
#    Intel Mac は torch 2.2.2 が最後のバージョンなので分ける
if [ "$(uname -m)" = "x86_64" ]; then
  TORCH="torch==2.2.2"
else
  TORCH="torch==2.9.1"
fi
echo "ライブラリを確認しています（$TORCH）..."
"$UV" pip install --python .venv/bin/python "$TORCH" -r requirements-local.txt

# 4. 前に起動したままの streamlit があれば止める
pkill -f "streamlit run" 2>/dev/null || true

# 5. 起動（ブラウザが自動で開きます。止めるときは Ctrl + C）
.venv/bin/python -m streamlit run app.py --server.port 8501
