#!/bin/bash
# 雙擊即可：第一次會自動安裝，之後直接啟動。不需要管理員權限。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
APP="$ROOT/face_check_app"
TOOLS="$ROOT/.tools"
VENV="$APP/.venv"
PY="$VENV/bin/python"

UV_VERSION="0.13.5"
export UV_CACHE_DIR="$TOOLS/cache"
export UV_PYTHON_INSTALL_DIR="$TOOLS/python"
export PYTHONUTF8=1
export NO_ALBUMENTATIONS_UPDATE=1

on_error() {
  echo ""
  echo "啟動或安裝沒有完成。請看上面的訊息；確認網路正常後，再雙擊一次即可接著做。"
  read -r -p "按 Enter 關閉視窗…" || true
}
trap on_error ERR

find_uv() {
  if [ "${FACE_CHECK_ISOLATED:-}" != "1" ] && command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
    return
  fi
  UV="$TOOLS/uv/uv"
  [ -x "$UV" ] && return

  case "$(uname -m)" in
    arm64)  target="aarch64-apple-darwin"; sha="743f85035a1996ecb350659e01cd9faea9709829be09b1b4b03c73eaf3c9cd73" ;;
    x86_64) target="x86_64-apple-darwin";  sha="b0f52b0e3945b4107d89024ea38e625683011fbfc05a0d98f9fa2d6dcee28c66" ;;
    *) echo "不支援的處理器：$(uname -m)"; return 1 ;;
  esac
  echo "下載安裝工具 uv…"
  mkdir -p "$TOOLS/uv"
  curl -fL --retry 3 --progress-bar -o "$TOOLS/uv/uv.tar.gz" \
    "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$target.tar.gz"
  echo "$sha  $TOOLS/uv/uv.tar.gz" | shasum -a 256 -c - >/dev/null
  tar -xzf "$TOOLS/uv/uv.tar.gz" -C "$TOOLS/uv" --strip-components 1
  rm "$TOOLS/uv/uv.tar.gz"
}

echo "== 人臉比對（本機研究工具）=="

if ! { [ -x "$PY" ] && "$PY" "$APP/launch.py" --check >/dev/null 2>&1; }; then
  echo "第一次安裝（約需 5–15 分鐘、下載約 1 GB，請保持網路連線）…"
  export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"
  find_uv
  if ! { [ -x "$PY" ] && "$PY" -c "" >/dev/null 2>&1; }; then
    rm -rf "$VENV"
    "$UV" venv --managed-python --python 3.11 "$VENV"
  fi
  "$UV" pip install --python "$PY" --only-binary :all: -r "$APP/requirements.txt"
  "$PY" "$APP/launch.py" --check

  # 影片指紋元件要現場編譯：只有編譯工具齊全的電腦才嘗試
  if [ "${FACE_CHECK_ISOLATED:-}" != "1" ] && xcode-select -p >/dev/null 2>&1 \
     && command -v cmake >/dev/null 2>&1 && command -v pkg-config >/dev/null 2>&1 \
     && pkg-config --exists libavformat libavcodec libswscale; then
    "$UV" pip install --python "$PY" -r "$APP/requirements-optional.txt" \
      || echo "影片指紋元件裝不起來，略過（其他功能不受影響）。"
  else
    echo "略過影片指紋元件（這台電腦缺少編譯工具）；其他功能不受影響。"
  fi
fi

trap - ERR
status=0
"$PY" "$APP/launch.py" "$@" || status=$?
# 0：正常結束；130：按 Ctrl+C
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ]; then on_error; fi
exit "$status"
