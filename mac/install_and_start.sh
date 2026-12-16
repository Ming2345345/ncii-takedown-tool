#!/bin/bash
# macOS 安裝並啟動主腳本（由根目錄「安裝並啟動.command」呼叫）。
# 第一次會自動安裝獨立 Python 3.11、套件、FFmpeg 與人臉模型，之後直接啟動；不需要管理員權限。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/face_check_app"
TOOLS="$ROOT/.tools"
VENV="$APP/.venv"
PY="$VENV/bin/python"

UV_VERSION="0.13.5"
export UV_CACHE_DIR="$TOOLS/cache"
export UV_PYTHON_INSTALL_DIR="$TOOLS/python"
export PYTHONUTF8=1
export NO_ALBUMENTATIONS_UPDATE=1

STEP="啟動前準備"

on_error() {
  echo ""
  echo "============================================================"
  echo "在「$STEP」階段沒有完成。"
  echo "請查看上面的錯誤訊息；常見原因是網路中斷、磁碟空間不足或被防火牆擋下。"
  echo "確認網路正常後，再雙擊一次根目錄的「安裝並啟動.command」即可從中斷處接著做。"
  echo "============================================================"
  if [ -t 0 ]; then
    read -r -p "按 Enter 關閉視窗…" || true
  fi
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
    *) echo "不支援的處理器架構：$(uname -m)"; return 1 ;;
  esac

  STEP="下載安裝工具 uv"
  echo "下載安裝工具 uv（約 15 MB，支援斷點續傳）…"
  mkdir -p "$TOOLS/uv"
  local part="$TOOLS/uv/uv.tar.gz.part"
  local url="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$target.tar.gz"
  if ! curl -fL -C - --retry 3 --retry-delay 2 --progress-bar -o "$part" "$url"; then
    echo "下載 uv 失敗（已保留下載進度），請確認網路正常後再雙擊一次重試。"
    return 1
  fi
  if ! echo "$sha  $part" | shasum -a 256 -c - >/dev/null 2>&1; then
    rm -f "$part"
    echo "uv 下載檔案校驗不符（可能下載不完整），已清除暫存檔，請再雙擊一次重新下載。"
    return 1
  fi
  tar -xzf "$part" -C "$TOOLS/uv" --strip-components 1
  rm -f "$part"
}

echo "== 私密影像本機比對與下架輔助工具（Mac）=="

if ! { [ -x "$PY" ] && "$PY" "$APP/launch.py" --check >/dev/null 2>&1; }; then
  echo "第一次安裝（約需 3–15 分鐘、總下載量約 1 GB，請保持網路連線）…"
  find_uv

  if ! { [ -x "$PY" ] && "$PY" -c "" >/dev/null 2>&1; }; then
    STEP="下載並建立獨立 Python 3.11 環境"
    echo "建立獨立 Python 3.11 環境…"
    rm -rf "$VENV"
    "$UV" venv --managed-python --python 3.11 "$VENV"
  fi

  STEP="安裝程式所需套件"
  echo "安裝程式所需套件（預編譯檔，不需額外安裝編譯器）…"
  "$UV" pip install --python "$PY" --only-binary :all: -r "$APP/requirements.txt"

  STEP="驗證套件載入"
  "$PY" "$APP/launch.py" --check
fi

trap - ERR
STEP="啟動本機服務"
status=0
"$PY" "$APP/launch.py" "$@" || status=$?
# 0：正常結束；130：按 Ctrl+C
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ]; then on_error; fi
exit "$status"
