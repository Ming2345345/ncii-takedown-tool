#!/bin/bash
# macOS 一鍵安裝並啟動：雙擊這個檔案即可。
# 第一次會自動裝環境與下載模型，之後每次雙擊直接開網頁；不需要管理員權限。
exec /bin/bash "$(cd "$(dirname "$0")" && pwd)/mac/install_and_start.sh" "$@"
