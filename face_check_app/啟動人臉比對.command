#!/bin/bash
# 舊捷徑：改由根目錄的安裝啟動腳本處理
exec "$(cd "$(dirname "$0")/.." && pwd)/安裝並啟動.command" "$@"
