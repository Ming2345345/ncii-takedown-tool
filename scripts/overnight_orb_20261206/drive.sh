#!/bin/sh
# 兩階段調參接驗收的驅動腳本
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY="$(cd ../.. && pwd)/face_check_app/.venv/bin/python"
R=../../results/overnight_orb_20261206
while [ "$(ls $R/raw/tune_neg | wc -l)" -lt 60 ]; do sleep 20; done
pkill -f "exp.py tune --workers"; sleep 3
for p in $(pgrep -f "face_check_app/.venv/bin/python -B -c from multiprocessing"); do [ "$(ps -o ppid= -p $p | tr -d ' ')" = 1 ] && kill $p; done
"$PY" exp.py select1 && "$PY" exp.py tune2 --workers 6 && "$PY" exp.py select && "$PY" exp.py accept --workers 6 --deadline 06:40
echo DRIVE_DONE
