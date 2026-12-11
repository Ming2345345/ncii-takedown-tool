# Jetson Video Copy Detection Lab

## 本機影像指紋與下架追蹤簿

[人臉比對工具](face_check_app/README.md) 提供 vPDQ 影片取樣設定、裁切截圖比對、小角度歪斜自動轉正比對（預設 ±12° 內，舊指紋庫免重建）、**強化版 ORB 照片第二關（門檻 ≥24，只在第一關認不出時針對照片／截圖啟用，補救大幅裁切、貼圖遮擋與翻拍透視，局部特徵僅留本機不進申訴包與追蹤簿）**、可永久保留變形紀錄並以兩區白話呈現的指紋自我測試（照片 20 種變形），以及下架追蹤簿的重新上傳比對。影片取樣與裁切測試的數據及操作畫面見[驗證報告](results/vpdq_validation/README.md)，小角度歪斜實測數據與截圖見[小角度旋轉驗證](results/rotate_validation/README.md)，第二關大規模複驗與整合實測見[第二關驗證報告](results/orb2_validation/README.md)，指紋自我測試操作畫面見[自我測試驗證](results/selftest_validation/README.md)。

## Mac／Windows／Linux 本機 Demo

新版 [影片與照片 Demo](video_copy_demo/README.md) 提供影片對影片、照片對照片、
照片搜尋影片畫面三種測試，附合成範例與可在其他電腦重新安裝的工具。
Mac 可雙擊 `video_copy_demo/安裝Mac.command`，完成後雙擊 `video_copy_demo/啟動Demo.command`。
這套安裝使用 `video_copy_demo/.venv`，與下方 Jetson 的根目錄 `.venv` 分開。
ResNet18 使用 ImageNet 預訓練權重，尚未以亞洲人像資料微調。

沿用 `video_copy_demo/` 的 pHash / ResNet18 Demo，加入 Jetson 環境檢查、
授權素材下載、參考庫與批次結果。相似分數不是外流機率。

## Jetson 執行

在專案根目錄執行；系統安裝僅加入 FFmpeg，不升級系統、不重刷韌體。

```bash
sudo -v
bash scripts/setup_jetson.sh
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/run_experiment.py --method pHash
```

GPU 路徑針對已盤點的 ARM64、Python 3.12、L4T 39.2.1：

```bash
bash scripts/setup_gpu.sh
.venv/bin/python scripts/run_experiment.py --method ResNet18
```

GPU 安裝腳本包含實際 CUDA 運算驗證；若失敗，查看錯誤，不以 CPU 結果冒充 GPU。
PyTorch 套件與依賴可能占用數 GB；首次執行 ResNet18 另下載預訓練權重。

互動介面：

```bash
bash scripts/serve.sh
```

介面預設本機埠 7860。`<帳號>`、`<Jetson-IP>` 請換成自己的值（可記在下方說明的 `local_config.env`）。在筆電另開終端機：

```bash
ssh -N -L 7860:127.0.0.1:7860 <帳號>@<Jetson-IP>
```

瀏覽 `http://127.0.0.1:7860`。介面是兩片比較；批次腳本才會搜尋三支參考片段。

本次已啟動區域網路版本 `http://<Jetson-IP>:7860`，並以 Orca 瀏覽器驗證
pHash 壓縮案例與 ResNet18 CUDA 截取案例。重新啟動區域網路版本可用：

```bash
GRADIO_SERVER_NAME=0.0.0.0 bash scripts/serve.sh
```

目前 Jetson 專案位於 `~/video-copy-lab`；執行中的介面 PID 記在該目錄 `ui.pid`。
完整批次摘要見 [本次結果](results/summary.md)。

## 輸出

- `data/manifest.json`：素材署名、下載 SHA256、修改參數與預期時間位置。
- `data/features/`：以原片內容、方法、核心程式版本與取樣設定識別的特徵快取。
- `results/pHash/report.json`、`results/ResNet18/report.json`：來源、雙方區間、分數、查詢時間與端點誤差。
- 各結果目錄的 PNG：對應相似度熱圖。
- 無匹配的熱圖只顯示第一支參考片段，不代表它是匹配來源。

這是 3 個參考片段、6 個查詢的工程測試，只有一部參考影片來源。
未校準預設門檻，且取樣時間為原 Demo 的要求取樣位置，非影格級實測定位。
不要把測試案例的命中率當成正式資料集準確率。

## 現成基準資料

```bash
python3 scripts/prepare_vcsl_metadata.py
```

下載固定 commit 的 VCSL 官方標註、驗證對清單與特徵下載說明，
另產生前 100 對的原始標註摘錄。不下載外部原片或大型特徵壓縮檔。
詳見 [資料來源與授權](docs/datasets.md)。

`scripts/remote_terminal.py` 是本次 Orca 既有 SSH 終端的傳輸輔助，handle 只適用於目前工作階段。
輸入密碼時不得使用它傳送命令。

## 參數掃描

使用 [參數掃描腳本](scripts/parameter_sweep.py) 跑 216 組門檻、取樣間隔與
最短連續點數，輸出逐筆 CSV、分組統計與圖表。詳見 [執行說明](docs/parameter-sweep.md)。

## 本機設定（local_config.env）

與個人環境有關的值不進版本庫。需要時在專案根目錄建立 `local_config.env`（已列入 `.gitignore`），一行一個 `名稱=值`；同名環境變數優先。

| 名稱 | 用途 | 未設定時 |
|---|---|---|
| `PUBLIC_MV_PATH` | `sscd_eval`、`rotate_eval` 使用的公開 MV 影片 | `~/Downloads/public_mv.mp4` |
| `FACE_EVAL_MODEL_ROOT` | `face_eval` 的 InsightFace 模型資料夾 | `config.yaml` 的 `model_root` |
| `ORCA_REMOTE_TERMINAL` | `scripts/remote_terminal.py` 連到 Jetson 的 Orca 終端機代號 | 腳本停止並提示 |
| `JETSON_SSH`、`JETSON_IP` | 僅供自己查閱（上文的 `<帳號>@<Jetson-IP>`），程式不讀 | — |

