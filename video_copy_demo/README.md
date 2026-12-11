# 影片與照片副本比對 Demo

在自己的電腦開啟瀏覽器操作，可測試：

- **影片對影片**：左右各放一支影片，找連續相符片段及約略時間。
- **照片對照片**：左右各放一張照片，比對原圖與壓縮、裁切、縮圖、翻轉或浮水印版本。
- **照片找影片畫面**：左邊放影片，右邊放照片，列出最高分的五個取樣畫面及約略秒數。
  可以直接從左邊影片擷取一張照片，作為正例測試。

每個分頁附有合成範例；不需要先準備資料集，也不需要 API 金鑰。
影片每支最多分析前 90 秒，預設每秒取樣，可能漏掉取樣點之間的短暫畫面。

## Mac 安裝與開啟

1. 安裝 [Python 3.12](https://www.python.org/downloads/)，解壓縮整個 Demo 資料夾。
2. 雙擊 **安裝Mac.command**，等候套件與 ResNet18 權重安裝完成。也支援已安裝 uv 的環境。
3. 雙擊 **啟動Demo.command**，瀏覽器會開啟 `http://127.0.0.1:7860`。
4. 使用完畢，在啟動程式的終端機按 `Control+C` 停止。

若無法雙擊，於終端機進入 Demo 資料夾後執行：

```bash
python3.12 install.py
.venv/bin/python launch.py
```

支援 Python 3.10–3.12。Apple Silicon 的 ResNet18 會自動選擇可用的 Apple MPS；
Intel Mac 使用 CPU 並安裝相容的 PyTorch 2.2.2 / torchvision 0.17.2。
硬體或系統不支援 MPS 時自動使用 CPU；結果會顯示實際裝置。

## Windows 安裝與開啟

1. 安裝 Python 3.12（包含 Python Launcher）。
2. 雙擊 **安裝Windows.bat**，等待安裝完成。
3. 雙擊 **啟動Demo.bat**。

也可在 PowerShell／命令提示字元進入 Demo 資料夾後執行：

```powershell
py -3.12 install.py
.venv\Scripts\python.exe launch.py
```

Windows 與 Linux 的安裝工具預設安裝 CPU 版 PyTorch，沒有獨立顯示卡也可操作。
如需 NVIDIA GPU，依 [PyTorch 官方安裝選擇器](https://pytorch.org/get-started/locally/)
安裝相容的 torch / torchvision 至本 Demo 的 `.venv`，程式便會自動選用可用的 CUDA。

## Linux

```bash
python3.12 install.py
.venv/bin/python launch.py
```

若系統缺少 venv，先透過該發行版套件管理器安裝相應的 `python3-venv`。

## 模型與移到其他電腦

- **pHash** 是感知雜湊基線，不需要訓練或權重。
- **ResNet18** 使用 ImageNet 預訓練權重抽取影像特徵，**尚未以 FairFace 或亞洲人像微調**。
  相似度不是「同一人」或「外流」的機率，預設門檻只供 Demo。
- 權重儲存於 `models/hub/checkpoints/`。安裝工具會預先下載；若隨附安裝包已有該檔，會直接使用。
  權重備妥後，使用自己的本機照片／影片進行比對不需要網路。
- 複製整個 Demo 資料夾（保留 `models/`）到另一台電腦，**在那台電腦重新執行安裝工具**。
  `.venv` 不可跨作業系統或處理器架構直接搬用；套件仍需在新電腦下載安裝。
- FFmpeg 由 `imageio-ffmpeg` 套件提供，標準安裝流程不要求另外安裝系統 FFmpeg。
- 只有 pHash 的輕量安裝：`python3.12 install.py --basic`。
  之後重新執行不含 `--basic` 的安裝命令即可補裝深度模型。

預設只監聽本機，不建立公開分享網址。開啟的終端機要保持運行。
可用環境變數 `DEMO_DEVICE=cpu` 強制使用 CPU，或 `GRADIO_SERVER_PORT=7861` 更換被占用的埠。
`TORCH_HOME` 可指定其他權重快取目錄。自動啟動瀏覽器可用 `DEMO_OPEN_BROWSER=0` 關閉。

## 操作建議

先按內建壓縮範例並使用 pHash，比對副本與不相關素材，再切換 ResNet18。
裁切、翻轉、重度遮蔽可能超出目前方法能力；ResNet18 也可能將兩張內容相近的不同照片評為高分。
這些案例可用來觀察失敗情況，不能把合成範例成功率當成真實資料集準確率。

照片支援 JPG、PNG、WebP 等 Pillow 可讀取格式，會校正 EXIF 方向；HEIC 請先匯出成 JPG。
影片建議 H.264 MP4。若照片取自影片第 90 秒以後，請先將影片裁成較短片段再測試。

## 驗證

安裝完成後，在 Demo 資料夾執行：

```bash
.venv/bin/python test_smoke.py
.venv/bin/python test_photos.py
TEST_RESNET=1 .venv/bin/python test_photos.py
```

Windows 把 Python 路徑換成 `.venv\Scripts\python.exe`；啟用模型測試時，PowerShell 先執行 `$env:TEST_RESNET="1"`。

Mac Apple Silicon 為本次實機驗證平台。Windows、Linux 與 Intel Mac 的安裝分支已提供，
但尚未在這些平台實機驗證。合成範例是程式生成的幾何圖形，沒有真實人物。

舊的 `Video_Copy_Detection_Colab.ipynb` 僅保留原影片版課堂筆記；三合一新版請以 `app.py` 為準。
