# Jetson 影片副本辨識部署草案

2026-11-17 已透過現有 SSH 終端執行唯讀盤點：

- 型號：NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super。
- 記憶體：MemTotal 7665016 kB（約 8GB 級）；家目錄所在磁碟可用約 409 GiB。
- Ubuntu 24.04.4、Python 3.12.3、L4T 39.2.1、MAXN_SUPER。
- 預設 /usr/bin/python3 無 torch、torchvision、tensorrt。
- GStreamer 的 nvv4l2decoder、nvvidconv、appsink 可用。
- PATH 無 ffmpeg、ffprobe、trtexec，常見 trtexec 路徑不存在。
- CUDA version.json 未找到，不能單憑此斷定驅動或所有 CUDA 元件缺少。

尚未安裝套件或測試模型；初次盤點的 OpenCV 子檢查有字串語法錯誤，已修正腳本並補查。

後續操作已完成：使用者目錄 venv 安裝 OpenCV、Gradio、PyTorch 2.14.1+cu132 / torchvision 0.29.1+cu132，
CUDA 矩陣乘法成功，pHash 與 ResNet18 均完成 6 個查詢。系統已加入 NVIDIA FFmpeg；
因它缺少 libx264，另在 venv 安裝 imageio-ffmpeg 0.8.1 作為軟體轉檔工具。
目前未部署 TensorRT engine 或驗證硬體解碼效能，實際結果見 `results/summary.md`。

## 先取得環境

在 Jetson 執行 `python3 -B scripts/jetson_probe.py`，取得型號、L4T、
JetPack 套件（未安裝 metapackage 不代表沒有 JetPack 元件）、Python、
PyTorch/CUDA、TensorRT、OpenCV 與 GStreamer 資訊。
腳本不安裝套件、不下載模型、不更改功耗模式；JSON 輸出到標準輸出。
選用套件缺少時會記錄錯誤並繼續。這只是環境盤點，不是推論驗證。

## 實作順序

1. 使用現有 JetPack 相容的 Python 環境，先完成 CPU pHash 基準。
2. 在相容的 NVIDIA PyTorch 或容器內驗證 ResNet18 特徵抽取與 GPU 推論。
   不使用分類輸出；保留池化後特徵、做 L2 正規化，以 cosine 比對。
3. 參考影片離線建索引。記錄來源 ID、檔案雜湊、取樣時間戳、模型權重識別、
   前處理與取樣設定，設定不同時不能共用索引。
4. 查詢先採小批次抽取特徵；逐影片搜尋連續、保序且速度一致的匹配區間。
   輸出來源和查詢的雙方區間，支援無匹配。最短匹配長度與門檻用驗證集決定。
5. 用獨立測試來源評估壓縮、縮放、截取及不相關影片；量測辨識、定位與耗時。
6. 基準正確後再轉 ONNX/TensorRT，於目標裝置建 engine。
   依已安裝 TensorRT 版本選擇精度設定，不直接套用最新版指令。
   比較特徵數值、檢索排序、片段區間與速度，確認加速後未破壞結果。
7. 解碼成為瓶頸時，依 L4T 對應文件使用 GStreamer nvv4l2decoder、nvvidconv。
   實際檢查 OpenCV 是否支援 GStreamer；不假設 pip opencv wheel 支援硬體解碼。
8. 最後加入本機網頁：上傳、方法選擇、候選影片、雙方區間與相似度熱圖。

先支援短影片、小型參考庫及單一使用者。時間定位保存實際解碼時間戳；
每秒取樣不代表具有影格級精度。變速與多段重排另設實驗。

## 用腳本節省代理操作

建議後續提供 setup、index、query、evaluate、serve 等命令入口。
這些入口尚未實作，目前只有環境盤點腳本。

- 安裝與建索引可重複執行，完成項目跳過，失敗回傳非零狀態。
- 特徵快取避免重複運算；完整日誌存檔，標準輸出只回傳摘要與檔案位置。
- 固定設定檔、資料清單、權重與版本；評估輸出 JSON/CSV 供報告使用。
- 代理主要負責設計、判讀結果與修正；批次工作由機器直接執行。
- 節省的是互動和日誌的 token，不會消除首次開發成本或 GPU 計算時間。

## NVIDIA 官方參考

- [PyTorch for Jetson 安裝](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)
- [PyTorch / JetPack 相容版本](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)
- [L4T r36.4.4 Accelerated GStreamer，僅為版本化參考，待盤點後選對應版](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/Multimedia/AcceleratedGstreamer.html)
- [TensorRT 安裝與 trtexec](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/installing.html)

官網提供部署與加速工具；副本辨識、時間對齊與驗證流程仍是本專題需實作的部分。
