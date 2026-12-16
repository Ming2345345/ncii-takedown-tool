# 私密影像本機比對與下架輔助工具（性影像追蹤）

> 本專案為課堂與非商業研究用途之本機隱私保護工具，協助非自願性影像（NCII）與 AI 換臉（Deepfake）被害人在**不將個人照片、原始影像或臉部特徵向量上傳至任何外部伺服器**的前提下，完成「可疑影片人臉比對」、「已知外流影像指紋核對」與「離線申訴包及下架追蹤簿」。

---

## Mac 安裝與啟動（雙擊一個檔案即可使用）

不需要管理員權限，也不用先裝 Homebrew 或 Python。全部三個功能（人臉比對、照片／影片指紋、寫信申訴包與下架追蹤簿）都在同一個本機網頁內使用。

1. **下載專案（私人儲存庫）**：先登入有權限的 GitHub 帳號，前往 `Ming2345345/ncii-takedown-tool`，按頁面上方綠色 **`Code`** → **`Download ZIP`** 並解壓縮（或使用 `git clone`）。
2. **雙擊啟動檔**：打開資料夾，直接雙擊根目錄的 **`安裝並啟動.command`**。
3. **macOS 擋下未知來源時如何放行**：
   - 若出現「無法打開，因為無法驗證開發者」或「無法檢查是否包含惡意軟體」，請到「**系統設定**」→「**隱私權與安全性**」，往下捲找到 `安裝並啟動.command`，按「**仍要打開**」。
   - 或在 `安裝並啟動.command` 上按**右鍵（Control + 點按）** → 選「**打開**」→ 再按「**打開**」。
4. **第一次啟動會自動下載什麼（總計約 1 GB，約 3–15 分鐘）**：
   - 安裝工具 `uv`（約 15 MB）
   - 獨立 Python 3.11 與程式套件（FastAPI、OpenCV、PyAV、ONNX Runtime、InsightFace、pdqhash 等，約 500–700 MB）
   - 影片處理工具 `FFmpeg` / `ffprobe`（約 50–80 MB）
   - 人臉辨識模型 InsightFace **`buffalo_l`**（含 SCRFD `det_10g` 與 ArcFace `w600k_r50`，壓縮檔約 275 MB；**僅授權非商業研究用途**）
   - 註：照片／影片指紋（PDQ / vPDQ 與第二關 ORB）及申訴包／追蹤簿不需要額外神經網路權重。下載支援斷點續傳；若中途網路斷線，再雙擊一次就會接著做。
   - **之後每次使用**：雙擊同一個 **`安裝並啟動.command`** 就會直接開啟，不再重新下載。
5. **開啟網址**：完成後會自動在瀏覽器打開 **`http://127.0.0.1:8765`**（若 8765 被佔用會自動順延，終端機視窗會顯示實際網址）。若沒自動跳出，複製終端機裡的網址貼到瀏覽器即可。
6. **如何結束**：切回黑色終端機視窗按 **`Control + C`**，或直接關閉終端機視窗（只關瀏覽器分頁不會停止本機服務）。

詳細排錯與移除方式請見 **[安裝說明.md](安裝說明.md)** 或 **[mac/README.md](mac/README.md)**。

- **Windows 版（這次未測試）**：請見 [windows/README.md](windows/README.md)
- **Jetson 版（這次未測試）**：請見 [jetson/README.md](jetson/README.md)

---

## 目錄

- [0. 專案總覽](#0-專案總覽)
- [1. 第一部分：用照片比對影片（人臉比對）](#1-第一部分用照片比對影片人臉比對)
- [2. 第二部分：照片指紋（影像指紋比對，含影片指紋）](#2-第二部分照片指紋影像指紋比對含影片指紋)
- [3. 第三部分：寫信（離線申訴包與下架追蹤簿）](#3-第三部分寫信離線申訴包與下架追蹤簿)
- [4. 三部分共用的元件與基礎設施](#4-三部分共用的元件與基礎設施)
- [5. 模型、資料集、訓練：總表](#5-模型資料集訓練總表)
- [6. 限制、授權與參考文獻](#6-限制授權與參考文獻)
- [7. 老師可能會問的問題與簡答](#7-老師可能會問的問題與簡答)

---

## 0. 專案總覽

### 0.1 解決什麼問題

性影像外流或 AI 換臉被害人在求助與下架過程中，常面臨三個實務困境：

1. **找片怕二次外流**：坊間商業逆向人臉搜尋服務要求上傳本人照片或臉部特徵；但近代**模板反演（Template Inversion，指從人臉數字特徵向量反推出可辨識人臉影像的攻擊）**研究已證實，上傳 512 維人臉向量幾乎等同交出長相。
2. **單一技術無法涵蓋兩種外流型態**：**感知雜湊（Perceptual Hash，將視覺內容壓成短碼以比對近似副本的技術）**適合攔截「已知外流檔案的轉傳／壓縮／裁切」，但對「沒看過的全新 AI 換臉片」偵測率為 0%；反之，人臉特徵比對能找換臉片，但若只有已知原檔則用感知雜湊更精準、隱私負擔更低。
3. **找到後下架流程斷裂**：多數被害人不熟悉台灣《性侵害犯罪防治法》第 13 條、《兒少性剝削防制條例》第 8 條與美國《TAKE IT DOWN Act》的法定窗口與時效，通報後也缺乏追蹤下架進度與核對「換網址重新上傳」的工具。

本專案將「本機人臉比對」、「本機影像指紋核對（含自我測試）」、「離線申訴包與加密下架追蹤簿」整合於被害人自己的電腦上完成（與首爾市、Loti、Raksha Hash 等國內外方案的定位比較詳見 [docs/positioning_onepager.md](docs/positioning_onepager.md)）。

### 0.2 系統總流程圖

```mermaid
flowchart LR
    subgraph Local["被害人本機電腦（127.0.0.1，零上傳）"]
        direction TB
        subgraph P1["第一部分：用照片比對影片（人臉比對）"]
            A1["本人參考照片（唯讀）"] --> A2["SCRFD 偵測 + ArcFace 建平均樣板"]
            A3["待確認可疑影片"] --> A4["5 fps 抽幀 + 空間追蹤 + 軌跡投票"]
            A2 --> A4
            A4 --> A5["命中時間軸 / 預設模糊縮圖 / 離線 ZIP 報告"]
        end

        subgraph P2["第二部分：照片與影片指紋（感知雜湊）"]
            B1["已知外流原照 / 原片"] --> B2["第一關：PDQ / vPDQ + 去邊框 + 多區塊"]
            B1 -. "照片僅留本機記憶體" .-> B3["第二關：強化版 ORB 局部幾何特徵"]
            B4["可疑照片 / 截圖 / 影片"] --> B5["第一關比對（含 8 方向與 ±12° 轉正）"]
            B2 --> B5
            B5 -- "未命中且為照片" --> B6["第二關 ORB RANSAC 幾何對齊（>=24 點）"]
            B3 --> B6
            B5 --> B7["命中摘要 / 20 種變形自我測試"]
            B6 --> B7
        end

        subgraph P3["第三部分：寫信（申訴包與下架追蹤簿）"]
            C1["手動填入涉案網址 + 發現時間"] --> C2["選用：本機 DNS 辨識 CDN（不連線原站）"]
            A5 -- "純文字時間段與分數（無圖無向量）" --> C3["離線申訴包 ZIP（4 份中英法定草稿）"]
            B7 -- "PDQ / vPDQ 雜湊（無 ORB 特徵）" --> C3
            C2 --> C3
            C3 --> C4["加密下架追蹤簿（Scrypt + Fernet）"]
            C4 --> C5["48h / 24h 期限倒數 + 逾期追加草稿 + 重新上傳比對"]
        end
    end

    C3 -. "使用者人工核對後自行送出" .-> Ext["衛福部性影像處理中心 / iWIN / 平台 / StopNCII"]
```

### 0.3 本機處理不上傳的核心原則

- **網路隔離**：後端伺服器僅綁定本機迴路 `127.0.0.1`，不對區域網路或網際網路開放，並以 `TrustedHostMiddleware` 限制 `Host` 標頭。
- **不主動爬蟲**：系統絕不自動爬取色情網站或下載外部縮圖，避免觸犯台灣《兒童及少年性剝削防制條例》第 39 條無正當理由持有兒少性影像之重罪風險（詳見 [docs/privacy_architecture.md](docs/privacy_architecture.md) 第 6.3 節）。
- **零外部 AI／API 呼叫**：不使用任何雲端 LLM 寫申訴信，避免將被害人涉案網址與案情外洩給第三方商業服務，也避免法條幻覺。
- **嚴格分級隔離敏感資料**：
  - 參考照片、原始影片、ArcFace 512 維特徵向量永不寫入申訴包、下架追蹤簿或匯出報告。
  - 照片第二關強化版 ORB 局部特徵（座標＋描述子可能反推出大致畫面）僅存於本機記憶體，絕不進入申訴包、追蹤簿或預設匯出 JSON。
  - 上傳影片與縮圖皆置於權限 `0700` 的系統暫存資料夾，更換影片、按「清除暫存」或關閉程式時立即刪除。

### 0.4 目錄結構

```text
.
├── README.md                         # 本專案完整技術說明（本檔）
├── 安裝說明.md                        # Mac 一般使用者雙擊安裝與移除指南
├── 安裝並啟動.command                  # macOS 一鍵安裝並啟動（呼叫 mac/install_and_start.sh）
├── mac/                              # Mac 專用啟動腳本與說明（install_and_start.sh, README.md）
├── windows/                          # Windows 專用啟動腳本與說明（這次未測試）
├── jetson/                           # Jetson Orin Nano 專用說明（這次未測試）
├── face_check_app/                   # 主應用程式（三平台共用程式碼：本機 Web 介面與三大核心模組）
│   ├── server.py                     # FastAPI 本機後端、API 路由與暫存生命週期管理
│   ├── launch.py                     # 啟動檢查：自動驗證 SHA-256 並準備 FFmpeg 與 buffalo_l
│   ├── recognizers.py                # 人臉辨識抽象介面與 InsightFace buffalo_l 實作
│   ├── engine.py                     # 第一部分核心：參考樣板建置、抽幀、空間追蹤與軌跡投票
│   ├── face_exclusions.py            # 人臉片段人工排除／確認紀錄（本機 SQLite）
│   ├── face_report.py                # 人臉比對離線 ZIP 詳細報告（HTML / CSV / JSON）
│   ├── preview_video.py              # FFmpeg H.264 瀏覽器播放預覽檔轉檔（長邊 1280）
│   ├── fingerprint.py                # 第二部分核心：PDQ/vPDQ、去邊框、多區塊、小角度轉正、總比對流程
│   ├── video_hash.py                 # PyAV + pdqhash 獨立子行程（與 OpenCV FFmpeg 隔離）
│   ├── photo_orb_features.py         # 照片第二關強化版 ORB 局部特徵抽取與 RANSAC 單應性比對
│   ├── video_crop_features.py        # 影片偏移裁切截圖用 192-bit ORB 局部特徵與仿射對齊
│   ├── fingerprint_self_test.py      # 照片 20 種／影片 4 種變形自我測試與永久紀錄管理
│   ├── complaint_pack.py             # 第三部分核心：本機 DNS/CDN 辨識與 4 份中英申訴草稿 ZIP
│   ├── tracker.py                    # 加密下架追蹤簿（Scrypt + Fernet）、法定倒數與重傳比對
│   ├── tracker_api.py                # 下架追蹤簿 FastAPI 路由與 15 分鐘閒置鎖定工作階段
│   ├── changelog.py / CHANGELOG.md   # 版本紀錄解析與更新日誌
│   ├── requirements.txt              # 主應用程式套件清單
│   ├── static/                       # 本機純前端（index.html, fingerprint.js, complaint.js, tracker.js）
│   └── test_*.py                     # 單元測試（人臉匯出、低畫質前處理、指紋、旋轉、ORB2、追蹤簿）
├── docs/                             # 設計文件與背景研究
│   ├── privacy_architecture.md       # 隱私架構比較（本機 / 雜湊 / BFV 同態加密 / TEE / 法規查證）
│   ├── positioning_onepager.md       # 與首爾市、Loti、Raksha Hash 的定位對照
│   ├── datasets.md                   # 公開基準資料集盤點與授權（VCSL、FairFace、Blender 等）
│   ├── related_work.md               # 相關文獻與現有工具調查
│   ├── jetson-lab.md                 # 早期 Jetson Orin Nano 實驗、Demo 與參數掃描操作說明
│   ├── jetson-plan.md                # Jetson Orin Nano 環境盤點與部署草案
│   ├── parameter-sweep.md            # 216 組參數掃描執行說明
│   └── ui_mockups/                   # 介面設計草圖（含溫和支持款 D_supportive.svg）
├── scripts/                          # 離線研究與驗證腳本（不隨主應用程式執行）
│   ├── lowres_eval/                  # 低畫質（480p/360p）影片端前處理評估與數據（README.md, results.json）
│   ├── self_eval/                    # 亞洲臉負樣本與跨架構換臉評估腳本
│   ├── err_eval/                     # 誤差與三向評估腳本
│   ├── hash_eval/                    # PDQ / pHash 耐受度與大規模誤報評估腳本
│   ├── rotate_eval/                  # 小角度旋轉耐受度評估腳本
│   ├── sscd_eval/                    # 第二關候選方案（SSCD、DINOv2、ORB）比較腳本
│   ├── orb2_validation/              # 強化版 ORB 第二關大規模零誤判複驗腳本
│   └── overnight_orb_20261206/       # ORB 第二關延伸複驗腳本
└── video_copy_demo/                  # 早期影片／照片副本比對獨立 Demo（pHash / ResNet18）
```

### 0.5 快速安裝與啟動

Mac 使用方式已置於本頁最上方「[Mac 安裝與啟動](#mac-安裝與啟動雙擊一個檔案即可使用)」，完整排錯與移除方式請見 **[安裝說明.md](安裝說明.md)** 或 **[mac/README.md](mac/README.md)**。

- **Windows（這次未測試）**：請見 **[windows/README.md](windows/README.md)**（雙擊 `windows/install_and_start.bat`）。
- **Jetson（這次未測試）**：請見 **[jetson/README.md](jetson/README.md)** 與 **[docs/jetson-lab.md](docs/jetson-lab.md)**。

---

## 1. 第一部分：用照片比對影片（人臉比對）

### 1.1 這部分在做什麼（白話）

當被害人懷疑網路上流傳的某支影片（包含**從未外流過的全新 AI 換臉片**或偷拍片）裡面有自己，但不想把自己的照片上傳到網路服務時，這部分讓使用者在自己電腦上放入幾張日常照片（建議 10 張以上、不同角度與光線），再選取待確認影片。程式會自動在影片裡找出每一張人臉、追蹤同一張臉連續出現的區段，計算每張臉與使用者的相似度，最後只列出「疑似本人」的時間段與**預設模糊**的代表縮圖，交由使用者依照自己的步調決定是否點開確認。

### 1.2 完整流程

```mermaid
flowchart TD
    S1["1. 上傳多張本人參考照片（JPG/PNG/WebP/HEIC）"] --> S2["EXIF 轉正 + 短邊上限 1600px 縮放"]
    S2 --> S3["SCRFD 偵測人臉 + 5 點對齊至 112x112"]
    S3 --> S4["ArcFace 抽取 512 維 L2 正規化特徵"]
    S4 --> S5["雙輪種子篩選：合照僅取最像本人之單張臉（>=0.25），其餘立即丟棄"]
    S5 --> S6["特徵平均並 L2 正規化 -> 單一 512 維本人樣板 u"]

    V1["2. 上傳待確認影片"] --> V2["依 5 fps 抽幀 + 短邊縮放至 720px"]
    V2 --> V3["SCRFD 偵測（無臉時觸發近拍 320/0.35 備援）"]
    V3 --> V4["ArcFace 抽取每張臉 512 維特徵 v"]
    S6 --> V5["計算餘弦相似度 cos = u · v"]
    V4 --> V5
    V5 --> V6["純空間追蹤串接臉部軌跡（max_gap=1.5s, 過濾 <3 幀）"]
    V6 --> V7["整段軌跡投票（>=10% 幀達門檻）+ 合併連續區間（間隔 <=1.0s）"]
    V7 --> V8["輸出：命中片段（疑似>=0.26 / 高度>=0.31 / 待複核>=0.22）+ 互動時間軸 + 離線 ZIP 報告"]
```

### 1.3 演算法逐步推進

1. **參考照片樣板建置（`engine.py:build_reference_template`）**
   - **讀圖與防呆**：支援 `.jpg` / `.jpeg` / `.png` / `.webp` / `.heic`，且依檔案開頭 `ftyp` 標頭判斷真實格式（副檔名寫 `.jpg` 實為 HEIC 也能讀），依 EXIF 資訊轉正，短邊超過 `1600px` 先縮放至 `1600px` 加速偵測（不修改原檔）。
   - **三段式偵測備援**：先用 `det_size=640, det_thresh=0.5`；若找不到臉，依序降門檻補找 `960 / 0.35`（小臉／側臉）與 `320 / 0.35`（近拍臉占滿畫面）。
   - **兩輪種子精修與合照過濾**：
     - 優先選取「單人照且臉框佔畫面面積比例最大」者作為初始種子臉（若全是合照則取最大臉）。
     - 第一輪：對每張照片取與種子臉相似度最高且 `>= 0.25`（`MIN_OWNER_COS`）的臉，平均正規化為精修中心 `refined_ref`。
     - 第二輪：以 `refined_ref` 重新篩選每張照片最像的一張臉；低於 `0.25` 標記為「臉跟主要的人不像，所以沒用」，合照中其他人的特徵在迴圈內立即解除參照丟棄。
   - **樣板合成（平均正規化）**：將所有入選的 512 維單位向量 $\mathbf{e}_1, \dots, \mathbf{e}_m$ 取平均後再做 L2 正規化（把向量長度縮成 1，讓內積直接等於餘弦相似度）：
     $$\mathbf{u} = \frac{\frac{1}{m}\sum_{i=1}^{m}\mathbf{e}_i}{\left\|\frac{1}{m}\sum_{i=1}^{m}\mathbf{e}_i\right\|_2}$$
   - **品質與角度多樣性提醒**：透過 5 點人臉關鍵點（左右眼、鼻尖、左右嘴角）計算水平偏角指標 `yaw_proxy` 與傾斜角 `roll_deg`；若可用照片 `< 10` 張，或角度變化過小（`yaw_std < 0.075` 且 `yaw_span < 0.22` 且 `roll_span < 12.0°`），介面主動提示補充多角度照片。

2. **影片抽幀與人臉偵測（`engine.py:analyze_video`、`detect_video_faces`）**
   - 預設以 **`fps = 5.0`**（可調 `0.5–15.0`）、短邊縮放至 **`720px`**（可調 `360–1080`）循序解碼抽幀。
   - 偵測使用 SCRFD（預設 `det_size=640, det_thresh=0.5`）；若該幀完全找不到臉，自動觸發**近拍備援**（`det_size=320, det_thresh=0.35`，且臉框可見面積須達畫面 `1/4` 以上），解決臉貼近鏡頭時高解析偵測器漏檢的問題。
   - 偵測到 5 點關鍵點後，透過 `insightface.utils.face_align.norm_crop` 做相似變換（Similarity Transform）對齊為 `112×112` 標準人臉，再輸入 ArcFace 抽取 512 維 L2 正規化特徵 $\mathbf{v}$。

3. **餘弦相似度計算（`recognizers.py:BaseFaceRecognizer.compute_similarity`）**
   - 由於 $\mathbf{u}$ 與 $\mathbf{v}$ 皆已 L2 正規化（$\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$），**餘弦相似度（Cosine Similarity，衡量兩個向量夾角方向一致程度的指標，範圍 `[-1, 1]`）**簡化為內積：
     $$\text{sim}(\mathbf{u}, \mathbf{v}) = \cos(\theta) = \mathbf{u} \cdot \mathbf{v} = \sum_{d=1}^{512} u_d v_d$$
   - 單幀比對完立即只保留分數 `sim` 與正規化臉框座標，**不保存任何影片人臉特徵向量**。

4. **純空間臉部軌跡追蹤（`engine.py:track_faces_spatial`）**
   - 不依賴特徵向量做跨幀關聯（避免換臉片在部分影格特徵劇烈漂移時把同一人斷成多段），僅以空間幾何串接軌跡：
   - 兩幀間隔 `<= 1.5s`（`max_gap_s`）內，若臉框 **IoU（Intersection over Union，兩個框的交集面積除以聯集面積）** $\ge 0.2$，或框中心歐氏距離 $< 0.6 \times \text{size}$ 且寬度比介於 `(0.5, 2.0)`，即建立候選配對並由高分優先貪婪一對一配對。若當下僅有一張臉且僅有一條存活軌跡則直接延續。

5. **整段軌跡投票與片段切片（`engine.py:compute_segments_from_tracks`、`compute_hit_and_review_segments`）**
   - **為什麼用整段軌跡投票（$X \times \text{frac}_{k01}$）**：在跨架構換臉與強壓縮影片中，同一條臉部軌跡的逐幀相似度常大幅震盪，若要求「連續多幀都過門檻」或「整段中位數過門檻」會大量漏抓；改採整段軌跡比例投票可在不增加第二個模型的情況下顯著拉高召回率，同時壓低單幀雜訊誤報。
   - **判定規則**：
     - 僅評估長度 $\ge 3$ 幀（`DEFAULT_MIN_TRACK_LEN = 3`）的軌跡。
     - 設該軌跡總幀數為 $N$，所需達標幀數為 $\lceil k \cdot N \rceil$（投票比例 `vote_ratio` 預設 $k = 0.10$，可於介面調整 `0.01–1.0`）。
     - **疑似本人**：軌跡內 `sim >= 0.26`（`suspect_thr`）的幀數 $\ge \lceil k \cdot N \rceil$。
     - **高度疑似**：在命中片段內，`sim >= 0.31`（`high_thr`）的幀數亦達該片段總幀數的 $\ge k$ 比例。
     - **待人工複核**：未達 `suspect_thr` 的其餘軌跡，若 `sim >= 0.22`（`REVIEW_THRESHOLD`）的比例達 $k$，另列為「待人工複核」（不計入命中，供使用者檢視後手動確認或排除）。
     - **連續區間合併**：將命中軌跡內達門檻的幀依時間分群，相鄰間隔 `<= 1.0s`（`DEFAULT_SEGMENT_MERGE_GAP_S`）合併為同一片段；顯示長度不足 `0.6s`（`DEFAULT_MIN_SEGMENT_S`）則向兩側對稱補足至 `0.6s`。

6. **低畫質影片加強（BF1，程式已有、預設關閉、介面尚未開放開關）**
   - 位於 `engine.py:prepare_video_frame`、`detect_video_faces` 與 `analyze_video(..., lowres_enhance=False)`。
   - **演算法**：當原影格短邊小於 `720px`（如 480p／360p）時，捨棄容易糊掉小臉細節的 bilinear 縮放，改以 **OpenCV Lanczos4 放大 2 倍**（方法 B），並將偵測到的臉框座標以 `target_scale / 2.0` 映射回 720p 基準空間；若該幀在主偵測 `640 / 0.5` 找不到臉，才補跑一次高解析低門檻偵測 **`1280 / 0.35`**（方法 F1）。
   - **現況**：預設關閉（`lowres_enhance=False`），網頁介面尚未提供開關；目前僅以 24 支歐美臉 DFDC 影片驗證，詳見第 1.7 節。

### 1.4 用到的模型

| 模型檔案（位於 `buffalo_l.zip`） | 架構與功能 | 基於哪篇論文／技術 | 原作者訓練資料集 | 本專案狀態 | 授權 |
|---|---|---|---|---|---|
| `det_10g.onnx` | **SCRFD-10GF**（單階段人臉偵測＋5 點關鍵點定位） | Guo et al. (2021), *SCRFD* [arXiv:2105.04714](https://arxiv.org/abs/2105.04714) | WIDER FACE（依原論文） | **正式啟用**（ONNX Runtime 推論） | InsightFace 預訓練模型：**僅限非商業研究用途** |
| `w600k_r50.onnx` | **ArcFace ResNet-50**（輸出 512 維臉部特徵向量） | Deng et al. (CVPR 2019), *ArcFace: Additive Angular Margin Loss* [arXiv:1801.07698](https://arxiv.org/abs/1801.07698) | WebFace600K（約 60 萬張臉，對應檔名 `w600k`） | **正式啟用**（ONNX Runtime 推論） | InsightFace 預訓練模型：**僅限非商業研究用途** |
| `1k3d68.onnx`、`2d106det.onnx`、`genderage.onnx` | 3D/2D 密集關鍵點、性別年齡估計 | InsightFace `buffalo_l` 套件隨附 | InsightFace 官方發布 | **未載入**（程式指定 `allowed_modules=["detection", "recognition"]`） | 同上 |
| AdaFace IR-101（實驗對照） | 品質自適應邊界損失人臉辨識 | Kim et al. (CVPR 2022), *AdaFace* [arXiv:2204.00964](https://arxiv.org/abs/2204.00964) | WebFace12M（依上游模型） | **僅實驗評估，未啟用**（`recognizers.py` 註解記載 v5 評估證實對低畫質換臉無助益） | MIT（上游程式與權重） |

> **重要說明**：本專案**沒有自行訓練或微調**上述任何模型，皆為本機離線載入官方預訓練 ONNX 權重，僅使用公開資料集進行門檻校準與準確率評估。

### 1.5 用到的套件／函式庫

對照 `face_check_app/requirements.txt` 與實際 `import`：

| 套件 | 代表什麼技術 | 在第一部分做什麼 |
|---|---|---|
| `insightface==2.1` | 深度人臉分析框架（封裝 SCRFD 與 ArcFace） | 透過 `FaceAnalysis` 載入 `buffalo_l`，並用 `face_align.norm_crop` 做 5 點關鍵點仿射對齊 |
| `onnxruntime` | 跨平台神經網路推論引擎（支援 macOS CoreML 與 CPU） | 實際執行 `det_10g.onnx` 與 `w600k_r50.onnx` 推論；Mac 優先使用 `CoreMLExecutionProvider`，失敗自動退回 CPU |
| `opencv-python` | 電腦視覺與影片解碼函式庫（OpenCV） | 影片逐幀解碼（`VideoCapture`）、縮放（`INTER_AREA`/`INTER_LINEAR`/`INTER_LANCZOS4`）、臉部馬賽克與畫框、JPEG 編碼 |
| `numpy` | 數值矩陣運算 | L2 正規化、樣板平均、餘弦相似度內積（`np.dot`）、軌跡統計（中位數、比例） |
| `pillow` | Python 影像處理庫（PIL） | 讀取參考照片、依 EXIF 方向轉正（`ImageOps.exif_transpose`）與 RGB 轉換 |
| `pillow-heif`（非 macOS） | HEIF/HEIC 影像解碼（libheif 綁定） | 在 Windows／Linux 上將 iPhone `.heic` 參考照轉為暫存 JPEG（macOS 改用內建 `sips`） |
| `onnx` / `scipy` / `scikit-image` | ONNX 格式支援與科學影像運算 | 列於 `requirements.txt` 作為 `insightface` 相依套件（確保 `--only-binary` 預編檔安裝，本專案程式未直接 `import`） |

### 1.6 關鍵函式對照

| 檔案:函式 | 它負責什麼 | 輸入 → 輸出 |
|---|---|---|
| `face_check_app/recognizers.py:ArcFaceBuffaloLRecognizer.load` | 依序嘗試 CoreML／CPU 載入 `buffalo_l` 並暖機驗證 | 模型路徑 → 初始化 `_app` 與裝置標籤 |
| `face_check_app/recognizers.py:ArcFaceBuffaloLRecognizer.detect_and_embed` | 單張影像執行 SCRFD 偵測、112×112 對齊與 ArcFace 512 維特徵抽取 | BGR 影像、`det_size`、`det_thresh` → `list[DetectedFace]` |
| `face_check_app/engine.py:build_reference_template` | 讀取參考照片、雙輪種子過濾合照他人臉、合成單一 512 維樣板並檢查角度多樣性 | 辨識器、照片路徑清單 → `TemplateState`（含 `template_emb` 與逐張狀態） |
| `face_check_app/engine.py:prepare_video_frame` | 影片影格縮放至短邊 720px；若開 `lowres_enhance` 且低於 720p 則改 Lanczos4 放大 2 倍 | 原始影格、`short_side`、`lowres_enhance` → `(det_frame, ref_h, ref_w, box_scale)` |
| `face_check_app/engine.py:detect_video_faces` | 執行主偵測；無臉時依設定觸發小臉補找（1280/0.35）或近拍備援（320/0.35） | 辨識器、影格 → `list[DetectedFace]` |
| `face_check_app/engine.py:track_faces_spatial` | 以時間間隔 `<=1.5s` 與 IoU／中心距離規則將逐幀臉框串接為臉部軌跡 | 逐幀臉清單、時間戳清單 → 軌跡清單 `tracks` |
| `face_check_app/engine.py:compute_segments_from_tracks` | 執行整段軌跡比例投票（`>=vote_ratio`），並合併間隔 `<=1.0s` 的達標區間 | `tracks`、門檻參數 → `(segments, bands)` |
| `face_check_app/engine.py:compute_hit_and_review_segments` | 在命中軌跡之外，對其餘軌跡以 `0.22` 計算「待人工複核」片段 | `tracks`、門檻參數 → `(segments, review, bands)` |
| `face_check_app/engine.py:analyze_video` | 串接抽幀、偵測、相似度計算、追蹤、投票與模糊縮圖產生的總入口 | 辨識器、樣板向量、影片路徑、參數 → 完整分析結果字典 |
| `face_check_app/face_exclusions.py:SegmentDecisionStore` | 以本機 SQLite（`0600`）保存使用者對片段的「排除」與「確認是我」標記 | 影片雜湊、參考照雜湊、決策集合 → 持久化決策紀錄 |
| `face_check_app/face_report.py:build_face_report_zip_bytes` | 在記憶體組成離線報告 ZIP（`report.html`、`segments.csv`、`frames.csv`、`result.json`），非命中臉打馬賽克 | 比對工作字典、門檻、是否含畫面 → ZIP 位元組 |

### 1.7 怎麼驗證的

以下數字引自本版本庫的文件與本機實驗紀錄。

#### 0.26 與 0.31 兩條門檻怎麼訂的

想像找 **1 萬個跟你無關的陌生人**，每個人的臉都跟你的照片比一次，得到「有多像你」的分數，然後從最像排到最不像：

```text
最不像你                                             最像你
  ├──────────────────────────┼──────────────┼──────────┤
                           0.26           0.31
  一般陌生人                  │              └ 右邊只剩約  1 個陌生人（萬分之一）→ 高度疑似
                             └─────────────── 右邊只剩約 10 個陌生人（千分之一）→ 疑似本人
```

- **0.26（疑似本人）**：1 萬個陌生人裡，大約只有 10 個能像你到這個程度。
- **0.31（高度疑似）**：1 萬個陌生人裡，大約只有 1 個能像你到這個程度，比 0.26 嚴 10 倍。

實際量法：6 張不同場合的本人照片平均成一個樣板，與 FairFace 東亞＋東南亞 35,124 張非本人的臉比對，換不同的 6 張重做 20 次取平均。

| 門檻 | 允許的陌生人誤認率 | 35,124 張中約幾張超過 | 算出的門檻 | 20 次的範圍 |
|---|---|---|---|---|
| 0.26 疑似本人 | 0.1% | 35 張 | 0.259 | 0.250–0.269 |
| 0.31 高度疑似 | 0.01% | 3～4 張 | 0.311 | 0.287–0.326 |

出處：本機實驗紀錄 `results/self_eval_draft/asian_negatives.md`（未納入版本庫）。限制：0.31 只由最高的三四張臉決定，較不穩；這是單張臉的比率，不等於整支影片的誤報率；樣板只來自一位使用者。

1. **亞洲臉門檻校準與單張 vs. 多張樣板**（出處：[docs/privacy_architecture.md](docs/privacy_architecture.md#L80)）：
   - 以公開資料集 **FairFace** 東亞＋東南亞 35,124 張臉評估誤報率（FAR，False Accept Rate，把陌生人誤認成自己的比例）：6 張跨場合平均樣板在亞洲臉 `FAR = 0.1%` 時門檻為 **`0.259`**（因此本專案預設採 **`0.26`**）。
   - 若改用歐美臉為主的 **LFW** 校準門檻 `0.171`，亞洲臉實際 FAR 會暴增 23 倍至 **`2.30%`**（東亞男性子群組更達 **`4.59%`**）。
   - 單張照參考的最差安全間距會惡化至 `-0.049`，故產品引導使用者提供多張跨場合照片。
2. **跨架構換臉與強壓縮（整段軌跡投票效果）**（出處：[docs/privacy_architecture.md](docs/privacy_architecture.md#L81-L82)）：
   - 同 ArcFace 空間換臉器 A（`inswapper_128`）：720p 認出率 **`100.0%`**，H.264 CRF 35＋360p 仍達 **`88.9%`**。
   - 跨架構獨立編碼器換臉器 B（`blendswap_256`，內建 BlendFace）：逐幀中位數規則在 360p 會掉到 **`8.3%`**；改採整段軌跡投票（$X \times \text{frac}_{k01}$，門檻 `0.26`、軌跡 $\ge 10\%$ 幀達標）後，720p／480p／360p 認出率提升至 **`83.3% / 66.7% / 52.8%`**，DFDC 非本人軌跡誤報 **`0.0%`**（亞洲臉軌跡誤報粗估約 `0.7%`）。
   - 推論速度（同出處第 87 行）：Apple M3（CoreML）單臉每幀約 **`22.5 ms`**（SCRFD `18.7 ms`＋ArcFace `3.8 ms`）；Jetson Orin Nano Super GPU 實測約 **`51 ms/幀`**。
3. **低畫質影片前處理（BF1）評估**（出處：[scripts/lowres_eval/README.md](scripts/lowres_eval/README.md) 與 [scripts/lowres_eval/results.json](scripts/lowres_eval/results.json)）：
   - 測試資料：從公開資料集 **DFDC**（`dfdc_train_part_00.zip`）抽出 **24 支歐美臉影片**（16 支 REAL＋8 支 FAKE），搭配 100 個 LFW 負樣本樣板（每組 `2,400` 次影片×樣板比對）。
   - **標準降畫質（480p CRF 28 / 360p CRF 35）**：基準 A 與 BF1 皆為 `24/24` 命中，非本人誤報率維持 `0.167/100`（480p）與 `0.000/100`（360p），待複核反降（`0.333 → 0.250/100`）。
   - **遠景小臉 480p（臉寬 19–25 px）**：基準 A 命中 `3/24`（＋待複核 5），開啟 BF1 提升至 **`9/24`**（＋待複核 4，共 `13/24`），找臉率從 `89.8%` 升至 **`100.0%`**，非本人誤報 `0.000/100`。
   - **遠景小臉 360p（臉寬 14–19 px）**：找臉率從 `49.4%` 救回至 **`95.2%`**，但因極小臉＋高壓縮資訊上限，ArcFace 分數全低於 `0.22`（`0/24` 命中）。
4. **自動化單元測試**：`face_check_app/test_no_default_photos.py`、`test_video_closeup.py`、`test_lowres_preprocess.py`、`test_face_review.py`、`test_face_export.py`。
5. **樣本限制**：低畫質加強僅在 24 支歐美臉 DFDC 影片與 LFW 負樣本上驗證，尚未在亞洲臉大規模影片庫實測誤報變化；360p 極小臉（<20 px）屬辨識模型本身的物理資訊瓶頸。

---

## 2. 第二部分：照片指紋（影像指紋比對，含影片指紋）

### 2.1 這部分在做什麼（白話）

當被害人手上**已經有外流的原始照片或原始影片**，想確認網路上出現的另一張截圖、壓縮圖、翻拍圖或剪輯短片「是不是同一份外流檔案」，或者想建立不可還原的「數位指紋」留存與比對，就使用這部分。程式會把圖片或影片轉成不可還原的短碼（256 位元指紋），即使檔案被 LINE／IG 壓縮、加手機截圖邊框、裁切、翻轉、小角度歪斜，甚至大幅裁切、貼圖遮擋或翻拍，都能透過兩關機制核對出來；並內建「自我測試」讓使用者親眼驗證 20 種變形是否認得出來。

#### 影像指紋 vs. 人臉特徵的關鍵差別

| 比較項目 | 第一部分：人臉特徵（ArcFace 512 維浮點向量） | 第二部分：影像指紋（PDQ / vPDQ 256-bit 感知雜湊） |
|---|---|---|
| **在認什麼** | 「畫面裡的臉是不是同一個人」 | 「這份檔案是不是同一張照片／同一段影片的副本」 |
| **抓不抓得到全新 AI 換臉片** | **可以**（只要換上被害人的臉） | **不行（0%）**（視覺構圖與像素來源完全不同） |
| **能不能反推出原圖／長相** | **高風險**：可被 Template Inversion 反推出逼真人臉 | **極低（單向不可還原）**：僅 256 位元低頻正負號，無法還原畫面（註：第二關局部 ORB 特徵除外，故嚴格留在自己電腦記憶體） |
| **適用場景** | 懷疑陌生影片或換臉片中有自己 | 確認已知外流原檔的轉傳、截圖、剪輯或再上傳 |

### 2.2 完整流程

```mermaid
flowchart TD
    In1["已知外流原照 / 原片"] --> B1["第一關建檔：照片取全圖、去邊框、6 尺度中心與 2x2/3x3 網格 PDQ；影片用 PyAV 子行程每 0.25s 算 vPDQ、固定去邊框與中心 PDQ"]
    In1 -. "僅存本機記憶體（不進申訴包/追蹤簿）" .-> B2["照片建立第二關強化版 ORB（1,000 點, 256-bit）；影片建立每幀最多 120 點 192-bit ORB（供偏移裁切截圖）"]

    Q["待比對可疑照片 / 截圖 / 影片"] --> S1["第一關原方向比對：PDQ/vPDQ 漢明距離 <= 31（品質 >= 50），含像素空間 8 方向對稱與多區塊共識"]
    B1 --> S1
    S1 -- "命中" --> Hit1["第一關命中（附距離、方向、片段區間）"]
    S1 -- "影片截圖未命中" --> VOff["影片偏移裁切比對：192-bit ORB + 仿射幾何對齊（>=12 點）"]
    B2 --> VOff
    VOff -- "命中" --> HitV["偏移裁切命中"]
    S1 -- "未命中且開啟小角度歪斜" --> S1R["第一關小角度轉正（±2°..±12°, 最大內接矩形），採更嚴格門檻（照片全圖<=26 / 影片<=24）"]
    S1R -- "命中" --> HitR["轉正命中（標示估計歪斜角度與距離）"]
    S1R -- "仍未命中且為照片對照片" --> S2["第二關：強化版 ORB（Lowe 0.75 + RANSAC 單應性 >= 24 點）"]
    B2 --> S2
    S2 -- "命中" --> Hit2["第二關命中（標示：疑似，請自己再看一眼確認）"]
    S2 -- "未命中" --> Miss["未命中"]
```

### 2.3 演算法逐步推進

1. **核心雜湊：PDQ（256-bit 感知雜湊）與漢明距離（`fingerprint.py:compute_pdq_from_rgb`、`hamming_distance_hex`）**
   - **DCT（Discrete Cosine Transform，離散餘弦轉換）**能把影像從像素空間轉成頻率成分，保留代表整體輪廓與明暗結構的低頻訊號，濾掉壓縮與微調造成的高頻雜訊。
   - **PDQ 運作原理**：由 Meta ThreatExchange 設計，先轉灰階並以 Jarosz 濾波降採樣至 `64×64`，做 2D-DCT 取左上 `16×16` 低頻係數（共 256 個值），以中位數為界二值化為 256 個 bit（輸出為 64 字元十六進位字串），同時輸出 `0–100` 的**品質分數（Quality Score）**以過濾全黑、純色或缺乏紋理的無效影像。
   - **漢明距離（Hamming Distance）**：計算兩條 256 位元指紋 $a, b$ 有幾個位元不同（透過 XOR 與預建 `_POPCOUNT_LUT` 查表向量化加速）：
     $$d_H(a, b) = \sum_{i=1}^{256} (a_i \oplus b_i)$$
   - **官方預設門檻**：依循 Meta ThreatExchange 官方常數，距離 **`<= 31`**（256 個特徵點裡差 31 點以內）且品質分數 **`>= 50`** 視為同一張影像。

2. **自動去邊框、多尺度中心裁切與重疊網格（`fingerprint.py:detect_border_box`、`build_image_region_hashes`、`match_image_regions`）**
   - **為什麼需要**：原始 PDQ 遇到手機截圖上下黑邊／狀態列或裁切 15%–25% 時，距離會大幅飆升導致漏抓。
   - **自動去邊框**：掃描四邊低變異單色列（`color_tol=12`, `pure_ratio_thr=0.88`, `ui_ratio_thr=0.60`，最多裁 35%），並允許跨過狀態列文字或分隔線；保留原圖與去邊框圖並列比對。
   - **多區塊結構**：除原圖全圖與去邊框全圖外，額外計算 6 組中心裁切（`95%, 90%, 85%, 80%, 75%, 70%`）、`2×2` 重疊網格（每塊寬高 `70%`）與 `3×3` 重疊網格（每塊寬高 `55%`）。
   - **防止誤報的共識規則（`region_mode="consensus_or_strict"`）**：
     - 全圖（原圖或去邊框）距離 `<= 31` 直接命中；
     - 或中心區塊距離達嚴格門檻 **`<= 24`**（`DEFAULT_REGION_STRICT_THRESHOLD`）；
     - 或同一個方向下，至少 **`2`** 組獨立區塊（`DEFAULT_REGION_CONSENSUS_MIN`）距離 `<= 31`。
   - **8 方向對稱（二面體群 $D_4$）**：查詢端在像素空間產生原方向、順／逆時針 90°、180° 與四種翻轉共 8 方向（`compute_pdq_dihedral_pixel`），避免非 2 的冪次解析度在 DCT 空間直接轉置產生的些微誤差。

3. **小角度歪斜自動轉正（`fingerprint.py:rotate_and_crop_inscribed`、`_match_image_with_small_rotation`）**
   - **觸發時機**：預設開啟（`DEFAULT_ALLOW_SMALL_ROTATION=True`），僅在第一關原方向未命中時執行，**舊指紋庫免重建**。
   - **最大內接矩形裁切**：對查詢圖依由小到大角度（`-2°, +2°, -4°, +4°, ..., ±12°`，可選上限 `6°/10°/12°`）先縮至長邊上限 `384px` 旋轉，再以 `largest_inscribed_rect_same_aspect` 裁出維持原長寬比的最大內接矩形：
     $$\text{scale}(\theta) = \frac{1}{\cos|\theta| + r \sin|\theta|}, \quad r = \max\left(\frac{w}{h}, \frac{h}{w}\right)$$
     消除旋轉造成的黑色空白三角。
   - **收緊門檻防誤報**：因多角度嘗試會增加碰巧撞中的機會，轉正後全面收緊門檻：照片全圖 **`<= 26`**、多區塊共識 **`<= 28`**（至少 2 塊）、中心嚴格 **`<= 22`**；影片影格全圖 **`<= 24`**、影片裁切內框 **`<= 22 / 26`**。

4. **影片指紋（vPDQ）與影片偏移裁切（`video_hash.py`、`fingerprint.py:extract_video_vpdq`、`video_crop_features.py`）**
   - **vPDQ 逐幀取樣**：透過獨立子行程 `video_hash.py` 用 **PyAV** 解碼影格（與主行程 OpenCV 內附的 FFmpeg 隔離，避免動態函式庫衝突；macOS 另以 `sandbox-exec` 阻斷子行程網路），預設每 **`0.25 秒`** 取一幀（可選 `1.0 / 0.5 / 0.25s`，相容 Meta `vpdq 0.2.5` 時間點計算方式）。
   - **固定邊框估計**：從影片均勻取最多 24 幀偵測邊框，取各邊厚度的**第 15 百分位數**作為全片固定邊框，避免單一暗場景誤切畫面。
   - **影片比對條件**：影片對影片須雙方各至少 **`2`** 個合格影格（`DEFAULT_MIN_VIDEO_MATCH_FRAMES = 2`）達距離門檻才算可能命中，並自動將連續命中影格合併為時間片段。
   - **影片截圖偏移裁切（`video_crop_features.py`）**：為支援對影片畫面做單側或雙側 `5%–30%` 偏移裁切的截圖比對，影片建檔時額外為每幀保留最多 **120 組 192-bit ORB 描述子與量化座標**（長邊上限 `512px`）；比對時以漢明距離 KNN（比率 `< 0.83`、距離 `<= 48`）搭配 OpenCV `estimateAffine2D`（RANSAC）與純平移縮放重估驗證幾何一致（內點 `>= 12`、內點比例 `>= 0.65`、凸包面積覆蓋 `>= 3.5%`、重投影誤差 `<= 0.018`、描述子中位距離 `<= 32`）。

5. **照片第二關：強化版 ORB 局部幾何對齊（`photo_orb_features.py`）**
   - **為什麼需要**：PDQ 屬全域低頻特徵，面對大幅裁切（僅留中心 50%）、大面積彩色貼圖遮擋（30%）、或手機翻拍螢幕的梯形透視變形時必然失效。
   - **觸發條件**：預設開啟（`DEFAULT_ENABLE_STAGE2_ORB=True`），**只在第一關（含小角度轉正）認不出來時，針對「已知照片對可疑照片／截圖」啟用**。
   - **演算法步驟**：
     1. 灰階縮放至長邊上限 `640px`，以 **ORB（Oriented FAST and Rotated BRIEF，結合角點偵測與旋轉不變二值描述子的傳統局部特徵演算法）**抽取最多 **`1,000` 個特徵點**（256-bit 描述子，`scaleFactor=1.2, nlevels=8, fastThreshold=10`），座標量化去重。
     2. 使用 `cv2.BFMatcher(cv2.NORM_HAMMING)` 做 `k=2` 最近鄰比對，套用 **Lowe Ratio Test（`d1 < 0.75 * d2`）**、描述子漢明距離 `<= 64` 與一對一去重。
     3. 以 **RANSAC（Random Sample Consensus，隨機抽樣一致演算法，能在大量錯誤配對中找出符合幾何變換的正確點群）**估計 **單應性矩陣（Homography，描述平面透視變換的 3×3 矩陣）**`cv2.findHomography(..., reprojThreshold=5.0, maxIters=1000, confidence=0.995)`。
     4. 檢查退化矩陣（`abs(det(H[:2,:2])) >= 1e-4`）與雙邊內點凸包覆蓋率 `>= 1.5%`（`MIN_COVERAGE=0.015`，避免所有點擠在一個小角落或浮水印上）。
     5. **判定門檻**：幾何一致內點數 **`>= 24`**（`MIN_INLIERS=24`）才算達標，介面明確標示「疑似，請自己再看一眼確認」。
   - **隱私邊界**：ORB 座標與描述子僅留本機記憶體（或使用者明確勾選警示後的個人備份 JSON），**絕不寫入申訴包、下架追蹤簿或預設匯出檔**。

6. **內建自我測試（`fingerprint_self_test.py`）**
   - 照片自動產生 **20 種變形**（JPEG 70/40、縮到一半、模擬 LINE/IG 轉傳、手機截圖邊框、裁切 10%/25%、加字、亮度 +20%、水平翻轉、旋轉 90°、斜角 3°/5°/10°/15°；第二關補救項：裁切 50%、貼圖遮擋 30%、翻拍透視 16%；以及誠實展示極限的 2 項：大面積文字浮水印、偏移裁切＋滿版浮水印＋調色組合）並支援加選無關照片做反向對照；短片產生 **4 種變形**（含手機螢幕錄影上下黑邊）。
   - 長邊超過 `2048px` 的照片在自我測試時會先縮至 `2048px`（原檔不改）；測試紀錄獨立保存於 `~/性影像追蹤_自我測試紀錄/`（權限 `0700`/`0600`），只有使用者在介面確認刪除才會移除。

### 2.4 用到的模型與演算法（區分產品啟用 vs. 僅實驗）

| 技術／模型 | 類型與來源 | 論文／出處 | 原作者訓練資料集 | 本專案狀態 | 授權 |
|---|---|---|---|---|---|
| **PDQ**（256-bit） | 傳統 DCT 感知雜湊（**非深度學習模型**） | Meta ThreatExchange [hashing.pdf](https://github.com/meta/ThreatExchange/blob/main/hashing/hashing.pdf) | 無（數學濾波＋DCT，無需訓練） | **產品第一關正式啟用** | Meta C++ PDQ：`BSD-3-Clause`；`pdqhash` Python 綁定：`MIT` |
| **vPDQ** | 逐幀 PDQ 影片指紋規格 | Meta ThreatExchange [vpdq](https://github.com/meta/ThreatExchange/tree/main/vpdq) | 無 | **產品第一關正式啟用**（`video_hash.py` 以 PyAV＋`pdqhash` 實作） | `BSD-3-Clause`（PyAV）／`MIT`（pdqhash） |
| **ORB**（強化版 1,000 點 / 影片 120 點） | 傳統局部角點與二值描述子（**非深度學習模型**） | Rublee et al. (ICCV 2011), *ORB: An efficient alternative to SIFT or SURF* | 無（手工特徵，無需訓練） | **產品正式啟用**（照片第二關＋影片偏移裁切） | OpenCV：`Apache-2.0` |
| **pHash**（64-bit） | 傳統 DCT 感知雜湊 | 標準 32×32 DCT 64-bit pHash | 無 | **僅作對照函式保留**（`compute_phash64_from_rgb`）與早期 Demo | — |
| **SSCD**（實驗對照） | 自監督副本偵測深度模型 | Pizzi et al. (CVPR 2022), *SSCD* | DISC21（Meta 官方） | **僅實驗評估，未啟用**（`scripts/sscd_eval/`） | MIT |
| **DINOv2 ViT-S/14**（實驗對照） | 自監督視覺 Transformer | Oquab et al. (2023), *DINOv2* | LVD-142M（Meta 官方） | **僅實驗評估，未啟用**（`scripts/sscd_eval/dinov2_standalone.py`） | Apache-2.0 |
| **ResNet18**（早期實驗） | 卷積神經網路特徵抽取 | He et al. (CVPR 2016) | ImageNet-1K（PyTorch 官方權重） | **僅早期 Demo／Jetson 實驗**（`video_copy_demo/`），未進主程式 | BSD-3-Clause（torchvision） |

### 2.5 用到的套件／函式庫

| 套件 | 代表什麼技術 | 在第二部分做什麼 |
|---|---|---|
| `pdqhash==0.2.9` | Meta 官方 C++ PDQ 演算法的 Python/Cython 綁定 | 計算 256-bit PDQ 雜湊與 0–100 品質分數（`pdqhash.compute`、`compute_dihedral`） |
| `av`（PyAV） | FFmpeg 的 Python 綁定（預編檔內附 FFmpeg） | 在獨立子行程 `video_hash.py` 中解碼影片影格並依 ITU-601 轉 RGB24 算 vPDQ |
| `opencv-python` | OpenCV 電腦視覺函式庫 | 去邊框後裁切、小角度旋轉（`warpAffine`）、ORB 特徵抽取（`ORB_create`）、暴力漢明比對（`BFMatcher`）、RANSAC 單應性／仿射驗證（`findHomography`、`estimateAffine2D`） |
| `numpy` | 數值與位元陣列運算 | `packbits` 位元打包、`_POPCOUNT_LUT` 向量化漢明距離矩陣、百分位數估計固定邊框 |
| `pillow` | Python 影像處理庫 | 讀圖、EXIF 轉正、自我測試產生 20 種合成變形（JPEG 壓縮、裁切、貼圖、浮水印、調色等） |
| `pillow-heif`（非 macOS） | HEIF/HEIC 解碼 | Windows／Linux 讀取 `.heic` 照片（macOS 用系統內建 `sips`） |

### 2.6 關鍵函式對照

| 檔案:函式 | 它負責什麼 | 輸入 → 輸出 |
|---|---|---|
| `face_check_app/fingerprint.py:build_fingerprint_entry` | 為已知照片（PDQ＋多區塊＋本機 ORB2）或影片（vPDQ＋固定去邊框＋中心裁切＋局部 ORB）建立指紋項目 | 檔案路徑、檔名、取樣間隔 → 指紋項目字典 |
| `face_check_app/fingerprint.py:build_image_region_hashes` | 產生單張圖片的原圖、去邊框、6 組中心裁切與 2×2／3×3 網格 PDQ 指紋 | RGB 影像、選項 → `(regions, debordered)` |
| `face_check_app/fingerprint.py:detect_border_box` | 偵測上下左右近單色／低變異邊框（手機狀態列、黑邊、聊天框） | RGB 影像 → `(top, bottom, left, right)` 或 `None` |
| `face_check_app/fingerprint.py:match_image_regions` | 執行圖片對圖片的多區塊、8 方向與共識規則比對 | 查詢幀、目標幀、指紋項目 → 比對結果字典 |
| `face_check_app/fingerprint.py:rotate_and_crop_inscribed` | 旋轉查詢圖並裁出維持原比例的最大內接矩形 | RGB 影像、角度 → 轉正後無黑角影像 |
| `face_check_app/fingerprint.py:extract_video_vpdq` | 呼叫 `video_hash.py` 子行程取得逐幀 vPDQ，並補算固定邊框、中心 PDQ 與局部 ORB | 影片路徑、取樣間隔 → 影片指紋字典 |
| `face_check_app/video_hash.py:hash_video` | 以 PyAV 循序解碼影片並依 Meta vPDQ 規則計算每幀 PDQ | 影片路徑、`seconds_per_hash` → `{fps, duration, frames}` JSON |
| `face_check_app/photo_orb_features.py:extract_features` / `match_pair` | 抽取照片第二關 1,000 點 256-bit ORB 特徵，並以 Lowe 0.75＋RANSAC 單應性驗證（門檻 `>=24`） | RGB 影像 → `OrbFeatures`；兩組特徵 → `{matched, inliers, median_distance}` |
| `face_check_app/video_crop_features.py:pack_frame` / `match_frames` | 影片影格抽取 120 點 192-bit ORB 並與偏移裁切截圖做 RANSAC 仿射驗證 | RGB 影像 → 緊湊位元組；查詢點＋目標幀清單 → 命中影格產生器 |
| `face_check_app/fingerprint.py:match_suspicious_file` | 串接「第一關原方向 → 影片偏移裁切 → 小角度轉正 → 照片第二關 ORB」的總比對入口 | 可疑檔案路徑、已知指紋庫、參數 → 完整比對報告 |
| `face_check_app/fingerprint_self_test.py:run_self_test` | 對使用者指定原檔產生 20 種照片／4 種影片變形並以同一套引擎驗證命中率 | 原檔、可選無關對照、輸出目錄 → 自我測試報告與變形檔 |

### 2.7 怎麼驗證的

- **建立效能**：依 [face_check_app/README.md](face_check_app/README.md#L17)，以 Apple M3、每 0.25 秒取樣建立約 4 分鐘 720p 影片的 vPDQ 指紋約需 **19 秒**。
- **與 pHash 64-bit 的對照教訓**：依 [docs/privacy_architecture.md](docs/privacy_architecture.md#L138)，早期 Jetson 測試中 64-bit pHash 雖可命中壓縮與降解析度，但**裁切與水平翻轉全數失敗**；這也是主程式改採 Meta PDQ（256-bit）＋多區塊＋8 方向＋小角度轉正＋ORB 第二關的直接原因。
- **第二關門檻收緊依據**：依 `face_check_app/photo_orb_features.py` 原始碼註解，強化版 ORB 第二關演算法與 `scripts/orb2_validation/run_phase1_validation.py` 一致，並將門檻由階段一的 `22` 收緊至 **`>= 24`** 處幾何一致對齊點以留出安全餘量。
- **自動化單元測試**：涵蓋 `face_check_app/test_fingerprint_video.py`、`test_fingerprint_rotation.py`、`test_fingerprint_orb2.py`、`test_fingerprint_self_test.py`、`test_fingerprint_self_test_fixes.py`。
- **樣本與紀錄說明**：大規模耐受度、小角度旋轉與 ORB 第二關複驗腳本位於 `scripts/hash_eval/`、`scripts/rotate_eval/`、`scripts/sscd_eval/`、`scripts/orb2_validation/`；其產出的詳細實測報告存於未入版本庫的本機 `results/` 目錄（依隱私與版本庫規範未追蹤，故本 README 不另行引用未追蹤檔案中的細項數字）。

---

## 3. 第三部分：寫信（離線申訴包與下架追蹤簿）

### 3.1 這部分在做什麼（白話）

找到疑似外流影片或比對到指紋之後，被害人最常卡關的是「要寫信給誰、援引哪一條法律、送出後怎麼追蹤 48 小時或 24 小時有沒有下架、對方換一個網址重傳怎麼辦」。這部分完全在本機運作，**不呼叫外部 LLM、不自動對外寄信**：

1. **離線申訴包**：將前兩部分的純文字線索（不含任何影像、縮圖、人臉向量或局部 ORB 特徵）加上使用者手動填入的涉案網址，一鍵打包成四份中英文制式法定申訴草稿與離線說明頁 ZIP，讓被害人核對後直接複製貼上到官方表單或寄給平台。
2. **加密下架追蹤簿**：以使用者自設密碼（至少 12 字元）加密保存於本機，逐一記錄每個涉案網址的通報對象、收到時間、搜尋引擎去索引／來源限制瀏覽／來源下架狀態、法定逾期倒數與逾期追加草稿，並可直接用已通報的指紋核對新出現的檔案是否為「同一素材重新上傳」。

### 3.2 完整流程

```mermaid
flowchart TD
    In["手動填入：涉案網址、網站名稱、發現時間、案件類型（成人/深偽/疑似兒少）"] --> DNS{"是否啟用本機 DNS 查詢？"}
    DNS -- "是（不連線涉案網站）" --> Lookup["系統 getaddrinfo + dig 查 CNAME/NS，對照離線 Cloudflare/Fastly 網段"]
    DNS -- "否（完全離線）" --> Pack
    Lookup --> Pack["組合安全線索摘要（僅含純文字分數段 + PDQ/vPDQ 雜湊，阻擋一切影像/向量/ORB）"]
    P1["第一部分命中摘要（可選）"] --> Pack
    P2["第二部分指紋與命中摘要（可選）"] --> Pack
    Pack --> OutZip["匯出離線申訴包 ZIP：index.html + complaint_pack.json + 4 份中英草稿 + PRIVACY_CHECKLIST.txt"]
    Pack -- "或一鍵加入" --> Tracker["加密下架追蹤簿（tracker.enc：Scrypt + Fernet）"]
    OutZip -- "或日後匯入 ZIP/JSON" --> Tracker
    Tracker --> Status["狀態追蹤：待通報 / 已通報 / 去索引 / 限制瀏覽 / 已下架 / 被拒 / 無回應"]
    Tracker --> Timer["法定時效計算：美國 TAKE IT DOWN 48h / 台灣兒少第 8 條 24h，逾期自動產生追加通知草稿"]
    Tracker --> Reup["重新上傳比對：複用第二部分指紋引擎核對新檔 -> 關聯原案件"]
```

### 3.3 演算法與機制逐步推進

1. **網址正規化與純本機 DNS／CDN 辨識（`complaint_pack.py:parse_urls`、`lookup_domain_dns_cdn`）**
   - 清理使用者輸入的涉案網址（最多 30 筆），不對目標網站發起任何 HTTP 連線。
   - 若使用者手動勾選執行本機 DNS 查詢，僅透過作業系統 `socket.getaddrinfo` 取得公開 IP（自動排除私有／迴路 IP），並以本機 `dig` 指令（若系統有安裝；Windows 預設無 `dig`）查詢 `CNAME` 與 `NS` 紀錄。
   - 將結果與程式內建的離線靜態 CIDR 網段（Cloudflare 官方 IPv4/IPv6、Fastly）及常見 CDN 網域尾碼（Cloudflare、Fastly、CloudFront、Akamai、Google Cloud CDN、BunnyCDN）比對。
   - **誠實邊界**：若偵測到 Cloudflare，明確提示 Cloudflare 屬反向代理而非源站主機商，不存在合法且可靠的「自動穿透」技術，引導改用官方 Abuse 表單（`https://abuse.cloudflare.com/`）。

2. **嚴格去識別與防洩漏檢查（`complaint_pack.py:extract_safe_face_match_summary`、`extract_safe_fp_match_summary`、`_contains_local_features`）**
   - 只擷取純文字與數值欄位（命中起訖秒數、最高／中位相似度、PDQ／vPDQ 雜湊與漢明距離）。
   - 打包 ZIP 前會遞迴掃描整個資料結構（`_contains_local_features`），一旦偵測到任何 `local_features`（ORB 描述子與座標）即直接中斷拒絕匯出。
   - 檔名預設隱藏，ZIP 內隨附 `PRIVACY_CHECKLIST.txt` 提醒送出前核對項目。

3. **四份已查證法規之中英文制式草稿（`complaint_pack.py:generate_templates`）**
   - 全部醒目標示「草稿，送出前請確認」，法規依據查證自全國法規資料庫與美國聯邦公報（詳見 [docs/privacy_architecture.md](docs/privacy_architecture.md) 第六、七章）：
     1. **`01_tw_mohw_siarc_zh_en.txt`（衛福部性影像處理中心）**：援引《刑法》第 319-1 至 319-4 條、《性侵害犯罪防治法》第 7 條第 2 項、第 13 條（限制瀏覽／移除與保留紀錄 180 日）與第 46 條（罰鍰 6–60 萬元與限制接取），並明示須透過主管機關／iWIN／警方通知始具法定強制效力。
     2. **`02_tw_iwin_zh_en.txt`（iWIN 網路內容防護機構）**：依《兒少權法》第 46 條與《兒少性剝削防制條例》第 8 條（24 小時內限制瀏覽或移除、保留資料 180 日），依第 8 條第 5 項列出法定必要欄位。
     3. **`03_us_take_it_down_en_zh.txt`（美國 TAKE IT DOWN Act）**：援引 2025 年 5 月 19 日施行之美國聯邦 **Public Law 119-12**（涵蓋平台接獲有效通知後 **48 小時內**移除真實或 AI 深偽非自願性影像與相同副本），並說明為何不以僅適用著作權人的 DMCA（17 U.S.C. § 512）作為偷拍與換臉案主力。
     4. **`04_stopncii_and_takeitdown_guide_zh_en.txt`（StopNCII／NCMEC Take It Down 指引）**：說明成人（18+）使用 StopNCII.org 與未滿 18 歲分流至 NCMEC Take It Down 的操作方式，並誠實註明 StopNCII 公開入口不支援匯入外部 JSON/CSV（須於其網頁直接選取原檔）。

4. **加密下架追蹤簿（`tracker.py:TrackerStore`、`tracker_api.py`）**
   - **金鑰衍生與對稱加密**：
     - 密碼最短 **`12` 字元**（`PASSWORD_MIN = 12`），搭配 `os.urandom(16)` 產生的 16 位元組隨機鹽值（Salt）。
     - 使用 **Scrypt**（抗暴力破解與抗硬體加速的記憶體困難型金鑰衍生函式，參數 $N = 2^{17} = 131{,}072$、$r = 8$、$p = 1$、輸出 `32 bytes`）衍生金鑰。
     - 以 **Fernet**（AES-128-CBC 加密＋HMAC-SHA256 完整性驗證）加密整個 JSON 簿冊，加上固定標頭 `face-check-tracker/1\n` 與鹽值後，透過暫存檔＋`os.fsync`＋`os.replace` 原子寫入 `tracker.enc`（並以 `fcntl` / `msvcrt` 檔案鎖避免並行寫入損毀）。
     - 忘記密碼無法復原；工作階段 Token 閒置 **`15 分鐘`**（`SESSION_SECONDS = 900`）自動過期鎖定，也可手動一鍵鎖定。
   - **案件狀態與法定時效追蹤（`tracker.py:deadlines`、`overdue_draft`）**：
     - 每個正規化網址一筆案件，分開記錄「搜尋引擎已移除索引（`deindexed_at`）」、「來源已限制瀏覽（`restricted_at`）」、「來源已下架（`removed_at`）」與完整歷史時間戳記（去索引後仍可持續追蹤原站）。
     - **TAKE IT DOWN Act 48 小時提醒**：以平台收到通知時間起算（若僅填送出時間則標記「估算」），未標記來源下架即於逾期時啟用追加通知草稿。
     - **台灣兒少條例第 8 條 24 小時提醒**：案件為疑似兒少且已填入業者收到主管機關正式通知時間起算，來源限制瀏覽或下架即結束提醒。
   - **重新上傳比對（與第二部分共用，`tracker.py:match_reupload`）**：
     - 針對「已有通報紀錄且含關聯指紋」的案件，呼叫第二部分的 `fingerprint.py:match_suspicious_file` 比對新取得的可疑照片／影片；命中時可填入新網址並以 `related_case_id` 連結至原案件。
     - 註：照片第二關 ORB 特徵絕不寫入追蹤簿；影片偏移裁切局部特徵僅保存在加密的 `tracker.enc` 中，匯出明文 JSON（`export_tracker_json`）時會自動剝除。

### 3.4 用到的模型

- **本部分不使用任何深度學習模型或 LLM**（刻意以本機查證過之制式法條範本取代雲端 LLM，確保零資料外洩與零法條幻覺）。
- 「重新上傳比對」功能直接複用第二部分的 PDQ／vPDQ 指紋引擎（與第二部分共用）。

### 3.5 用到的套件／函式庫

| 套件 | 代表什麼技術 | 在第三部分做什麼 |
|---|---|---|
| `cryptography` | Python 現代密碼學函式庫（OpenSSL 封裝） | `Scrypt` 金鑰衍生（$N=2^{17}, r=8, p=1$）與 `Fernet`（AES-128-CBC＋HMAC-SHA256）加密下架追蹤簿 |
| `tzdata`（Windows） | IANA 時區資料庫 | 讓 Windows 上的 Python `zoneinfo.ZoneInfo("Asia/Taipei")` 能正確顯示台灣時間 |
| Python 標準庫（`socket`, `ipaddress`, `subprocess`, `zipfile`, `html`, `json`, `zoneinfo`） | 系統網路解析、壓縮與序列化 | 本機 DNS 解析、離線 CIDR 網段比對、呼叫系統 `dig`、記憶體中組裝申訴包 ZIP 與離線 HTML 時間線 |
| `fastapi` / `pydantic`（與其他部分共用） | Web API 與輸入驗證 | 提供 `/api/complaint/*` 與 `/api/tracker/*` 路由，驗證欄位長度與阻擋 `data:image/` 附件貼入 |

### 3.6 關鍵函式對照

| 檔案:函式 | 它負責什麼 | 輸入 → 輸出 |
|---|---|---|
| `face_check_app/complaint_pack.py:parse_urls` | 清理涉案網址並解析公開網域名稱（不連線） | 網址文字或清單 → 結構化網址清單（上限 30 筆） |
| `face_check_app/complaint_pack.py:lookup_domain_dns_cdn` | 以系統 DNS＋`dig` 查詢並對照離線 CDN 網段／尾碼（不穿透） | 網域名稱 → DNS/CDN 辨識結果與官方 Abuse 指引 |
| `face_check_app/complaint_pack.py:generate_templates` | 產生四份中英文制式法律申訴草稿與操作指引 | 案件資訊、安全摘要、DNS 結果 → 4 份範本字典清單 |
| `face_check_app/complaint_pack.py:build_complaint_pack_data` | 彙整所有純文字線索、法規範本與隱私檢核清單 | 案件欄位、比對結果、指紋庫 → 申訴包結構字典 |
| `face_check_app/complaint_pack.py:build_complaint_pack_zip_bytes` | 檢查絕無 `local_features` 後，在記憶體產出離線申訴包 ZIP | 申訴包字典 → ZIP 位元組 |
| `face_check_app/tracker.py:TrackerStore` | 管理加密檔 `tracker.enc` 的初始化、解鎖、Scrypt/Fernet 加解密與檔案鎖原子交易 | 密碼／Fernet 金鑰 → 交易上下文 |
| `face_check_app/tracker.py:new_case` / `add_report` / `set_status` | 新增涉案網址案件、登錄通報與收件時間、更新下架狀態與歷史紀錄 | 簿冊／案件、欄位 → 更新後案件 |
| `face_check_app/tracker.py:deadlines` / `overdue_draft` | 計算 48h（TAKE IT DOWN）／24h（台灣兒少）期限並於逾期產生追加草稿 | 案件、通報 ID → 期限清單／逾期追加通知文字 |
| `face_check_app/tracker.py:import_complaint` | 從申訴包 ZIP／JSON 或目前本機指紋匯入案件與去識別化指紋 | 簿冊、申訴包、可選本機指紋 → 匯入計數 |
| `face_check_app/tracker.py:match_reupload` | 複用第二部分 `match_suspicious_file` 比對新檔是否命中已通報案件 | 簿冊、可疑檔案路徑 → 命中案件清單 |
| `face_check_app/tracker_api.py:create_tracker_router` | 建立 `/api/tracker/*` 路由與 15 分鐘閒置鎖定工作階段管理 | `TrackerStore`、應用狀態 → FastAPI `APIRouter` |

### 3.7 怎麼驗證的

- **法規與平台政策一級查證**：四份草稿所引用的《刑法》第 319-1 至 319-4 條、《性侵害犯罪防治法》第 7／13／46 條、《兒少性剝削防制條例》第 8／39 條、美國《TAKE IT DOWN Act》（Public Law 119-12）、Cloudflare 官方濫用處理文件與 StopNCII／NCMEC 規則，皆已逐一開啟官方來源查證並記錄於 [docs/privacy_architecture.md](docs/privacy_architecture.md) 第六、七章。
- **自動化單元測試**：`face_check_app/test_tracker.py` 驗證 Scrypt＋Fernet 加密讀寫、錯誤密碼拒絕、工作階段鎖定、網址正規化、48h／24h 法定倒數、逾期草稿、申訴包匯入、防注入檢查、重新上傳指紋比對與明文匯出剝除局部特徵。

---

## 4. 三部分共用的元件與基礎設施

以下模組由第一、二、三部分共用：

1. **本機 Web 伺服器與安全邊界（`face_check_app/server.py`）**
   - 使用 **FastAPI**＋**Uvicorn**（單純本機 HTTP 服務），嚴格綁定 `127.0.0.1`（預設埠 `8765`，被佔用時自動向後順延搜尋 35 個埠）。
   - 掛載 `TrustedHostMiddleware`，僅接受 `127.0.0.1` 與 `localhost`，防範 DNS Rebinding 攻擊。
   - 使用 `python-multipart` 接收瀏覽器本機表單檔案上傳，並透過 `atexit` 與 `SIGINT`/`SIGTERM` 訊號處理器確保關閉程式時自動清除系統暫存區。
2. **本機前端操作介面（`face_check_app/static/`）**
   - 由 `index.html`、`fingerprint.js`、`complaint.js`、`tracker.js` 組成，採純原生 HTML/CSS/JavaScript，**零外部 CDN、零追蹤碼、免前端編譯工具**。
   - 依循 [docs/ui_mockups/D_supportive.svg](docs/ui_mockups/D_supportive.svg) 的「溫和支持款」設計：影片畫面預設隱藏、所有命中縮圖與自我測試預覽圖預設模糊（點一下才切換清晰），降低被害人檢視時的二次創傷。
3. **影像讀寫與預覽轉檔（`engine.py`、`fingerprint.py`、`preview_video.py`）**
   - **跨平台 HEIC 支援**：第一、二部分共用 `fingerprint.py:_looks_like_heif`（檢查 `ftyp` 檔案標頭）與 `convert_heif_to_jpeg`（macOS 呼叫內建 `sips`，Windows／Linux 使用 `pillow-heif`），轉出之暫存 JPEG 讀入記憶體後立即刪除。
   - **H.264 瀏覽器預覽檔（`preview_video.py:PreviewTask`）**：4K／HEVC 原檔在瀏覽器拖曳時間軸常卡頓，上傳後背景呼叫 `ffmpeg` 轉一份長邊 `1280px`、關鍵影格密集（`-g 15`）的 H.264 預覽檔（Mac 優先用 `h264_videotoolbox` 硬體編碼）供播放；分析與匯出一律使用原檔，預覽檔隨暫存資料夾一併刪除。
4. **資料儲存與權限分級**
   - **系統暫存資料夾（權限 `0700`）**：存放待測影片、預覽檔、參考照上傳副本與命中縮圖；更換影片、按「清除暫存」或關閉程式時立即刪除。
   - **人臉片段排除／確認紀錄（SQLite，權限 `0600`）**：位於應用程式資料目錄，僅存影片 SHA-256、參考照 SHA-256 與片段起訖秒數（`face_exclusions.py`）。
   - **加密下架追蹤簿（`tracker.enc`）**：位於 `~/Library/Application Support/Face Check App/tracker.enc`（Mac）或 `%APPDATA%\Face Check App\tracker.enc`（Windows）。
   - **自我測試永久紀錄**：位於 `~/性影像追蹤_自我測試紀錄/`（權限 `0700`／檔案 `0600`），刻意避開 Desktop／Documents／iCloud Drive 同步目錄，僅在使用者於介面確認刪除時移除。
5. **一鍵安裝、校驗與啟動（`安裝並啟動.command`、`mac/install_and_start.sh`、`windows/install_and_start.bat`、`face_check_app/launch.py`）**
   - 自動建立獨立虛擬環境 `face_check_app/.venv`（以 `--only-binary` 安裝預編檔，不需編譯器）。
   - `launch.py` 首次啟動時自動下載 FFmpeg（若本機無可用版本）與 InsightFace `buffalo_l.zip`（約 275 MB），並逐一核對 **SHA-256 雜湊值**確保完整性。
   - `changelog.py` 讀取 `face_check_app/CHANGELOG.md` 顯示目前版本與更新紀錄。

---

## 5. 模型、資料集、訓練：總表

> **核心聲明**：本專案**沒有自行訓練或微調任何深度學習模型**。所有深度模型皆直接離線載入原作者公開發布的預訓練權重；所有傳統演算法（PDQ、vPDQ、ORB）無須訓練。下表嚴格區分「原作者訓練資料集」與「本專案用於評估／校準門檻的資料集」。

### 5.1 模型與演算法總表

| 名稱 | 所屬部分 | 技術類型 | 原作者訓練資料集 | 本專案是否微調 | 產品狀態 | 授權 |
|---|---|---|---|---|---|---|
| **SCRFD (`det_10g.onnx`)** | 第一部分 | 單階段人臉偵測＋5 點關鍵點（ONNX） | WIDER FACE | 否 | **正式啟用** | 非商業研究（InsightFace） |
| **ArcFace (`w600k_r50.onnx`)** | 第一部分 | ResNet-50 深度人臉辨識（512 維，ONNX） | WebFace600K | 否 | **正式啟用** | 非商業研究（InsightFace） |
| **PDQ / vPDQ** | 第二部分（＋第三部分重傳比對） | 256-bit DCT 感知雜湊（非神經網路） | 無（無須訓練） | 不適用 | **正式啟用** | BSD-3-Clause / MIT |
| **ORB（強化版／影片版）** | 第二部分 | FAST 角點＋rBRIEF 二值描述子＋RANSAC（非神經網路） | 無（無須訓練） | 不適用 | **正式啟用** | Apache-2.0（OpenCV） |
| **AdaFace IR-101** | 第一部分研究 | 品質自適應人臉辨識 | WebFace12M | 否 | **僅實驗，未啟用** | MIT |
| **SSCD** | 第二部分研究 | 自監督副本偵測 CNN | DISC21 | 否 | **僅實驗，未啟用** | MIT |
| **DINOv2 ViT-S/14** | 第二部分研究 | 自監督 Vision Transformer | LVD-142M | 否 | **僅實驗，未啟用** | Apache-2.0 |
| **ResNet18** | 早期 Demo／Jetson | 卷積神經網路池化特徵 | ImageNet-1K | 否 | **僅早期 Demo，未進主程式** | BSD-3-Clause |

### 5.2 本專案「測試與門檻校準用」資料集總表（非訓練用）

| 資料集 | 來源與性質 | 在本專案的用途 | 規模／使用範圍（已追蹤文件記載） | 授權與使用限制 |
|---|---|---|---|---|
| **FairFace** | 公開多族裔人臉屬性資料集（Kärkkäinen & Joo, WACV 2021） | 校準亞洲臉 FAR 門檻（0.26）；照片指紋／ORB2 異圖誤報評估 | 東亞＋東南亞 35,124 張臉用於亞洲臉 FAR 評估；另篩選 20+ 歲候選 18,767 筆（[docs/datasets.md](docs/datasets.md)） | CC BY 4.0（一般人像，無性內容標註） |
| **DFDC**（Deepfake Detection Challenge） | Meta 公開換臉偵測影片資料集（歐美演員為主） | 跨架構換臉目標片、非本人軌跡誤報測試、低畫質前處理 BF1 評估 | 低畫質評估抽取 24 支影片（16 REAL + 8 FAKE，[scripts/lowres_eval/README.md](scripts/lowres_eval/README.md)）；換臉評估另用 `part_00` REAL/FAKE | DFDC 官方研究條款（限研究，不可再散布影片） |
| **LFW**（Labeled Faces in the Wild） | 公開歐美名人臉部資料集 | 作為西方臉對照基準與低畫質評估之 100 個非本人替身樣板 | 100 個負樣本樣板 × 24 支影片 = 2,400 次比對（[scripts/lowres_eval/README.md](scripts/lowres_eval/README.md)） | 研究用途 |
| **Big Buck Bunny / Sintel Trailer** | Blender Foundation 公開動畫影片 | 早期 Jetson 副本比對工程測試與 216 組參數掃描 | 3 個 30 秒參考片段＋6 至 55 個合成修改查詢（[docs/datasets.md](docs/datasets.md)、[docs/parameter-sweep.md](docs/parameter-sweep.md)） | CC BY 3.0 |
| **VCSL**（中繼資料） | 公開片段級影片副本基準（CVPR 2022） | 僅下載固定 commit 標註清單供未來正式研究對照（未下載原片） | 41,798 列驗證對中繼資料（[docs/datasets.md](docs/datasets.md)） | 程式 MIT（原片另依外部來源） |

---

## 6. 限制、授權與參考文獻

### 6.1 已知限制與邊界

1. **不主動全網搜尋**：使用者必須先取得待確認的可疑照片或影片檔案到本機，工具才會比對。這是為了避免爬蟲誤下載兒少性影像觸犯重罪，以及避免在伺服器留存私密影像的刻意取捨。
2. **極低畫質與小臉瓶頸**：在 360p＋H.264 CRF 35 且臉寬僅 14–19 px 的極端遠景下，即使開啟低畫質加強（BF1）把找臉率拉到 95.2%，ArcFace 特徵仍因資訊損失而無法達標；跨架構換臉（`blendswap_256`）在 360p 下亦有 52.8% 上限。
3. **低畫質加強尚未開放介面開關**：`lowres_enhance` 目前僅存在 `engine.py` 函式參數中（預設 `False`），且僅在 24 支歐美臉 DFDC 影片與 LFW 負樣本上驗證，尚未於亞洲臉大規模影片庫完成誤報複驗。
4. **平台與工具差異**：Windows 版目前僅以 CPU 執行人臉推論（較 Apple Silicon Mac 慢），且因缺少系統 `dig` 指令，申訴包的 CNAME／NS 紀錄查詢不如 macOS 完整；Intel Mac 雖備有安裝步驟但尚未實機驗證。
5. **StopNCII 介面不相容外部匯入**：StopNCII.org 目前公開流程不接受匯入本工具的 JSON／CSV，須在 StopNCII 網頁直接選取原始檔案產生雜湊。
6. **輔助性質聲明**：相似度分數與指紋距離皆非法律機率或獨立證據，任何命中結果皆須經人工確認；報告中的人臉馬賽克可能漏掉側臉、小臉或被遮擋的臉，且不會遮蔽身體、文字與背景，分享前請務必自行檢查。

### 6.2 授權摘要

- **人臉模型（`buffalo_l`：SCRFD `det_10g`＋ArcFace `w600k_r50`）**：**僅授權非商業研究用途**，嚴禁直接部署為商業收費服務（啟動腳本 `launch.py` 與 [安裝說明.md](安裝說明.md) 皆明示此限制）。
- **主要開源套件授權**：FastAPI / Uvicorn / `pdqhash`（MIT）、Meta C++ PDQ / PyAV / NumPy / SciPy（BSD-3-Clause）、OpenCV / `cryptography`（Apache-2.0 / BSD 雙授權）、Pillow（MIT-CMU）。

### 6.3 參考文獻（皆經一級來源查證）

**人臉偵測、辨識與反演安全**
1. J. Deng, J. Guo, N. Xue, S. Zafeiriou (2019). *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*. CVPR 2019. [arXiv:1801.07698](https://arxiv.org/abs/1801.07698)
2. J. Guo, J. Deng, A. Lattas, S. Zafeiriou (2021). *Sample and Computation Redistribution for Efficient Face Detection* (SCRFD). [arXiv:2105.04714](https://arxiv.org/abs/2105.04714)
3. M. Kim, A. K. Jain, X. Liu (2022). *AdaFace: Quality Adaptive Margin for Face Recognition*. CVPR 2022. [arXiv:2204.00964](https://arxiv.org/abs/2204.00964)
4. K. Shiohara, X. Yang, T. Taketomi (2023). *BlendFace: Re-designing Identity Encoders for Face-Swapping*. ICCV 2023. [arXiv:2307.10854](https://arxiv.org/abs/2307.10854)
5. G. Mai et al. (2019). *On the Reconstruction of Face Images from Deep Face Templates* (NbNet). IEEE TPAMI. [arXiv:1703.00832](https://arxiv.org/abs/1703.00832)
6. F. P. Papantoniou et al. (2024). *Arc2Face: A Foundation Model for ID-Consistent Human Faces*. [arXiv:2403.11641](https://arxiv.org/abs/2403.11641)
7. H. Otroshi Shahreza, A. George, S. Marcel (2024). *Face Reconstruction from Face Embeddings using Adapter to a Face Foundation Model*. [arXiv:2411.03960](https://arxiv.org/abs/2411.03960)

**感知雜湊、局部特徵與基準資料集**
8. Meta ThreatExchange. *PDQ / vPDQ Hashing & Reference Implementation*（`PDQ_CONFIDENT_MATCH_THRESHOLD = 31`, `QUALITY_THRESHOLD = 50`）：[GitHub Repo](https://github.com/meta/ThreatExchange) · [hashing.pdf](https://github.com/meta/ThreatExchange/blob/main/hashing/hashing.pdf)
9. E. Rublee, V. Rabaud, K. Konolige, G. Bradski (2011). *ORB: An efficient alternative to SIFT or SURF*. ICCV 2011.
10. K. Kärkkäinen, J. Joo (2021). *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age*. WACV 2021.
11. L. Struppek et al. (2022). *Learning to Break Deep Perceptual Hashing: The Use Case NeuralHash*. ACM FAccT 2022. [arXiv:2111.06628](https://arxiv.org/abs/2111.06628)

**隱私計算與法規依據**
12. J. Fan, F. Vercauteren (2012). *Somewhat Practical Fully Homomorphic Encryption* (BFV). [ePrint 2012/144](https://eprint.iacr.org/2012/144)
13. V. N. Boddeti (2018). *Secure Face Matching Using Fully Homomorphic Encryption*. IEEE BTAS 2018. [arXiv:1805.00577](https://arxiv.org/abs/1805.00577)
14. 中華民國《刑法》第 319 條之 1 至第 319 條之 4、《性侵害犯罪防治法》第 7、13、46 條、《兒童及少年性剝削防制條例》第 8、39 條（全國法規資料庫，完整連結見 [docs/privacy_architecture.md](docs/privacy_architecture.md#L507-L517)）。
15. 美國聯邦《TAKE IT DOWN Act》（Public Law 119-12，2025 年 5 月 19 日施行）與 [FTC 平台指引](https://www.ftc.gov/business-guidance/resources/complying-take-it-down-act)。

---

## 7. 老師可能會問的問題與簡答

1. **Q：為什麼不能只把 512 維的 ArcFace 特徵向量上傳到雲端比對？反正沒傳照片啊？**
   **A**：近代 Template Inversion 攻擊（如 NbNet、Vec2Face、Arc2Face 及黑箱 Adapter 重建）已證實，只要拿到明文 512 維 ArcFace 向量，就能透過擴散模型反推出高度逼真、且能跨系統通過辨識的真實人臉。因此「上傳明文特徵」在隱私上幾乎等同「上傳照片」，本專案才堅持全本機運算。

2. **Q：為什麼人臉比對的門檻定在 `0.26`，而不是用常見的 LFW 門檻？**
   **A**：LFW 以歐美臉為主。我們在 FairFace 東亞＋東南亞 35,124 張臉上實測發現，若直接套用 LFW 的 0.171 門檻，亞洲臉誤報率（FAR）會暴增 23 倍至 2.30%（東亞男性達 4.59%）；改依亞洲臉 `FAR = 0.1%` 校準後門檻為 `0.259`，因此產品採用 `0.26`。

3. **Q：為什麼要做「整段軌跡投票（$X \times \text{frac}_{k01}$）」，不直接逐幀看分數或取整段中位數？**
   **A**：跨架構換臉片（例如 `blendswap_256`）在壓縮到 360p 後，同一條臉部軌跡只有部分正面清楚影格相似度能過門檻，若要求中位數達標，認出率會掉到 8.3%；改為「先用純空間位置串接臉部軌跡（至少 3 幀），只要軌跡內 $\ge 10\%$ 影格超過 `0.26` 就命中」，不必換或加第二個模型就能把 360p 認出率拉到 52.8%，且 DFDC 非本人軌跡誤報維持 0%。

4. **Q：為什麼不用深度學習模型（如 SSCD、DINOv2）做影像指紋，而選擇 PDQ＋ORB？**
   **A**：① PDQ 是 Meta ThreatExchange 與 StopNCII 採用的開源標準，256-bit 單向不可還原、計算極快且不需 GPU，也較不像深度感知雜湊（如 Apple NeuralHash）容易被梯度對抗樣本製造碰撞；② 針對 PDQ 怕大幅裁切、貼圖與翻拍的弱點，我們在 `scripts/sscd_eval/` 比較過 SSCD、DINOv2 與強化版 ORB 後，產品採用免 GPU、具嚴格 RANSAC 幾何一致性驗證（內點 $\ge 24$）的強化版 ORB 作為照片第二關，兼顧跨平台部署與零誤判安全邊界。

5. **Q：既然強化版 ORB 第二關很強，為什麼它的特徵不能放進申訴包或下架追蹤簿？**
   **A**：PDQ 只有 256 位元全域低頻正負號，無法反推畫面；但 ORB 保留了多達 1,000 個關鍵點的精確 $(x, y)$ 座標與局部梯度描述子，學界已知局部特徵點集合可能被反推出大致畫面輪廓。因此程式強制將照片 ORB 特徵鎖在本機記憶體，打包申訴包前甚至會遞迴檢查 `_contains_local_features` 防止誤帶出去。

6. **Q：影片指紋 `video_hash.py` 為什麼要另外開子行程用 PyAV，不直接用主程式的 OpenCV？**
   **A**：`av`（PyAV）與 `opencv-python` 的預編檔各自內附一份不同版本的 FFmpeg 原生動態函式庫，在同一個 Python 行程同時載入容易造成底層符號衝突或當機；開獨立子行程跑 PyAV 既能隔離 FFmpeg、免使用者額外安裝系統編譯器，在 macOS 上還能用 `sandbox-exec` 阻斷子行程網路權限。

7. **Q：為什麼第三部分「寫信」不接 LLM（例如 GPT／Gemini API）自動幫忙寫申訴信？**
   **A**：兩個原因：① 把涉案性影像網址、被害人案情與帳號傳給第三方雲端 LLM API，違反最小揭露與個資保護原則；② 申訴書屬於高度制式化的法定通知，LLM 容易產生法條編號或構成要件幻覺，反而削弱法律效力。改採本機已查證法條的雙語制式範本更安全可靠。

8. **Q：為什麼你們不做網路爬蟲主動去掃色情網站找片？**
   **A**：中小型非法網站無法在下載前判斷畫面人物是否未滿 18 歲；依台灣《兒少性剝削防制條例》第 39 條，民間開發者或個人無正當理由持有兒少性影像（包含快取與縮圖）即涉 3 年以下有期徒刑重罪。因此主動巡檢應由具法定授權的公部門或受託機構（如衛福部性影像處理中心）執行，本工具堅守「只處理使用者自己選取的本機檔案」。

9. **Q：低畫質加強（BF1）既然在測試中把小臉 480p 命中率提高 3 倍，為什麼預設關閉、介面也沒開關？**
   **A**：因為目前只在 24 支歐美臉 DFDC 影片與 LFW 負樣本上驗證過，尚未在亞洲臉大規模影片庫複驗是否會增加同族裔誤報；加上開啟後遇到無臉幀會觸發 1280 高解析補找、增加推論耗時，因此在補齊亞洲臉驗證前先保留為程式端可選參數（`lowres_enhance=False`），不貿然對一般使用者預設開啟。

10. **Q：未來如果要突破「必須先下載影片才能掃」的限制，做到「不交出長相也能請平台代搜新換臉片」，技術上可行嗎？**
    **A**：可行方向已在 [docs/privacy_architecture.md](docs/privacy_architecture.md) 分析：因為 ArcFace 餘弦相似度只是 512 維單位向量的**單層線性內積**（乘法深度僅 1），非常適合用**同態加密（BFV／CKKS）**搭配欄位打包（Column Packing）在平台端做「密文－明文內積」，再把加密分數傳回被害人裝置解密做軌跡投票，讓平台連「長相」與「哪支片命中」都看不到；但實務落地時必須額外搭配活體身分驗證與機構盲審機制，防止惡意人士加密他人照片來全網肉搜。
