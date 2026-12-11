# 資料集與第一輪工程樣本

## 現成研究基準：VCSL

- 論文：A Large-scale Comprehensive Dataset and Copy-overlap Aware Evaluation Protocol for Segment-level Video Copy Detection，CVPR 2022。
- 官方專案：https://github.com/alipay/VCSL
- 提供影片 URL 清單、複製區間標註、切分、預先抽取的特徵與時間對齊評估程式。
- 官方 README 記錄 9207 支影片，並提供後續新增標註；這不是本次已下載數量。
- 原始影片要從外部站點取得，有失效連結；程式 MIT 授權不等於原片授權。
- 適合正式研究的對照基準。尚未下載完整原片或特徵集，也未跑正式 VCSL 分數。
- 已下載固定 commit `29ce63909ce605a73335ce48d1e21f395b4b503c` 的官方中繼資料：41798 列驗證對、166146 個標註對鍵，並保留前 100 對摘錄。這些數量來自本次解析，並非本次已完成評估的案例數。
- 可以先評估預抽特徵上的對齊，但那不能驗證本專題 ResNet18 的抽特徵能力。

## 第一輪：Blender 公開影片衍生的工程測試集

以官方 CC BY 3.0 影片為素材，不稱為現成的副本辨識 benchmark。

| 素材 | 官方來源與授權 | 用途 |
| --- | --- | --- |
| Big Buck Bunny | https://peach.blender.org/about/ | 3 個 30 秒參考片段、5 個 8 秒修改查詢 |
| Sintel Trailer | https://durian.blender.org/sharing/ | 1 個 8 秒不相關查詢 |

署名：

- (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org
- (c) copyright Blender Foundation | durian.blender.org
- 授權連結：https://creativecommons.org/licenses/by/3.0/

`scripts/prepare_data.py` 從官方站點下載約 69 MB 壓縮原始素材，
擷取片段、移除音訊、重新編碼，製作強壓縮、低解析度、裁切與翻轉版本。
`data/manifest.json` 記錄來源、署名、授權頁、原始下載檔 SHA256、
修改參數與預期時間區間。SHA256 是本次下載的追溯紀錄，非作者公布的校驗碼。

同一影片的三個片段不算三個獨立來源。這些資料只供工程驗證；預設門檻尚未校準，
不得以這 6 個查詢估計泛化準確率。正式實驗仍需多個獨立來源，依來源分組切分驗證與測試集。

## NVIDIA / PyTorch 部署參考

- https://developer.nvidia.com/embedded/jetpack/downloads ：L4T 39.2.1 對應 JetPack 7.2.1，CUDA 13.2.2。
- https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html ：NVIDIA 版本表需依實際平台比對。
- https://pytorch.org/get-started/previous-versions/ ：PyTorch 官方 CUDA 13.2 安裝組合。
- https://download.pytorch.org/whl/cu132/torch/ ：已確認 CPython 3.12 / aarch64 wheel 存在。
- https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/SoftwarePackagesAndTheUpdateMechanism.html

安裝成功不等於 GPU 可用。`setup_gpu.sh` 必須通過實際 CUDA 矩陣乘法才回報成功。

## 照片版：亞洲人像資料候選（2026-11-24 查核）

沿用目前專案的「影像副本比對」用途：找出同一張照片經壓縮、裁切、翻轉、
浮水印等處理後的版本。以下是一般人像素材，沒有性內容標註。
可以用來建立照片副本訓練對、校準門檻與測試；不能據此宣稱已驗證私密影像上的效果。

### 優先使用：FairFace

- [作者專案](https://github.com/joojs/fairface)；[官方程式與資料下載入口](https://github.com/dchen236/FairFace)。
- [WACV 2021 論文](https://openaccess.thecvf.com/content/WACV2021/papers/Karkkainen_FairFace_Face_Attribute_Dataset_for_Balanced_Race_Gender_and_Age_WACV_2021_paper.pdf)報告整體資料集有 108,501 張照片、7 個族群類別，區分 East Asian、Southeast Asian、Indian 等。
  本次實際下載的官方 train / validation CSV 合計 **97,698 筆**；兩種數字的口徑不同，
  不把論文總量當作目前已取得的照片數，也不自行假設差額原因。
- 官方資料區標示 **CC BY 4.0**。使用時保留來源、作者、授權與修改紀錄。
  CSV 本身不提供逐張原始攝影者署名或被攝者同意紀錄；官方授權聲明不代表這些資訊已逐張核實。
- 官方提供兩種對齊裁切版本：[padding 0.25](https://drive.google.com/file/d/1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86/view)、[padding 1.25](https://drive.google.com/file/d/1g7qNOZz9wC7OfOhcPqH1EZ5bk1UFGmlL/view)。
  建議先選 1.25 保留較多周邊內容；它仍是人臉裁切圖，不能取代完整生活照或全身照測試。
  兩種 padding 是同一批素材的不同裁切，不應當作兩批獨立樣本。

本次依資料集既有標註，篩選 East Asian / Southeast Asian 與 20 歲以上年齡組：

| 官方切分 | 全部標註筆數 | 東亞／東南亞（全年齡） | 東亞／東南亞且年齡組 20+ |
| --- | ---: | ---: | ---: |
| train | 86,744 | 23,082 | 16,637 |
| validation | 10,954 | 2,965 | 2,130 |
| 合計 | 97,698 | 26,047 | **18,767** |

20+ 候選包含東亞 10,103 筆、東南亞 8,664 筆。這只是標註篩選，年齡不是已驗證的實歲，
族群標註也不是國籍；不能把這些資料稱作台灣人資料集。
未納入 `0-2`、`3-9`、`10-19`，因為最後一組也包含未成年人。
Indian 可另行納入南亞覆蓋，目前候選清單先聚焦東亞與東南亞。

已儲存至 `data/photo_copy/fairface/metadata/`：

- `fairface_label_train.csv`、`fairface_label_val.csv`：官方原始標註。
- `east_southeast_age20plus_candidates.jsonl`：18,767 筆候選的相對路徑、原切分與原始篩選標註。
- `summary.json`：來源 URL、下載檔 SHA256、統計與限制。

**目前僅取得標註與候選清單，尚未下載照片、檢查影像或進行訓練。**
官方標註下載：[train](https://drive.google.com/file/d/1i1L3Yqwaio7YSOCj7ftgk8ZZchPG7dmH/view)、[validation](https://drive.google.com/file/d/1wOdja-ezstMEp81tX1a-EYkFebev4h7D/view)。

### 其他候選與取得限制

| 資料集 | 亞洲人素材與規模 | 官方使用條件／取得方式 | 本專案適合程度 |
| --- | --- | --- | --- |
| [SCUT-FBP5500](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) | 總計 5,500 張正面人像，其中 2,000 張亞洲女性、2,000 張亞洲男性；官方壓縮檔約 172 MB | 官方限制非商業研究；README 提供 Google Drive 與百度下載。多數圖像來自網路，不能假設每張都有被攝者同意證明 | 可作小規模非商業研究補充；原始任務是顏值預測，此處只取影像，不使用顏值分數當副本標籤 |
| [Chicago Face Database](https://www.chicagofaces.org/) | 主集 597 人包含自我認同為 Asian 的模特；另有 142 人的 CFD-INDIA。597 不是亞洲人數 | [下載頁與條款](https://www.chicagofaces.org/download/)要求填寫研究資訊；限非商業科學研究，禁止第三方再散布及辨識／聯繫被攝者 | 條款符合的本機照片副本研究可列為候選；若用途涉及人物身分辨識則排除。影像以棚拍為主，情境較單一 |
| [K-FACE／韓國人臉影像](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=83) | 官方描述 1,000 人、多角度／光照／遮擋；建置量 2,860 萬張是歷史建置規模 | 現行頁面標示僅韓國籍可申請，並因個資同意書更新只開放部分資料；實際可取得數量與條款需依核准內容確認 | 暫不列入可直接取得的第一輪訓練資料，不能把歷史總量當作目前完整公開下載量 |

### 照片副本訓練與評估的資料安排

1. 先下載選定的 FairFace 影像版本，核對候選路徑、影像可讀性及重複樣本，記錄原檔 SHA256。
2. 保留官方 validation 作最終評估候選；從官方 train 再分出訓練與門檻校準部分。
   必須先依原圖／近重複來源分組切分，才產生增強，避免同一來源的修改版跨越切分。
   官方 CSV 沒有人物 ID 或完整原照片來源分組，不能宣稱人物互斥；下載後仍須跨切分去重。
3. 正對是同一原圖與其 JPEG 壓縮、縮圖、裁切、翻轉、浮水印等版本。
   負對是不同原圖；其中應有同一人不同拍攝的難負例，避免把人物相似當成照片被複製。
   FairFace 沒有直接提供副本對標註，這些對需要另外建構與抽查。
4. 先量測 pHash 與既有預訓練特徵的基線，再決定是否微調副本比對模型。
   FairFace 官方預訓練模型的任務是人口屬性預測，不能直接當作照片副本模型。
5. 評估回報查詢命中 Recall@K、設定門檻下的 precision / recall、無匹配誤報率，以及各修改類型的表現；
   測試集不可參與門檻選擇。一般人臉裁切圖的結果，需再以授權完整照片驗證情境差異。
