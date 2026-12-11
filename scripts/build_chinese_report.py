#!/usr/bin/env python3
"""Build the Chinese report from saved experimental evidence; no new inference."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"


def read_csv(name):
    with (ROOT / "results/sweep" / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


CONFIGS = read_csv("configurations.csv")
CATEGORIES = read_csv("by_category.csv")
META = json.loads((ROOT / "results/sweep/metadata.json").read_text())


def select(rows, method, threshold, interval=1, minimum=3):
    return next(r for r in rows if r["method"] == method and float(r["threshold"]) == threshold
                and float(r["interval_seconds"]) == interval and int(r["min_samples"]) == minimum)


def main():
    OUT.mkdir(exist_ok=True)
    assets = OUT / "assets"
    assets.mkdir(exist_ok=True)
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="250" viewBox="0 0 1100 250">
<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#36556b"/></marker></defs>
<rect width="1100" height="250" fill="white"/>
<g font-family="sans-serif" text-anchor="middle" fill="#182b3b">'''
    boxes = [(["影片輸入", "參考庫／待比對影片"], 20),
             (["固定間隔抽幀", "OpenCV 解碼、RGB"], 240),
             (["特徵抽取與索引", "pHash：CPU", "ResNet18：GPU"], 460),
             (["影格相似度矩陣", "Hamming／Cosine"], 680),
             (["時間對齊與輸出", "來源、雙方區間", "熱圖、相符影格"], 900)]
    for texts, x in boxes:
        svg += f'<rect x="{x}" y="55" width="180" height="120" rx="8" fill="#edf3f7" stroke="#56778c"/>'
        for j, text in enumerate(texts):
            svg += f'<text x="{x+90}" y="{88+j*28}" font-size="{18 if j==0 else 15}">{text}</text>'
        if x < 900:
            svg += f'<path d="M{x+184} 115H{x+214}" stroke="#36556b" stroke-width="2" marker-end="url(#a)"/>'
    svg += '<text x="550" y="220" font-size="16">參考特徵可預先建立；掃描不同門檻與最短點數時，重用特徵及相似度矩陣</text></g></svg>'
    (assets / "architecture.svg").write_text(svg)
    settings = [("A", "pHash", .82, 1, 3), ("B", "ResNet18", .90, 1, 3),
                ("C", "pHash", .60, 1, 7), ("D", "ResNet18", .70, 1, 7),
                ("E", "ResNet18", .80, 2, 3)]
    selected = [(label, select(CONFIGS, method, t, interval, minimum)) for label, method, t, interval, minimum in settings]
    main_table = ["| 組別 | 方法 | 門檻 | 間隔（秒） | 最短點數 | TP／FP／FN／TN | Precision | Recall | 來源 F1 | 定位 F1@0.8 |",
                  "|---|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for label, r in selected:
        counts = "/".join(r[k] for k in ["tp_correct_source", "fp_wrong_source_or_negative", "fn_missing_or_wrong_source", "tn"])
        main_table.append(f"| {label} | {r['method']} | {float(r['threshold']):.2f} | {float(r['interval_seconds']):g} | {r['min_samples']} | {counts} | {float(r['precision']):.3f} | {float(r['recall']):.3f} | {float(r['f1']):.3f} | {float(r['localization_f1_iou80']):.3f} |")
    categories = {"excerpt": "截取與重編碼", "compressed": "強壓縮", "low_resolution": "降解析度", "cropped": "中央裁切", "flipped": "水平翻轉"}
    cat_table = ["| 修改情境（每類 9 支） | A：pHash 預設 | B：ResNet18 預設 | C：pHash 探索組 | D：ResNet18 探索組 | E：ResNet18 稀疏取樣組 |",
                 "|---|---:|---:|---:|---:|---:|"]
    for category, text in categories.items():
        values = []
        for label, method, threshold, interval, minimum in settings:
            rows = [r for r in CATEGORIES if r["category"] == category]
            r = select(rows, method, threshold, interval, minimum)
            located = round(float(r["localization_recall_iou80"]) * 9)
            values.append(f"{r['tp_correct_source']}／{located}")
        cat_table.append(f"| {text} | " + " | ".join(values) + " |")
    timing_table = ["| 組別 | 方法 | 平均查詢時間估計（秒） | 查詢時間估計 P95（秒） | 全正樣本平均參考 IoU | 僅來源正確命中的端點 MAE（秒） |",
                    "|---|---|---:|---:|---:|---:|"]
    for label, r in selected:
        timing_table.append(f"| {label} | {r['method']} | {float(r['latency_mean_seconds']):.4f} | {float(r['latency_p95_seconds']):.4f} | {float(r['mean_reference_iou_all_positives']):.4f} | {float(r['endpoint_mae_matched_only_seconds']):.4f} |")
    index_table = ["| 方法 | 0.5 秒取樣 | 1 秒取樣 | 2 秒取樣 |", "|---|---:|---:|---:|"]
    for method in ["pHash", "ResNet18"]:
        seconds = [next(r["reference_index_seconds"] for r in META["preparation"] if r["method"] == method and r["interval"] == interval) for interval in [.5, 1., 2.]]
        index_table.append(f"| {method} | " + " | ".join(f"{s:.4f}" for s in seconds) + " |")
    threshold_table = ["| 方法 | 門檻 | Precision | Recall | 來源 F1 | 負樣本 FPR | 定位 F1@0.8 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in CONFIGS:
        if float(r["interval_seconds"]) == 1 and int(r["min_samples"]) == 3:
            threshold_table.append(f"| {r['method']} | {float(r['threshold']):.2f} | " + " | ".join(f"{float(r[k]):.3f}" for k in ["precision", "recall", "f1", "negative_fpr", "localization_f1_iou80"]) + " |")
    body = r'''# 基於感知雜湊與深度特徵之影片副本辨識及時間定位系統

## Jetson Orin Nano Super 實作與參數敏感度分析

**英文名稱：** Video Copy Detection and Temporal Matching on Jetson Orin Nano Super  
**報告性質：** 期末專題完整技術與實驗報告  
**報告日期：** 2026 年 11 月 18 日  
**資料依據：** 已保存的程式、資料清單、Jetson 執行結果及參數掃描 CSV；未另行訓練模型。

## 摘要

本專題建立一套在 NVIDIA Jetson Orin Nano Super 上執行的影片副本辨識原型，從已授權參考影片庫中尋找經過剪短、重新壓縮、降低解析度、裁切或水平翻轉的影片片段，並回傳參考影片與查詢影片的對應時間區間。系統比較以 CPU 執行的 DCT 感知雜湊方法，以及使用 CUDA GPU 抽取特徵的 ImageNet 預訓練 ResNet18；兩者均結合固定時間偏移的連續匹配演算法。

實驗使用 Blender 官方公開授權動畫素材，建立 3 個參考片段、45 個修改副本與 10 個負樣本，掃描相似度門檻、取樣間隔和最短連續匹配點數，共完成 216 組參數、11,880 筆查詢預測。原預設設定下，pHash 的來源召回率為 60.0%，ResNet18 為 68.9%，兩者均未誤報這 10 個負樣本。ResNet18 在門檻 0.70、每秒取樣、最短連續 7 點的探索組中辨識全部 45 個正樣本，但誤報 1 個同片非重疊負樣本，定位 F1@IoU 0.8 為 0.989。結果顯示，來源辨識與區間定位應分開評估，門檻與連續匹配長度也應聯合檢查。

由於所有正樣本來自同一部影片，且本次沒有獨立驗證與測試切分，上述結果只能視為工程可行性與參數敏感度證據，不能推論真實外流影片的整體辨識準確率。

**關鍵詞：** 影片副本辨識、時間定位、感知雜湊、ResNet18、邊緣人工智慧、Jetson Orin。

## 一、研究背景、問題與目標

### 1.1 研究背景

影片被重新上傳時，檔案內容可能因轉碼、解析度調整或剪輯而改變。只以檔案位元組是否相同作為判斷條件，難以找出這類視覺內容相近、但檔案不同的版本。因此，影片副本辨識需要根據畫面內容建立特徵，再檢查特徵在時間上是否保持一致。

本專題以影像外流後的副本查找需求作為應用背景，但將技術問題明確限定為：在使用者已授權建立的參考影片庫內，尋找具有複製關係的視覺片段。實驗全程使用普通動畫影片，不使用真實私密影像。

### 1.2 問題定義

令參考影片庫為 $\mathcal{R}=\{R_1,\ldots,R_K\}$，輸入查詢影片為 $Q$。系統應輸出一支候選參考影片 $R_k$、參考影片區間 $[a,b)$、查詢影片區間 $[c,d)$ 與特徵相似分數；若沒有符合條件的連續片段，輸出「未找到匹配」。

半開區間 $[a,b)$ 表示從 $a$ 秒開始，到 $b$ 秒之前結束。例如查詢影片的 $[0,8)$ 對應參考片段的 $[8,16)$，表示查詢中這 8 秒的畫面與參考片段中相應的 8 秒相符。

參考片段本身也可能從長影片擷取。例如 `bbb_60` 是長影片第 60–90 秒的片段，其內部第 8–16 秒對應長影片第 68–76 秒。系統目前主要顯示參考片段內的時間，長影片時間可透過資料清單中的起始偏移換算。

### 1.3 研究問題

1. 感知雜湊與通用深度視覺特徵，對不同影片修改的反應有何差異？
2. 相似度門檻、取樣間隔與最短連續匹配點數，如何影響漏報、誤報與時間定位？
3. 此流程能否在約 8GB 記憶體等級的 Jetson Orin Nano Super 上實際執行？
4. 如何將資料準備與實驗寫成腳本，保留逐筆證據，減少重複操作？

### 1.4 研究範圍

本系統處理視覺副本搜尋，不包含色情內容分類、人物身分辨識、網路平台爬取或外流者追查。匹配結果不能據以認定原始散布者、拍攝來源、授權狀態或事件責任。即使兩段畫面高度相似，也仍需人工確認與其他證據。

目前演算法以播放順序及大致相同速度為前提，每次查詢回傳單一最佳參考片段與單一連續區間。變速、多段重排、重拍螢幕、複雜遮擋及多來源拼接不在本輪驗證範圍內。

## 二、相關技術與方法選擇

### 2.1 感知雜湊與檔案雜湊

本專題使用 SHA-256 記錄下載檔案與實驗產物的身分，供版本追溯與完整性檢查；它不負責判斷視覺副本。視覺比對則使用 DCT 感知雜湊，以較低維度的二元特徵描述畫面結構。

pHash 官方專案提供多種感知雜湊與影片雜湊設計。本系統自行實作簡化的 DCT 影格雜湊，再配合固定間隔抽幀與時間對齊；不能將本專題結果視為官方 pHash 函式庫完整影片演算法的效能。[pHash 官方設計說明](https://phash.org/docs/design.html)

### 2.2 ResNet18 深度特徵

ResNet 透過殘差學習建立深度視覺網路。本專題選擇 ResNet18 作為可在裝置上部署的通用特徵抽取器，採用 Torchvision 提供的 ImageNet-1K 預訓練權重，移除最終分類層，保留 512 維向量。這是預訓練特徵的遷移使用，沒有以本專題影片進行微調，也沒有訓練專門的副本分類器。[ResNet 原始論文](https://arxiv.org/abs/1512.03385)、[Torchvision ResNet18 文件](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

通用特徵可能對部分視覺變形保有相似表示，但也可能將不同片段中的相似角色、背景或構圖視為接近。本專題用相同時間對齊流程比較兩種特徵，將特徵方法與參數的影響呈現在同一套實驗中，而不預先假定深度模型一定較佳。

### 2.3 片段級副本辨識與 VCSL

影片檢索除了判斷兩支影片是否相關，還需要找出複製片段的起訖位置。VCSL 提供片段級複製標註及評估流程，適合作為後續正式研究的參考。[VCSL 論文](https://openaccess.thecvf.com/content/CVPR2022/html/He_A_Large-Scale_Comprehensive_Dataset_and_Copy-Overlap_Aware_Evaluation_Protocol_for_CVPR_2022_paper.html)

本專題已下載 VCSL 官方中繼資料，固定來源 commit 為 `29ce63909ce605a73335ce48d1e21f395b4b503c`，解析出 41,798 列驗證影片對、166,146 個標註對鍵，另保存前 100 對摘錄。但本輪沒有下載 VCSL 原始影片或大型預抽特徵，也沒有執行其正式 benchmark。本文使用的雙區間 IoU 門檻指標是本專題的簡化評估方式，不能直接與 VCSL 官方評估數值比較。[VCSL 官方專案](https://github.com/alipay/VCSL)

## 三、系統架構與處理流程

![圖 1　影片副本辨識系統資料流程](assets/architecture.svg)

### 3.1 資料處理層

OpenCV 讀取影片後，按照設定的取樣間隔 $\Delta$，在 $0,\Delta,2\Delta,\ldots$ 秒要求擷取影格，再將 BGR 轉成 RGB。現行函式最多處理每支影片前 90 秒，且要求至少讀到 3 個影格。本次參考片段均為 30 秒、查詢片段均為 8 秒，不會受到 90 秒上限截斷。

程式記錄的是要求擷取的時間位置，而非逐影格解析後驗證的實際呈現時間戳。因此，本文所述的時間誤差是相對於此取樣與區間回報方式的結果，不宣稱影格級精度，也尚未驗證可變影格率影片。

### 3.2 特徵與索引層

參考影片可以預先抽取特徵，避免每次查詢重做。單次批次比對腳本提供 NPZ 快取，識別資訊包括影片內容、方法與核心程式版本。參數掃描則在每個「方法 × 取樣間隔」組合內，重用記憶體中的特徵與相似度矩陣；改變門檻或最短點數時不重新執行 CNN。

互動網頁目前是兩支影片的比較介面；批次實驗腳本才會對全部 3 個參考片段搜尋。兩種入口使用相同的影格特徵及時間對齊函式，操作範圍並不相同。

### 3.3 比對與輸出層

查詢影片與每支參考影片產生影格相似度矩陣，再搜尋符合門檻的連續時間序列。每支參考影片取得一個最佳候選，最後依連續匹配點數與平均相似分數選出全庫最佳候選。輸出包括來源片段 ID、雙方時間區間、平均分數、相似度熱圖及代表影格。

網頁展示已在 Jetson 上驗證：選取範例後可完成 pHash 比對，也可使用 ResNet18 並顯示運算裝置為 `cuda`。

![圖 2　Jetson 上的 ResNet18 網頁執行紀錄](../results/verification/jetson-resnet-ui.png)

圖 2 為早期 8 秒截取案例的操作紀錄；其中 98.4% 是該匹配區間的特徵平均分數，不是資料集準確率。

## 四、特徵抽取與時間對齊演算法

### 4.1 DCT 感知雜湊

每張取樣影格先轉灰階，再縮放為 $32\times32$，執行二維 DCT，取左上角 $8\times8$ 的低頻係數。以除去 DC 係數後的 63 個值之中位數 $m$ 作為二值化門檻：

$$h_j(I)=\mathbf{1}[D_j(I)>m],\qquad j=1,\ldots,64.$$

本實作在計算中位數時排除 DC，但輸出的 64 個布林值仍包含該位置。這項實作細節應與原始碼一併保留，以免和其他函式庫的雜湊定義混用。

兩張影格以 Hamming distance 比較：

$$d_H(h_1,h_2)=\sum_{j=1}^{64}\mathbf{1}[h_{1j}\ne h_{2j}],\qquad S_{\mathrm{pHash}}=1-\frac{d_H}{64}.$$

分數位於 0 至 1。理論上的 64 位元可封裝成 8 bytes，但目前程式使用 NumPy 布林陣列，沒有實作 bit packing，不能把理論位元長度直接當成實際索引檔案大小。

### 4.2 ResNet18 特徵與 cosine similarity

權重使用 `ResNet18_Weights.DEFAULT`，對應 `IMAGENET1K_V1`。前處理沿用權重定義：短邊縮放至 256、中央裁切為 $224\times224$，再進行數值與通道標準化。[Torchvision 權重與前處理文件](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

移除最終分類層後，令輸出為 $z(I)\in\mathbb{R}^{512}$，正規化為：

$$\hat z(I)=\frac{z(I)}{\max(\lVert z(I)\rVert_2,10^{-8})}.$$

相似度為：

$$S_{\mathrm{CNN}}(I_1,I_2)=\hat z(I_1)^\top\hat z(I_2).$$

cosine similarity 理論上位於 $[-1,1]$，與 pHash 分數的意義及分布不同，不能將不同方法的百分比直接當成同一個量尺比較。程式使用 `eval()` 與 `inference_mode()`，批次大小為 12，沒有使用 TensorRT、INT8 量化或混合精度設定。

CNN 特徵抽取在 GPU 執行，特徵之後移回 CPU，以 NumPy 計算相似度；因此這不是所有處理階段都在 GPU 上的系統。

### 4.3 相似度矩陣

若參考影片有 $N_r$ 個取樣點、查詢影片有 $N_q$ 個取樣點，定義：

$$M_{qi}=S(Q_q,R_i).$$

矩陣列方向為查詢時間、欄方向為參考時間。相同速度的副本通常能形成沿固定時間偏移排列的高分序列；單一高分點本身不足以判定影片副本。

特徵相似度計算的工作量與 $N_qN_r$ 成正比；深度向量還涉及特徵維度的乘積。現行程式對全部參考片段做窮舉比對，沒有近似最近鄰搜尋或大型資料庫檢索索引，因此小型庫的時間不能外推至大量長影片。

### 4.4 固定時間偏移與連續匹配

先保留 $M_{qi}\ge\tau$ 的配對，依下式計算時間偏移分箱：

$$b_{qi}=\operatorname{round}\left(\frac{t_i^R-t_q^Q}{\Delta}\right).$$

同一偏移箱內，每個查詢取樣點只保留分數最高的參考點，再依查詢索引排序。程式要求相鄰查詢索引增加 1，參考索引不倒退且最多增加 2；不符合時切斷連續段。只接受至少 $L$ 個點的連續段，候選排序為：

$$\operatorname{rank}(C)=\left(|C|,\frac{1}{|C|}\sum_{(q,i)\in C}M_{qi}\right).$$

此為字典序排序：先比較長度，再比較平均分數。輸出區間從第一個點開始，到最後一個點加上 $\Delta$ 結束，並以影片時長作為上界。因此 $L\Delta$ 可視為回報區間的名義最短時長，而不是連續可見內容的逐影格證明。

此演算法是固定偏移的啟發式匹配，不是完整的動態時間校正（DTW），也未估計變速比例。它能排除部分孤立高分，但不能保證所有連續高分都是真正副本。

## 五、Jetson 部署與實作紀錄

### 5.1 硬體與軟體環境

| 項目 | 實際盤點或執行紀錄 |
|---|---|
| 裝置 | NVIDIA Jetson Orin Nano Super 開發板，裝置樹回報 Engineering Reference Developer Kit Super |
| 記憶體等級 | 約 8GB；初次盤點 MemTotal 為 7,665,016 kB |
| 作業系統 | Ubuntu 24.04.4 LTS，aarch64 |
| Jetson Linux／L4T | 39.2.1 |
| 功耗模式 | 初次盤點為 MAXN_SUPER；本輪未另作功耗或溫度量測 |
| Python／NumPy | 3.12.3／2.2.6 |
| PyTorch／Torchvision | 2.14.1+cu132／0.29.1+cu132 |
| CUDA 紀錄 | PyTorch CUDA build 13.2；pip 環境記錄 cuda-toolkit 13.2.2 |
| OpenCV | Python 套件 opencv-python-headless 4.12.0.88 |
| 互動介面 | Gradio 6.32.0 |
| 軟體轉檔工具 | imageio-ffmpeg 0.8.1 提供的 FFmpeg |
| Jetson 專案目錄 | `~/video-copy-lab` |

NVIDIA 官方下載頁將 L4T 39.2.1 對應到 JetPack 7.2.1 系列。不過，初次盤點並未安裝完整 `nvidia-jetpack` metapackage，不能因此假定所有 SDK 元件都已存在；本專題依實際可用的驅動與 Python 套件進行部署。[NVIDIA JetPack 下載與版本說明](https://developer.nvidia.com/embedded/jetpack/downloads)

### 5.2 安裝與 GPU 驗證

專案在使用者目錄建立獨立 `.venv`，保存 `pip freeze` 環境紀錄。PyTorch 使用官方 CUDA 13.2 索引中的 ARM64／CPython 3.12 套件，並非只檢查能否匯入：先驗證 CUDA 驅動初始化，再執行 CUDA 矩陣乘法及同步，最後確認 ResNet18 批次結果的裝置為 `cuda`。[PyTorch 官方歷史版本安裝說明](https://pytorch.org/get-started/previous-versions/)

### 5.3 FFmpeg 相容性問題

第一次製作樣本時，NVIDIA 套件來源安裝的 FFmpeg 不支援原 Demo 使用的 `libx264`／`-crf` 轉檔組合，造成指令失敗。後續改用 venv 中的獨立軟體 FFmpeg，並讓程式可透過 `FFMPEG_BINARY` 指定執行檔，成功產生測試影片。

裝置中可找到 `nvv4l2decoder`、`nvvidconv` 等 GStreamer 插件，但插件存在不代表本次 OpenCV 路徑已使用硬體解碼。本輪沒有完成硬體解碼與軟體解碼的效能對照，也沒有建立 TensorRT engine。

### 5.4 腳本化實驗的作用

資料準備、模型環境檢查、特徵抽取、參數列舉、統計與繪圖均由腳本執行。這讓同一份設定能重跑，也能將完整紀錄保存為檔案，只回傳摘要供檢查。對代理操作而言，可減少逐條下指令及反覆讀取大量日誌的互動成本；但這不會消除模型計算、下載與首次開發的成本。

## 六、資料來源與樣本建置

### 6.1 授權素材

本輪使用《Big Buck Bunny》的官方 320×180 版本與《Sintel》480p 預告片。兩個專案的官方頁面均提供 CC BY 3.0 授權說明，程式與資料清單保留來源、署名、修改參數及下載檔 SHA-256。[Big Buck Bunny 官方說明](https://peach.blender.org/about/)、[Sintel 官方授權說明](https://durian.blender.org/sharing/)

署名如下：

- (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org
- (c) copyright Blender Foundation | durian.blender.org
- 授權連結：[Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/)

本專題修改包括擷取片段、移除音訊及重新編碼。保存的 SHA-256 是本次下載的追溯紀錄，不是作者另行公布的校驗碼。實驗素材本身也不是現成的副本辨識 benchmark，而是以公開素材衍生的工程測試集。

### 6.2 參考庫

| 參考 ID | 長影片來源區間（秒） | 參考片段時長（秒） |
|---|---:|---:|
| bbb_60 | 60–90 | 30 |
| bbb_120 | 120–150 | 30 |
| bbb_180 | 180–210 | 30 |

這 3 個片段皆來自同一部影片，不應計為 3 個獨立來源。

### 6.3 正樣本

每個參考片段分別從內部第 2、8、16 秒開始，擷取 8 秒，再製作 5 種版本：

| 修改情境 | 產生方式 | 正樣本數 |
|---|---|---:|
| 截取與重編碼 | H.264、CRF 24，移除音訊 | 9 |
| 強壓縮 | H.264、CRF 40，移除音訊 | 9 |
| 降解析度 | `scale=160:-2`，維持比例後重編碼 | 9 |
| 中央裁切 | 目標保留原寬、高各 75%，再縮放至 320×180；像素尺寸依編碼對齊 | 9 |
| 水平翻轉 | `hflip` 後重編碼 | 9 |
| 合計 | $3\times3\times5$ | 45 |

寬、高各保留約 75% 的中央裁切，名義面積約為原畫面的 56.25%，不是保留 75% 面積。本次沒有以位元率、PSNR 或其他品質指標量化「強壓縮」程度，CRF 40 是可重現的產生參數。

### 6.4 負樣本

| 負樣本類型 | 原片起點（秒），各取 8 秒 | 數量 |
|---|---|---:|
| 其他影片：Sintel 預告片 | 4、12、20、28、36 | 5 |
| 同片非重疊：Big Buck Bunny | 240、270、300、330、360 | 5 |

同片非重疊片段雖然與參考庫來自同一部動畫，但它們的實際畫面時間不在參考庫三個區間內。依本專題的片段副本定義，這些查詢應輸出無匹配；僅辨識出相同動畫作品不足以算正確。

### 6.5 樣本相關性與切分狀態

本輪共有 55 個查詢，但正樣本僅源自 9 個基礎截取片段，其修改副本互相關聯；負樣本也只來自兩部影片。本次使用全部樣本探索參數，沒有獨立的門檻驗證集與最終測試集。因此，後文的探索性排序包含選參數偏差，不能作為最終模型的無偏效能估計。

此外，正樣本起點均為偶數秒，與 2 秒取樣間隔容易對齊。這可能讓稀疏取樣的結果偏樂觀；尚未測試非整數起點、不同取樣相位或隨機時間偏移。

## 七、評估指標與統計定義

### 7.1 查詢層級的來源辨識

每個查詢最多輸出一個參考來源。正樣本找到正確參考 ID 計為 TP；未找到或找到錯誤參考來源計為 FN；負樣本有任何匹配計為 FP。若正樣本選錯來源，還會同時計入 FP，反映錯誤來源預測。

$$\mathrm{Precision}=\frac{TP}{TP+FP},\qquad \mathrm{Recall}=\frac{TP}{TP+FN},$$

$$F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}.$$

這是來源檢索的計數定義，並非單純判斷「有／無相似畫面」的二元混淆矩陣。沒有預測時 Precision 定義為 0；沒有正樣本的負樣本分組，Recall 與 F1 的 0 值只是程式約定，不宜解讀成該組辨識失敗。

負樣本誤報率另定義為：

$$\mathrm{FPR}_{neg}=\frac{\text{被回報有匹配的負查詢數}}{10}.$$

此分母是 10 支負查詢，不是所有查詢與參考影片配對的數量。每誤報一支，整體 FPR 就增加 0.1；分類別的負樣本各只有 5 支，粒度更粗。

### 7.2 時間區間 IoU

對預測區間 $A=[a,b)$ 與標準答案 $B=[c,d)$，定義：

$$\operatorname{IoU}(A,B)=\frac{\max(0,\min(b,d)-\max(a,c))}{\max(b,d)-\min(a,c)}.$$

系統分別計算參考與查詢區間的 IoU。若來源正確，且兩個 IoU 都至少為 $\alpha$，才計為一次定位成功。本輪同時保存 $\alpha=0.5$ 和 $0.8$ 的結果，主要以較嚴格的 0.8 分析完整定位。

令 $N_{loc}$ 為定位成功數、$N_{pred}$ 為有回報匹配的查詢數、$N_{pos}=45$，則：

$$P_{loc}=\frac{N_{loc}}{N_{pred}},\qquad R_{loc}=\frac{N_{loc}}{45},\qquad F_{1,loc}=\frac{2N_{loc}}{N_{pred}+45}.$$

因此，即使來源找對，只定位到很短的部分區間，也不一定通過定位門檻。

### 7.3 平均 IoU 與端點誤差

全正樣本平均參考 IoU，將漏報與錯誤來源的 IoU 設為 0，再除以全部 45 個正樣本，避免只挑成功案例。

端點平均絕對誤差為：

$$\mathrm{MAE}_{end}=\frac{|\hat a-a|+|\hat b-b|}{2}.$$

目前端點 MAE 僅對來源正確的命中計算，沒有替漏報指定一個人工誤差。因此它帶有條件式選擇偏差，必須與 Recall 及全正樣本 IoU 一起看。例如只命中少數容易片段的設定，也可能得到 0 秒 MAE。

### 7.4 時間量測

每個方法與取樣間隔，對查詢解碼及特徵抽取重複量測 3 次取平均；相似度矩陣計算一次；對齊重複 3 次取平均。加總為暖啟動查詢時間估計：

$$\hat T_Q=\overline{T_{decode+feature}}+T_{similarity}+\overline{T_{alignment}}.$$

這不是每組參數各自獨立量測的端到端時間，不含模型初次載入、參考建索引、繪圖或寫檔。報告中的 P95 是 55 個查詢時間估計的第 95 百分位，並非大量重複服務請求的延遲分布。

## 八、參數掃描與驗證設計

### 8.1 參數範圍

| 參數 | 掃描值 | 數量 |
|---|---|---:|
| 特徵方法 | pHash、ResNet18 | 2 |
| 相似度門檻 $\tau$ | 0.60、0.65、0.70、0.75、0.80、0.82、0.85、0.88、0.90、0.92、0.95、0.98 | 12 |
| 取樣間隔 $\Delta$ | 0.5、1、2 秒 | 3 |
| 最短連續點數 $L$ | 3、5、7 點 | 3 |
| 計時重複次數 | 3 次 | 固定 |

因此共有 $2\times12\times3\times3=216$ 組設定，每組測試 55 個查詢，合計 11,880 筆預測。這是同一批查詢的重複評估，不是 11,880 個獨立影片樣本。

8 秒查詢在 0.5、1、2 秒間隔下，分別約有 16、8、4 個取樣點。2 秒取樣搭配最短 5 或 7 點時，查詢可提供的點數不足；共有 48 組此類設定，另外 168 組具備命中正樣本的取樣點數條件。CSV 保留全部結果，參數熱圖則以灰色 N/A 標示這 48 組，避免將設定不可行誤認為模型失效。

### 8.2 實驗流程

```text
準備授權原片與資料清單
  → 產生參考片段、45 個正查詢、10 個負查詢
  → 檢查計數、IoU 與時間對齊函式
  → 對每種方法、每個取樣間隔抽取特徵
  → 建立並重用查詢與參考的相似度矩陣
  → 列舉門檻與最短連續點數
  → 保存逐筆來源、區間、分數、IoU 與時間
  → 彙整每組參數及各修改情境的統計
  → 產生圖表、報告、環境與版本紀錄
```

### 8.3 驗證與可追溯性

4 項程式檢查涵蓋區間 IoU、錯誤來源同時計入 FP／FN、最短連續長度與時間順序、以及中斷點是否切斷匹配段。結果輸出後，也檢查 216 組與 11,880 筆資料列數、各組 55 筆查詢、逐筆統計與總表 FPR 一致性，以及資料與程式 SHA-256。

另將 10 筆重疊的早期預設設定預測與原基準輸出比較，確認來源與區間一致。這些檢查保障本輪統計與程式流程的一致性，不等於對真實資料泛化能力的驗證。

## 九、實驗結果

### 9.1 代表性設定的來源與定位結果

下表中的 A、B 是原 Demo 的預設設定；C、D 是依本批樣本定位 F1@0.8、全正樣本參考 IoU、來源 F1 排序後選出的探索組；E 用於觀察稀疏取樣的取捨。它們都在同一批資料上選擇及評估，沒有獨立測試資格。

{{MAIN_TABLE}}

各組均有 45 個正樣本與 10 個負樣本。若有來源選錯，FP 與 FN 會同時增加，故不宜要求此表所有計數相加一定等於 55；本表選列的設定並未出現正樣本來源選錯。

### 9.2 原預設設定的差異

A 組 pHash 正確辨識 27/45 個正樣本，全部來自截取、強壓縮與降解析度三類；裁切與水平翻轉的 18 個正樣本均漏報。其來源 F1 與定位 F1@0.8 同為 0.750，表示這組的主要問題是漏報變形副本，而非命中後的區間不完整。

B 組 ResNet18 正確辨識 31/45 個正樣本，數量高於 A，但只有 20 個正樣本通過雙區間 IoU 0.8。它的來源 F1 為 0.816，定位 F1 卻降為 0.526。兩者落差顯示，僅報告來源判斷會掩蓋部分匹配與邊界不足的問題。

### 9.3 各修改情境分析

下表每格為「來源正確數／定位成功數」，定位成功要求雙區間 IoU 都至少為 0.8。

{{CATEGORY_TABLE}}

pHash 預設對水平翻轉完全漏報，符合其全域空間結構特徵對左右位置改變的敏感性。ResNet18 預設能完整辨識 9 個翻轉案例，但對 9 個強壓縮案例全部漏報；其 4 個裁切命中也都未通過嚴格定位。這說明通用深度特徵在不同修改下的分數分布並不一致，不能只憑模型名稱推論穩健性。

將 pHash 門檻降低到 0.60、最短長度提高到 7 點後，C 組多找到 4 個裁切案例，其中 3 個定位成功，但仍找不到翻轉。D 組 ResNet18 在本批樣本的 5 類修改上都完整命中 9/9，代價是一個負樣本誤報。

### 9.4 門檻與連續長度的互動

![圖 3　固定每秒取樣、最短 3 點時的門檻敏感度](../results/sweep/threshold_sensitivity.png)

固定 1 秒取樣、最短 3 點時，ResNet18 將門檻由 0.90 降到 0.70，來源 Recall 從 68.9% 升為 100%，但負樣本誤報由 0/10 增為 5/10。這證明只降低門檻會帶來明顯代價。

維持門檻 0.70、將最短連續點數從 3 改為 7，D 組仍辨識 45/45 個正樣本，負樣本誤報則從 5/10 減為 1/10。較長的連續要求在本例中排除部分短暫高分，但這也可能使較短真實副本無法通過，不能單向視為愈長愈好。

pHash 在 0.80–0.92 的一段範圍內維持相同來源 Recall，反映離散雜湊分數與目前樣本之間的分隔；將門檻推到 0.98 時，來源 Recall 降為 35.6%，且定位更容易被高門檻切碎。高分片段較短，不代表原影片的其他時間一定不相關。

### 9.5 取樣間隔與可行性

![圖 4　全部參數組合的定位 F1@0.8](../results/sweep/parameter_grid.png)

E 組 ResNet18 使用 2 秒取樣、門檻 0.80、最短 3 點，來源辨識達 45/45，負樣本 0/10 誤報，但只有 44 個正樣本通過雙區間 IoU 0.8，定位 F1 為 0.978。這是本批資料中較有利的稀疏取樣結果，仍不能據此認定 2 秒間隔普遍優於 1 秒。

一方面，本輪查詢起點與 2 秒抽樣相位相容；另一方面，稀疏抽樣會漏掉短片段與短暫內容，也使邊界量化更粗。比較取樣間隔時，還必須注意固定點數不等於固定秒數：3 點在 0.5 秒間隔的名義時長為 1.5 秒，在 2 秒間隔則為 6 秒。後續若要隔離取樣密度的影響，應另做固定最短秒數的實驗。

### 9.6 誤報個案

D 組唯一的負樣本誤報為 `negative_same_film_360`。該查詢取自長影片第 360–368 秒，卻被匹配至 `bbb_120` 的第 16–24 秒，也就是長影片第 136–144 秒；查詢回報區間為 0–8 秒，平均 cosine 分數約為 0.7723。

這個案例證明，即使連續 8 秒的取樣點都通過低門檻，也不能保證兩段畫面具有副本關係。相似角色、背景或構圖是通用特徵可能混淆的合理假說，但本輪沒有以視覺歸因或消融實驗驗證具體原因，不能把假說寫成已證實結論。

### 9.7 計算時間與建索引成本

{{TIMING_TABLE}}

參考庫 3 個片段的特徵建立耗時如下，單位為秒；此為各組一次建立的紀錄，不包含模型初次載入，亦未形成重複試驗的變異估計。

{{INDEX_TABLE}}

在 A、B 這兩個預設組中，pHash 的平均查詢時間估計約 0.087 秒，ResNet18 約 0.143 秒。這是不同方法的整體工作量比較，不能用來計算 GPU 對 ResNet18 的加速倍率；本輪沒有跑相同 ResNet18 的 CPU 對照。

早期網頁第一次 ResNet18 分析約 7.14 秒，包含模型載入、參考特徵重算與繪圖，與上述暖啟動估計的範圍不同。也沒有量測即時串流、多人並發、長影片吞吐或耗電，因此本文不主張已達成通用即時服務。

## 十、結果討論

### 10.1 技術重點在於序列一致性

本系統的核心不只是讓兩張影格分數接近，而是檢查接近的畫面能否在固定偏移下連續出現。門檻與最短點數的互動顯示，利用時間順序可以減少部分短暫誤判；但誤報案例也顯示，簡單的連續性並不能取代更具辨別力的特徵。

### 10.2 來源正確與定位正確是不同能力

B 組 31 個來源命中中，只有 20 個通過嚴格定位。若只展示相似分數或來源 Recall，容易讓使用者誤以為整個 8 秒都已對齊。完整介面與報告應同時保留雙方區間、匹配點數和定位指標，並將「僅部分相符」與「完整定位」區分。

### 10.3 方法選擇應依資料與成本判斷

在這批壓縮與縮放樣本上，pHash 以較低運算成本取得穩定結果，適合作為基準。ResNet18 經較寬鬆門檻與連續長度設定後，可處理更多本輪變形，但也帶來同片誤報。這支持將兩者作為互補實驗對象，尚不足以宣稱其中一種方法在所有影片副本情境下較優。

未來可以研究先以低成本方法縮小候選、再以深度特徵驗證的流程，但不能直接以嚴格 pHash 門檻作為唯一前置篩選，否則裁切或翻轉副本可能在進入深度階段前就被排除。這是待驗證的架構方向，不是本輪已完成的結果。

### 10.4 邊緣裝置部署的意義

本輪證明，影片解碼、特徵抽取、對齊與展示可以組成在 Jetson 上執行的原型，且 CNN 確實使用 GPU。模型與套件下載完成後，比對核心不需要把影片送往遠端 AI API。不過，資料存取、網頁權限及裝置保管仍需另外設計；目前區域網路 Demo 不等同已完成正式敏感資料部署。

## 十一、研究限制與效度威脅

1. **來源多樣性不足。** 正樣本只來自一部動畫，難以涵蓋真人、手機拍攝、低光、靜態場景或不同剪輯風格。
2. **修改副本互相關聯。** 45 個正查詢不是 45 個獨立拍攝來源；11,880 筆預測也只是同一批樣本在不同設定下的重複評估。
3. **缺少獨立測試集。** 探索排序使用同一批資料選參數與報告結果，有選擇偏差，不能當作最終效能。
4. **負樣本太少。** 0/10 誤報只表示本輪沒有觀察到誤報，不能推論真實誤報率為零；本輪也不主張統計顯著差異或可靠的母體信賴區間。
5. **時間相位與查詢長度固定。** 偶數秒起點與 8 秒查詢可能偏向特定取樣間隔及最短點數。
6. **時間戳與邊界近似。** 要求取樣位置尚未轉為經驗證的解碼呈現時間戳，不能聲稱影格級定位。
7. **模型未針對副本訓練。** ResNet18 是通用 ImageNet 特徵，可能將語意相似誤認為複製。
8. **對齊模型簡化。** 固定偏移、單一最佳片段未處理變速、多來源、多段重排與複雜缺格。
9. **資料庫規模有限。** 只搜尋 3 個參考片段，沒有證明大規模檢索效率。
10. **計時與部署評估有限。** 暖啟動估計不等於獨立端到端服務延遲，且未量測功耗、溫度、長時間穩定性或並發。

上述限制不否定原型的工程價值，但界定了目前可以支持的結論：系統在特定授權小樣本上可執行，且可重現地觀察參數取捨；尚未完成真實應用資料上的可靠性證明。

## 十二、後續研究與實作規劃

### 12.1 優先建立正式資料切分

應擴充多個獨立影片來源，依原始來源分組切成開發、驗證與測試集合。同一原片的所有修改副本需留在同一集合；驗證集用來選門檻與最短長度，測試集在設定固定後只用於最終評估。負樣本應包含同類場景、相同人物、靜態畫面與同片非重疊片段等困難案例。

同時隨機化片段起點、查詢長度及取樣相位，加入非整數秒起點，並比較固定最短點數與固定最短秒數的設計。這比繼續在目前 55 支查詢上細調門檻，更能回答泛化問題。

### 12.2 引入現成基準與更強特徵

可在釐清資料取得與使用條件後，使用 VCSL 的官方切分與評估流程。若先採官方預抽特徵，能研究時間對齊，但不能把結果當成自行部署 ResNet18 的抽特徵效能。之後再比較適合副本檢索的特徵與固定偏移、動態對齊方法，並分開記錄特徵與對齊的貢獻。

### 12.3 裝置效能優化

在辨識流程與測試設定固定後，再將同一個 ResNet18 匯出為 ONNX／TensorRT，評估精度設定、批次大小與結果一致性；另以對應 L4T 版本的 NVIDIA 文件驗證硬體解碼。比較應包含相同模型的 CPU、PyTorch GPU 與優化版本，才能說明加速來源。

此階段應量測完整端到端延遲、模型載入、索引建置、記憶體峰值、功耗與溫度，避免只根據裝置理論算力推論應用效能。TensorRT 與硬體解碼均為未來工作，本報告不提供尚未量測的加速數字。

### 12.4 使用流程與資料保護

正式系統可加入授權確認、存取控制、明確的資料保留與刪除方式，並將匹配結果設為人工複核的候選。若資料庫擴大，應先解決索引、候選檢索與版本追蹤，再擴展網頁功能。本專題目前不自動對外發布影片、不通知第三方，也不自動推定散布者。

## 十三、結論

本專題已在 Jetson Orin Nano Super 上完成影片副本辨識與時間定位原型，建立 CPU pHash 與 GPU ResNet18 兩種特徵路徑，並將授權素材準備、參考庫搜尋、參數掃描及統計輸出寫成可重複執行的腳本。

216 組參數的實驗顯示，方法與門檻的選擇會同時影響來源召回、誤報與定位完整度；較高的來源命中率不保證較佳的區間定位。ResNet18 在本批資料的低門檻、較長連續匹配設定中取得較高定位 F1，但仍誤報同片非重疊片段。這支持將時間一致性作為影片副本辨識的重要條件，也說明通用深度特徵仍需要適當的資料與評估。

本研究目前的成果是可運作、可追溯的邊緣 AI 工程原型與探索性比較，而非已完成大規模、真實外流情境驗證的偵測產品。下一階段應優先擴充獨立來源與正式測試流程，再進行裝置加速與更複雜的對齊研究。

## 參考資料

1. He, K., Zhang, X., Ren, S., & Sun, J. *Deep Residual Learning for Image Recognition*. CVPR 2016／arXiv:1512.03385. [原始論文](https://arxiv.org/abs/1512.03385)
2. Torchvision. *resnet18 — model, weights and inference transforms*. [官方文件](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
3. pHash. *Design & Validation*. [官方設計說明](https://phash.org/docs/design.html)
4. He, S., Yang, X., Jiang, C., et al. *A Large-Scale Comprehensive Dataset and Copy-Overlap Aware Evaluation Protocol for Segment-Level Video Copy Detection*. CVPR 2022, pp. 21086–21095. [論文](https://openaccess.thecvf.com/content/CVPR2022/html/He_A_Large-Scale_Comprehensive_Dataset_and_Copy-Overlap_Aware_Evaluation_Protocol_for_CVPR_2022_paper.html)
5. Ant Group／VCSL contributors. *VCSL dataset and benchmark*. [官方專案](https://github.com/alipay/VCSL)
6. NVIDIA. *JetPack SDK Downloads and Notes*. [官方版本說明](https://developer.nvidia.com/embedded/jetpack/downloads)
7. PyTorch. *Previous PyTorch Versions*. [官方套件安裝組合](https://pytorch.org/get-started/previous-versions/)
8. Blender Foundation. *Big Buck Bunny — About*. [素材與授權說明](https://peach.blender.org/about/)
9. Blender Foundation. *Sintel — Sharing*. [素材與授權說明](https://durian.blender.org/sharing/)
10. Creative Commons. *Attribution 3.0 Unported*. [授權條款](https://creativecommons.org/licenses/by/3.0/)

上述外部來源支持方法背景、套件定義及素材來源；本報告的實驗數據取自本專題保存的 CSV、JSON 與執行紀錄，並非引用他人 benchmark 數字。

## 附錄 A：固定 1 秒取樣、最短 3 點的完整門檻表

{{THRESHOLD_TABLE}}

## 附錄 B：重現方式與產物清單

在已完成環境安裝的 Jetson 專案目錄執行：

```bash
cd ~/video-copy-lab
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/prepare_sweep_data.py
.venv/bin/python scripts/test_sweep.py
.venv/bin/python scripts/parameter_sweep.py --timing-repeats 3
.venv/bin/python scripts/plot_sweep_grid.py
```

初次安裝參考 `scripts/setup_jetson.sh` 與 `scripts/setup_gpu.sh`，實際版本以已保存的環境紀錄為準；不同硬體或套件環境不可直接假設相容。啟動介面可用 `bash scripts/serve.sh`，預設僅監聽本機；區域網路展示需另外設定監聽位址。

| 檔案 | 用途 |
|---|---|
| `video_copy_demo/app.py` | 影格讀取、兩種特徵、時間匹配與互動介面 |
| `scripts/prepare_data.py` | 官方素材下載、第一輪樣本與來源紀錄 |
| `scripts/prepare_sweep_data.py` | 45 個正樣本、10 個負樣本的產生方式 |
| `scripts/parameter_sweep.py` | 216 組參數的查詢、計時與統計 |
| `scripts/test_sweep.py` | 指標與對齊語意檢查 |
| `scripts/plot_sweep_grid.py` | 全參數熱圖 |
| `data/sweep/manifest.json` | 素材署名、查詢清單與預期區間 |
| `results/sweep/configurations.csv` | 216 列設定統計 |
| `results/sweep/query_results.csv` | 11,880 列逐筆預測 |
| `results/sweep/by_category.csv` | 依修改情境與負樣本類型分組 |
| `results/sweep/metadata.json` | 模型環境、設定、雜湊與計時定義 |
| `results/sweep/verification.json` | 列數、計數、FPR 與版本一致性檢查 |
| `results/gpu-environment.txt` | 套件版本快照 |

**主要追溯資訊：**

- 資料清單 SHA-256：`{{MANIFEST_SHA}}`
- 核心程式 SHA-256：`{{APP_SHA}}`
- 掃描程式 SHA-256：`{{SWEEP_SHA}}`

這些雜湊對應本次實驗版本。未來修改程式或重新產生不同清單後，應建立新的實驗紀錄，不應將新舊數據混合。
'''
    replacements = {"{{MAIN_TABLE}}": "\n".join(main_table), "{{CATEGORY_TABLE}}": "\n".join(cat_table),
                    "{{TIMING_TABLE}}": "\n".join(timing_table), "{{INDEX_TABLE}}": "\n".join(index_table),
                    "{{THRESHOLD_TABLE}}": "\n".join(threshold_table),
                    "{{MANIFEST_SHA}}": META["manifest_sha256"], "{{APP_SHA}}": META["app_sha256"],
                    "{{SWEEP_SHA}}": META["sweep_sha256"]}
    for key, value in replacements.items():
        body = body.replace(key, value)
    assert "{{" not in body
    path = OUT / "影片副本辨識系統_完整中文報告.md"
    path.write_text(body, encoding="utf-8")
    print(json.dumps({"path": str(path), "characters": len(body), "sha256": hashlib.sha256(body.encode()).hexdigest()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
