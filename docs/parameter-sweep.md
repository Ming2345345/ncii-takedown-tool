# 參數掃描執行方式

在 Jetson 的 `~/video-copy-lab`，使用已建立的 `.venv` 與授權素材：

```bash
.venv/bin/python scripts/prepare_sweep_data.py
.venv/bin/python scripts/test_sweep.py
.venv/bin/python scripts/parameter_sweep.py --timing-repeats 3
.venv/bin/python scripts/plot_sweep_grid.py
```

產生 45 個正樣本：3 個參考片段、每段取 2／8／16 秒起始的 8 秒查詢，
各製作截取重編碼、CRF 40 強壓縮、160 像素寬低解析度、75% 中央裁切、水平翻轉。
另有 5 個 Sintel 負樣本，以及 5 個 Big Buck Bunny 中不在參考庫的非重疊片段。
所有影片素材與署名沿用 `data/manifest.json`，新清單在 `data/sweep/manifest.json`。

掃描 2 種方法 × 12 個門檻 × 3 個取樣間隔 × 3 個最短連續點數，共 216 組，
55 個查詢合計 11880 筆預測。不同門檻與最短點數共用相同特徵和相似度矩陣。
ResNet18 必須實際使用 CUDA，否則腳本停止，不會悄悄改為 CPU。

輸出在 `results/sweep/`：

- `configurations.csv`：每組參數的來源辨識與片段定位統計。
- `query_results.csv`：各查詢的預測來源、區間、IoU、分數、量測時間。
- `by_category.csv`：各修改情境與負樣本類型的分組統計。
- `metadata.json`：設定、模型環境、腳本與資料清單 SHA256、時間量測定義。
- `threshold_sensitivity.png`：固定 1 秒取樣、最短 3 點的敏感度圖。
- `parameter_grid.png`：完整參數的定位 F1 熱圖；取樣點不足的組合顯示灰色 N/A。
- `report.md`：指標解釋與探索性排序。
- `artifacts.zip`：上述產物的壓縮檔。

來源辨識正確不代表定位完整，因此同時看兩個區間 IoU；定位 F1 要求參考和查詢
區間的 IoU 都達門檻。漏報的正樣本在平均 IoU 中計 0，避免只挑容易命中的片段。
FPR 只計 10 個負樣本，並非每個不匹配影片對的 FPR。來源選錯會同時計 FP、FN。
無正樣本的分組（兩類負樣本）只解讀 FPR／TN；該組的 Recall、F1 為 0 的約定值，不代表分類失敗。

計時將多次量測的查詢解碼與特徵抽取平均、一次相似度計算、對齊平均相加，
是暖啟動延遲估計。因特徵與矩陣重用，不把整個參數掃描的執行時間冒充每次查詢延遲。

沒有訓練或校準新模型。這些副本來自同一部參考影片，因此只能描述這批樣本的
參數敏感度，不能當成獨立測試集準確率，也不能將探索排序稱為通用最佳門檻。
