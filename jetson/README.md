# Jetson Orin Nano 安裝與實驗說明

> **注意：本版本這次未測試。** 以下整理自現有 [docs/jetson-lab.md](../docs/jetson-lab.md) 與 [docs/jetson-plan.md](../docs/jetson-plan.md)，共用腳本維持在 `../scripts/`。

## 環境建立與執行（於專案根目錄執行）

### 基本環境（pHash）

```bash
sudo -v
bash scripts/setup_jetson.sh
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/run_experiment.py --method pHash
```

### GPU 路徑（ResNet18，ARM64 / Python 3.12 / L4T 39.2.1）

```bash
bash scripts/setup_gpu.sh
.venv/bin/python scripts/run_experiment.py --method ResNet18
```

### 互動介面（預設 `127.0.0.1:7860`）

```bash
bash scripts/serve.sh
```

在筆電另開終端機建立 SSH 轉發後瀏覽 `http://127.0.0.1:7860`：

```bash
ssh -N -L 7860:127.0.0.1:7860 <帳號>@<Jetson-IP>
```

## 詳細文件

- 完整實驗步驟、VCSL 資料準備、參數掃描與 `local_config.env` 說明：[docs/jetson-lab.md](../docs/jetson-lab.md)
- 硬體與環境盤點、部署草案：[docs/jetson-plan.md](../docs/jetson-plan.md)
