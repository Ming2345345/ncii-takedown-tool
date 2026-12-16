# Windows 安裝與啟動說明

> **注意：本版本這次未測試。** 僅由專案根目錄搬移至此資料夾並修正相對路徑，尚未在 Windows 實機重新驗證。

本資料夾放 Windows 10／11（64 位元）專用啟動腳本，共用程式碼位於專案內的 `../face_check_app/`。不需要系統管理員權限，也不用先裝 Python。

## 步驟

1. 把整個專案資料夾放在**路徑短、沒有雲端同步**的地方，例如 `C:\FaceCheck`（不要放在 OneDrive 裡）。
2. 進入 `windows` 資料夾，雙擊 **`install_and_start.bat`**。
   - 如果跳出「Windows 已保護您的電腦」，按「其他資訊」→「仍要執行」。
3. 第一次會自動下載 `uv`、獨立 Python 3.11、套件、FFmpeg 與人臉模型 `buffalo_l`（總計約 1 GB，約需 5–15 分鐘）。完成後瀏覽器會自動打開 `http://127.0.0.1:8765`。
4. 之後每次使用，雙擊同一個 `windows\install_and_start.bat` 即可。
5. 結束時，在黑色指令視窗按 `Ctrl + C` 或直接關閉視窗。

## 注意事項

- 人臉模型 InsightFace `buffalo_l` **只授權非商業研究用途**，不得用於商業服務。
- Windows 只用 CPU 推論，處理速度會比 Apple 晶片 Mac 慢。
- 申訴包的網域查詢在 Windows 上因缺少 `dig` 指令，無法查 CNAME／NS 紀錄，CDN 判斷會較不完整。
- 若顯示 `DLL load failed`，請安裝微軟的 [Visual C++ 可轉散發套件（x64）](https://aka.ms/vs/17/release/vc_redist.x64.exe)（需要管理員權限）。

## 移除

刪掉整個專案資料夾，並視需要一併刪除：
- 人臉模型：`C:\Users\<你的帳號>\.insightface`
- 追蹤簿與設定：`%APPDATA%\Face Check App`
- 自我測試紀錄：`C:\Users\<你的帳號>\性影像追蹤_自我測試紀錄`
