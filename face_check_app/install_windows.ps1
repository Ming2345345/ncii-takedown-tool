# Windows 10/11 安裝並啟動。由 install_and_start.bat 呼叫；不需要系統管理員權限。
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$App = $PSScriptRoot
$Root = Split-Path -Parent $App
$Tools = Join-Path $Root ".tools"
$Venv = Join-Path $App ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"
$Launch = Join-Path $App "launch.py"

$UvVersion = "0.13.5"
$UvSha = "A38B8D1902B7CFBC76B423BA1BB456F623F42064CDC72628B6075B89AFD1019A"
$env:UV_CACHE_DIR = Join-Path $Tools "cache"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools "python"
# 不寫入登錄檔，避免影響電腦上已經安裝的 Python
$env:UV_PYTHON_INSTALL_REGISTRY = "0"
$env:PYTHONUTF8 = "1"
$env:NO_ALBUMENTATIONS_UPDATE = "1"

function Test-App {
    if (-not (Test-Path -LiteralPath $Py)) { return $false }
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Py $Launch --check 2>$null | Out-Null
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $old
    return $ok
}

function Invoke-Step([string]$What, [scriptblock]$Block) {
    # 外部程式把進度寫到 stderr，不能讓 PowerShell 當成錯誤；只看結束碼
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $Block
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    if ($code -ne 0) { throw "$What 失敗（結束碼 $code）" }
}

function Get-Uv {
    $uv = Join-Path $Tools "uv\uv.exe"
    if (Test-Path -LiteralPath $uv) { return $uv }
    Write-Host "下載安裝工具 uv…"
    $dir = Join-Path $Tools "uv"
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $zip = Join-Path $dir "uv.zip"
    Invoke-WebRequest -UseBasicParsing -OutFile $zip -Uri "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne $UvSha) {
        Remove-Item -LiteralPath $zip -Force
        throw "uv 下載內容與預期不符，請再執行一次。"
    }
    Expand-Archive -LiteralPath $zip -DestinationPath $dir -Force
    Remove-Item -LiteralPath $zip -Force
    return $uv
}

try {
    Write-Host "== 人臉比對（本機研究工具）=="
    if (-not (Test-App)) {
        Write-Host "第一次安裝（約需 5–15 分鐘、下載約 1 GB，請保持網路連線）…"
        $uv = Get-Uv
        if (-not (Test-Path -LiteralPath $Py)) {
            # 指定 3.11 且只用 uv 自己下載的版本，不用電腦上的 Python（3.13／3.14 不相容）
            Invoke-Step "建立 Python 環境" { & $uv venv --managed-python --python 3.11 $Venv }
        }
        Invoke-Step "安裝套件" { & $uv pip install --python $Py --only-binary :all: -r (Join-Path $App "requirements.txt") }
        $old = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $Py $Launch --check
        $code = $LASTEXITCODE
        $ErrorActionPreference = $old
        if ($code -ne 0) {
            Write-Host "套件裝好了但載入失敗。若上面出現「DLL load failed」，請安裝 Microsoft Visual C++ 可轉散發套件（x64）："
            Write-Host "  https://aka.ms/vs/17/release/vc_redist.x64.exe"
            throw "套件載入失敗"
        }
        Write-Host "影片指紋元件（vpdq）在 Windows 沒有安裝檔，已略過；其他功能照常。"
    }
    $ErrorActionPreference = "Continue"
    & $Py $Launch
    $code = $LASTEXITCODE
    # -1073741510：按 Ctrl+C 結束
    if ($code -ne 0 -and $code -ne -1073741510) { throw "程式異常結束（結束碼 $code）" }
    exit 0
} catch {
    Write-Host ""
    Write-Host "啟動或安裝沒有完成：$($_.Exception.Message)" -ForegroundColor Yellow
    Write-Host "確認網路正常後，再雙擊一次 install_and_start.bat 即可接著做。"
    exit 1
}
