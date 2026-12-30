# ATSE installer for Windows: the `atse` terminal app (and, with -App, the desktop app). No cloning, no admin rights.
#
#   irm https://raw.githubusercontent.com/atse-ai/ATSE/main/install.ps1 | iex
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/atse-ai/ATSE/main/install.ps1))) -App
#
# What it does: downloads uv (a single-file Python manager, https://github.com/astral-sh/uv) into the install folder,
# makes a private Python 3.12 environment there, installs the latest ATSE release wheel (CUDA and any-GPU engines
# inside; with an NVIDIA card also cuBLAS from NVIDIA's PyPI package), and adds `atse` to your user PATH. Everything lives in one folder
# (default %LOCALAPPDATA%\atse; models go to %USERPROFILE%\.atse). Uninstall: delete that folder (and the Start menu
# shortcut with -App).
#
# Options: -App (desktop app: ATSE.exe in the Start menu, atse:// links; -DesktopShortcut adds one on the desktop), -Version v0.1.0 (a given release), -Dir <folder> (the app),
# -ModelsDir <folder> (where models go, e.g. D:\AI\models; big models need tens of GB; change later: atse config).
param(
    [switch]$App,
    [switch]$DesktopShortcut,                        # with -App: an ATSE Local shortcut on the desktop too
    [string]$Version = "latest",
    [string]$Dir = "",
    [string]$ModelsDir = "",
    [string]$Wheel = ""                              # a local wheel instead of the release (testing)
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"            # Invoke-WebRequest is much faster without the progress bar
$Repo = "atse-ai/ATSE"
if (-not $Dir) { $Dir = if ($env:ATSE_INSTALL_DIR) { $env:ATSE_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "atse" } }
$Bin = Join-Path $Dir "bin"
$Venv = Join-Path $Dir "venv"

function Say($m) { Write-Host "  $m" }
function Fail($m) { Write-Host "  error: $m" -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "  ATSE installer" -ForegroundColor Cyan
if (-not [Environment]::Is64BitOperatingSystem) { Fail "64-bit Windows is needed" }

# ---- GPU check (a warning only: the app still installs and explains what it found)
# the CUDA engine: GTX 16 / RTX 20 (compute capability 7.5) and newer; every other GPU: the any-GPU engine, no 1 GB of NVIDIA libraries
$cuda = $false
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    $caps = @(& nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null)
    foreach ($x in $caps) {
        $v = 0.0
        if (-not [double]::TryParse("$x".Trim(), [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$v) -or $v -ge 7.5) { $cuda = $true }
    }
}
if ($cuda) {
    $drv = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
    $gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
    Say "GPU: $gpu, driver $drv"
    if ($drv -and [int]($drv.Split(".")[0]) -lt 580) {
        Write-Host "  warning: driver $drv is older than 580; update it from nvidia.com for the CUDA engine" -ForegroundColor Yellow
    }
} else {
    $names = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name }) -join ", "
    Say "GPU: $(if ($names) { $names } else { 'none found' }); using the any-GPU engine (AMD, Intel, older NVIDIA cards)"
}

# ---- the release wheel
if ($Wheel) {
    $asset = [pscustomobject]@{ browser_download_url = "file:///" + ((Resolve-Path $Wheel).Path -replace "\\", "/"); name = (Split-Path $Wheel -Leaf) }
    $rel = [pscustomobject]@{ tag_name = "(local wheel)" }
} else {
$api = if ($Version -eq "latest") { "https://api.github.com/repos/$Repo/releases/latest" } else { "https://api.github.com/repos/$Repo/releases/tags/$Version" }
try { $rel = Invoke-RestMethod -Uri $api -Headers @{ "User-Agent" = "atse-installer" } }
catch {
    # the API allows 60 requests an hour per address (shared offices, schools): read the web page instead
    $rel = $null
    try {
        $page = "https://github.com/$Repo/releases"
        $tag = $Version
        if ($tag -eq "latest") {
            $html = (Invoke-WebRequest -UseBasicParsing -Uri "$page/latest").Content
            $tag = [regex]::Match($html, "releases/expanded_assets/(v[0-9A-Za-z.\-]+)").Groups[1].Value
        }
        $html = (Invoke-WebRequest -UseBasicParsing -Uri "$page/expanded_assets/$tag").Content
        $files = [regex]::Matches($html, [regex]::Escape($Repo) + "/releases/download/[^`"]+\.whl") | ForEach-Object { $_.Value } | Select-Object -Unique
        if ($files) {
            $rel = [pscustomobject]@{ tag_name = $tag; assets = @($files | ForEach-Object {
                [pscustomobject]@{ name = ($_ -split "/")[-1]; browser_download_url = "https://github.com/$_" } }) }
        }
    } catch { }
    if (-not $rel) { Fail "no ATSE release found ($Version), or github.com cannot be reached: github.com/$Repo/releases" }
}
$asset = $rel.assets | Where-Object { $_.name -like "atse-*-cp312-*win_amd64.whl" } | Select-Object -First 1
if (-not $asset) { Fail "release $($rel.tag_name) has no Windows wheel" }
}
Say "ATSE $($rel.tag_name)"

# ---- uv
New-Item -ItemType Directory -Force -Path $Bin | Out-Null
$uv = Join-Path $Bin "uv.exe"
if (-not (Test-Path $uv)) {
    Say "downloading uv"
    $zip = Join-Path $env:TEMP "uv-atse.zip"
    Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    $tmp = Join-Path $env:TEMP "uv-atse"
    Expand-Archive -Path $zip -DestinationPath $tmp -Force
    Copy-Item (Get-ChildItem $tmp -Recurse -Filter uv.exe | Select-Object -First 1).FullName $uv
    Remove-Item $zip, $tmp -Recurse -Force
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Dir "python"
$env:UV_CACHE_DIR = Join-Path $Dir "cache"

# ---- environment and packages
Say "Python 3.12 environment"
& $uv venv --quiet --python 3.12 --allow-existing $Venv
if ($LASTEXITCODE -ne 0) { Fail "could not create the Python environment" }
$extras = "local" + $(if ($cuda) { ",cuda" }) + $(if ($App) { ",app" })
Say "installing ATSE ($(if ($cuda) { 'about 1 GB with NVIDIA cuBLAS; ' })resumes from the cache when run again)"
& $uv pip install --quiet --python (Join-Path $Venv "Scripts\python.exe") "atse[$extras] @ $($asset.browser_download_url)" "tokenizers<1"   # tokenizers 1.0 (12-15) dropped functions that releases up to 0.1.7 call
if ($LASTEXITCODE -ne 0) { Fail "the install failed (see above)" }

# ---- launchers on PATH (only atse / atse-local, not the environment's python)
foreach ($n in "atse", "atse-local") {
    Set-Content -Path (Join-Path $Bin "$n.cmd") -Encoding ASCII -Value "@`"$Venv\Scripts\$n.exe`" %*"
}
$path = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not (($path -split ";") -contains $Bin)) {
    [Environment]::SetEnvironmentVariable("Path", (($path.TrimEnd(";") + ";" + $Bin).TrimStart(";")), "User")
    Say "added $Bin to your PATH"
}
$env:Path = "$Bin;$env:Path"

if ($App) {
    # 0.1.6: ATSE.exe (the desktop program, its icon) in the Start menu, atse:// links; older wheels: pythonw
    $exe = Join-Path $Venv "Lib\site-packages\atse_local\app\bin\ATSE.exe"
    if (Test-Path $exe) {
        $flags = @("desktop", "install") + $(if ($DesktopShortcut) { @("--desktop-shortcut") } else { @() })
        & (Join-Path $Venv "Scripts\atse-local.exe") @flags | ForEach-Object { Say $_ }
        if ($LASTEXITCODE -ne 0) { Fail "could not add ATSE to the Start menu" }
    } else {
        $lnk = Join-Path ([Environment]::GetFolderPath("Programs")) "ATSE Local.lnk"
        $s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
        $s.TargetPath = Join-Path $Venv "Scripts\pythonw.exe"
        $s.Arguments = "-m atse_local app"
        $s.Description = "ATSE Local: run models on this PC"
        $s.Save()
        Say "Start menu: ATSE Local"
    }
}

# ---- the models folder (saved in the settings file, as `atse config models-dir` does)
if ($ModelsDir) {
    $py = Join-Path $Venv "Scripts\python.exe"
    $code = "import json,os,sys;d=os.path.abspath(os.path.expanduser(sys.argv[1]));os.makedirs(d,exist_ok=True);" +
            "h=os.path.abspath(os.environ.get('ATSE_HOME') or os.path.join(os.path.expanduser('~'),'.atse'));" +
            "os.makedirs(h,exist_ok=True);p=os.path.join(h,'config.json');" +
            "c=json.load(open(p,encoding='utf-8')) if os.path.exists(p) else {};c['models_dir']=d;" +
            "json.dump(c,open(p,'w',encoding='utf-8'),indent=1);print(d)"
    $md = & $py -c $code $ModelsDir
    if ($LASTEXITCODE -ne 0) { Fail "cannot use $ModelsDir as the models folder" }
    Say "models folder: $md"
}

Write-Host ""
Write-Host "  Done. Open a new terminal and type:  atse" -ForegroundColor Green
if ($App) {
    Write-Host "  The desktop app: Start menu > ATSE Local (or: atse app)" -ForegroundColor Green
    Write-Host "  In the browser instead: atse app --port 8800 --browser" -ForegroundColor Green
}
Write-Host ""
