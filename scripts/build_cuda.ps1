# Configure, build and test the optional CUDA backend on Windows.
# Loads the MSVC x64 environment (vcvars64) and uses the Ninja bundled with
# Visual Studio Build Tools, so no CUDA MSBuild integration is required.
#
#   powershell -ExecutionPolicy Bypass -File scripts\build_cuda.ps1 [-CudaRoot <path>] [-Archs "75-real;120"] [-BuildDir cuda\build_dev]
# -BuildDir builds a separate copy (e.g. while benchmarks load cuda\build\atse_cuda.dll); select it at
# run time with $env:ATSE_CUDA_LIB = "<dir>\atse_cuda.dll".
param(
    [string]$CudaRoot = "",
    [string]$Archs = "",
    [string]$BuildType = "Release",
    [string]$BuildDir = "",
    [switch]$NoTest          # compile only: the self-test at the end uses the graphics card
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "MSVC x64 toolset not found (install Visual Studio Build Tools with C++)." }

if (-not $CudaRoot) {
    # Prefer the newest installed toolkit.
    $base = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA"
    $CudaRoot = Get-ChildItem $base -Directory | Sort-Object { [version]($_.Name.TrimStart('v')) } | Select-Object -Last 1 -ExpandProperty FullName
}
if (-not (Test-Path "$CudaRoot\bin\nvcc.exe")) { throw "nvcc not found under $CudaRoot" }
Write-Host "Using CUDA toolkit: $CudaRoot"

# Import the vcvars64 environment into this PowerShell session.
$envDump = cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set"
foreach ($line in $envDump) {
    if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
}
$env:CUDA_PATH = $CudaRoot
$env:PATH = "$CudaRoot\bin;$env:PATH"

$build = if ($BuildDir) { if ([IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $repo $BuildDir } } else { Join-Path $repo "cuda\build" }
$cfg = @("-S", (Join-Path $repo "cuda"), "-B", $build, "-G", "Ninja",
         "-DCMAKE_BUILD_TYPE=$BuildType", "-DCMAKE_CUDA_COMPILER=$CudaRoot\bin\nvcc.exe",
         "-DCUDAToolkit_ROOT=$CudaRoot")
if ($Archs) { $cfg += "-DATSE_CUDA_ARCHS=$Archs" }
cmake @cfg
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
cmake --build $build
if ($LASTEXITCODE -ne 0) { throw "CUDA build failed" }
if ($NoTest) { Write-Host "Self-test skipped (-NoTest)"; exit 0 }
ctest --test-dir $build --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CUDA tests failed" }
