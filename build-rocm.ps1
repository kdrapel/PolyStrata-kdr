<#
.SYNOPSIS
    Build PolyStrata (strata-poly, strata, strata-device) against a local Windows ROCm stack.

.EXAMPLE
    .\build-rocm.ps1
    .\build-rocm.ps1 -Targets strata-poly
    .\build-rocm.ps1 -HipArchs "gfx1200;gfx1201" -Clean
    .\build-rocm.ps1 -Tests -Targets all
#>
[CmdletBinding()]
param(
    [string]$RocmPath = $(if ($env:HIP_PATH) { $env:HIP_PATH } else { "D:\AMD\ROCM\build" }),
    [string]$HipArchs = "gfx1200",
    [string]$BuildDir = "",
    [string[]]$Targets = @("strata-poly", "strata", "strata-device"),
    [switch]$Tests,
    [switch]$BuildSplit,
    [switch]$Portable,
    [switch]$Clean,
    [switch]$SkipRuntimeCopy,
    [int]$Jobs = 0,
    [string]$VcvarsPath = "",
    [string[]]$ExtraCMakeArgs = @()
)

$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($BuildDir)) {
    $BuildDir = Join-Path $RepoRoot "build-rocm-win"
}

# ---- 1. Validate ROCm stack ----
$RocmPath = (Resolve-Path $RocmPath).Path.TrimEnd('\', '/')
$ClangC   = Join-Path $RocmPath "lib\llvm\bin\clang.exe"
$ClangCXX = Join-Path $RocmPath "lib\llvm\bin\clang++.exe"
$Bitcode  = Join-Path $RocmPath "lib\llvm\amdgcn\bitcode"

foreach ($p in @($ClangC, $ClangCXX, $Bitcode)) {
    if (-not (Test-Path $p)) {
        throw "Required ROCm path not found: $p"
    }
}

$RocmF    = $RocmPath -replace '\\', '/'
$ClangCF  = $ClangC   -replace '\\', '/'
$ClangXF  = $ClangCXX -replace '\\', '/'
$BitcodeF = $Bitcode  -replace '\\', '/'

# ---- 2. Locate vcvars64.bat (prefer VS 2022 over VS 18/2026 for clang/HIP <cmath> compatibility) ----
function Find-VcVars64 {
    param([string]$Override)
    if (-not [string]::IsNullOrWhiteSpace($Override)) {
        if (-not (Test-Path $Override)) { throw "vcvars64.bat not found at: $Override" }
        return $Override
    }
    $candidates = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\18\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) {
            $vc = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $vc) { return $vc }
        }
    }
    throw "Visual Studio C++ Build Tools (vcvars64.bat) not found. Pass -VcvarsPath to specify it."
}

function Import-VcVarsEnvironment {
    param([string]$BatchPath)
    $cmdLine = "`"$BatchPath`" >nul && set"
    $output = & cmd.exe /d /s /c $cmdLine
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to initialize MSVC environment from $BatchPath (exit code $LASTEXITCODE)"
    }
    foreach ($line in $output) {
        if ($line -match '^([^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

$vcVars = Find-VcVars64 -Override $VcvarsPath
Write-Host "==> MSVC environment : $vcVars" -ForegroundColor Cyan
Import-VcVarsEnvironment -BatchPath $vcVars

# ---- 3. Configure ROCm environment ----
$env:HIP_PLATFORM        = "amd"
$env:HIP_PATH            = $RocmPath
$env:ROCM_PATH           = $RocmPath
$env:HIP_DEVICE_LIB_PATH = $Bitcode
$env:PATH                = "$RocmPath\bin;$RocmPath\lib\llvm\bin;$env:PATH"

foreach ($tool in @("cmake", "ninja")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' not found on PATH."
    }
}

Write-Host "==> ROCm root        : $RocmPath" -ForegroundColor Cyan
Write-Host "==> HIP archs        : $HipArchs" -ForegroundColor Cyan
Write-Host "==> Build directory  : $BuildDir" -ForegroundColor Cyan
Write-Host "==> Targets          : $($Targets -join ', ')" -ForegroundColor Cyan

# ---- 4. CMake configure ----
$EngineSrc = Join-Path $RepoRoot "engine"
$EngineSrcF = $EngineSrc -replace '\\', '/'
$CacheFile = Join-Path $BuildDir "CMakeCache.txt"
$NinjaFile = Join-Path $BuildDir "build.ninja"

if ($Clean -and (Test-Path $BuildDir)) {
    Write-Host "==> Cleaning CMake cache in $BuildDir" -ForegroundColor Yellow
    Remove-Item -Force -ErrorAction SilentlyContinue $CacheFile, $NinjaFile
}

$needConfigure = -not (Test-Path $NinjaFile)
if (-not $needConfigure -and (Test-Path $CacheFile)) {
    $cacheContent = Get-Content -Raw $CacheFile
    if ($cacheContent -notmatch [regex]::Escape("CMAKE_HOME_DIRECTORY:INTERNAL=$EngineSrcF")) {
        Write-Host "==> Source directory changed; reconfiguring..." -ForegroundColor Yellow
        Remove-Item -Force -ErrorAction SilentlyContinue $CacheFile, $NinjaFile
        $needConfigure = $true
    }
}

if ($needConfigure -or $Clean) {
    $cmakeArgs = @(
        "-G", "Ninja",
        "-S", $EngineSrc,
        "-B", $BuildDir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_HIP=ON",
        "-DSTRATA_ENABLE_CUDA=OFF",
        "-DSTRATA_BUILD_POLY=ON",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_BUILD_TESTS=$(if ($Tests) { 'ON' } else { 'OFF' })",
        "-DSTRATA_BUILD_SPLIT=$(if ($BuildSplit) { 'ON' } else { 'OFF' })",
        "-DSTRATA_PORTABLE=$(if ($Portable) { 'ON' } else { 'OFF' })",
        "-DCMAKE_HIP_ARCHITECTURES=$HipArchs",
        "-DCMAKE_C_COMPILER=$ClangCF",
        "-DCMAKE_CXX_COMPILER=$ClangXF",
        "-DCMAKE_HIP_COMPILER=$ClangXF",
        "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$RocmF",
        "-DCMAKE_PREFIX_PATH=$RocmF",
        "-DCMAKE_HIP_FLAGS=--rocm-path=$RocmF --rocm-device-lib-path=$BitcodeF"
    )
    if ($ExtraCMakeArgs.Count -gt 0) {
        $cmakeArgs += $ExtraCMakeArgs
    }

    Write-Host "==> Configuring with CMake..." -ForegroundColor Green
    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "CMake configure failed (exit code $LASTEXITCODE)"
    }
}

# ---- 5. Build ----
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$buildArgs = @("--build", $BuildDir)
if ($Jobs -gt 0) {
    $buildArgs += @("-j", "$Jobs")
}
if (-not ($Targets.Count -eq 1 -and $Targets[0] -eq "all")) {
    $buildArgs += "--target"
    $buildArgs += $Targets
}

Write-Host "==> Building: cmake $($buildArgs -join ' ')" -ForegroundColor Green
& cmake @buildArgs
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed (exit code $LASTEXITCODE)"
}
$sw.Stop()

# ---- 6. Place ROCm HIP runtime DLLs beside the exes so Windows doesn't pick System32's amdhip64_7.dll ----
if (-not $SkipRuntimeCopy) {
    $rocmBin = Join-Path $RocmPath "bin"
    foreach ($dll in @("amdhip64_7.dll", "amd_comgr.dll", "rocm_kpack.dll")) {
        $srcDll = Join-Path $rocmBin $dll
        if (Test-Path $srcDll) {
            $dstDll = Join-Path $BuildDir $dll
            $needCopy = -not (Test-Path $dstDll) -or
                        ((Get-Item $dstDll).Length -ne (Get-Item $srcDll).Length) -or
                        ((Get-Item $dstDll).LastWriteTimeUtc -lt (Get-Item $srcDll).LastWriteTimeUtc)
            if ($needCopy) {
                Copy-Item -Force $srcDll $dstDll
                Write-Host "==> Copied $dll -> $BuildDir" -ForegroundColor DarkCyan
            }
        }
    }
}

Write-Host ""
Write-Host "==> Build finished in $([math]::Round($sw.Elapsed.TotalSeconds, 1))s" -ForegroundColor Green
foreach ($t in $Targets) {
    if ($t -eq "all") { continue }
    $exe = Join-Path $BuildDir "$t.exe"
    if (Test-Path $exe) {
        $sizeMB = [math]::Round((Get-Item $exe).Length / 1MB, 2)
        Write-Host "    $exe ($sizeMB MB)" -ForegroundColor White
    }
}
