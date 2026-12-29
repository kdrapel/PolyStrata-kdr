@echo off
setlocal

set "DIR=%~dp0"
set "STRATA=%DIR%terminal\strata.py"
set "ENGINE=%DIR%build-rocm-win\strata-hy4.exe"
set "PROFILE=%DIR%hy4-gfx1200-IQ2_XXS.json"

if not defined HIP_PATH set "HIP_PATH=D:\AMD\ROCM\build"
set "ROCM_PATH=%HIP_PATH%"
set "HIP_PLATFORM=amd"
set "PATH=%HIP_PATH%\bin;%PATH%"

if not exist "%ENGINE%" (
    echo [ERROR] Built engine not found: %ENGINE%
    echo [ERROR] Run .\build-rocm.ps1 -Targets strata-hy4 -ExtraCMakeArgs "-DSTRATA_BUILD_HY4=ON" first.
    exit /b 1
)

if not exist "%PROFILE%" (
    echo [ERROR] Profile not found: %PROFILE%
    exit /b 1
)

echo [INFO] Starting PolyStrata server (Hy4.1-Flash IQ2_XXS) on http://127.0.0.1:9090 ...
echo [INFO] Engine:  %ENGINE%
echo [INFO] ROCm:    %HIP_PATH%
echo [INFO] Profile: %PROFILE%
echo.

python "%STRATA%" serve --profile "%PROFILE%" --host 127.0.0.1 --port 9090 %*

endlocal
