@echo off
setlocal
set "ENGINE_ROOT=%~dp0"
if "%ENGINE_ROOT:~-1%"=="\" set "ENGINE_ROOT=%ENGINE_ROOT:~0,-1%"
set "RELEASE_DIR=%ENGINE_ROOT%\releases\rtx50_sm120"
set "BUILD_DIR=%ENGINE_ROOT%\build_rtx50_sm120"
set "PATH=E:\VS2022BT\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;E:\VS2022BT\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;%PATH%"
call "E:\VS2022BT\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
cd /d "%ENGINE_ROOT%"
if not exist "%RELEASE_DIR%\bin" mkdir "%RELEASE_DIR%\bin"
if not exist "%RELEASE_DIR%\data\profiles" mkdir "%RELEASE_DIR%\data\profiles"
cmake -S "%ENGINE_ROOT%" -B "%BUILD_DIR%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DBASALT_MODELS="qwen4exp;inkling2" ^
  -DBUILD_TESTING=ON ^
  -DCMAKE_CUDA_ARCHITECTURES="120" ^
  -DBASALT_BUILD_FLAVOR="rtx50-sm120" ^
  -DBASALT_RESEARCH_PROBES=OFF ^
  -DBASALT_SHIP_DIR="%RELEASE_DIR:\=/%/bin"
if errorlevel 1 exit /b 2
cmake --build "%BUILD_DIR%" --target basalt narrow_bf16_parity cvec_parity -j 6
if errorlevel 1 exit /b 3
copy /Y "%BUILD_DIR%\narrow_bf16_parity.exe" "%RELEASE_DIR%\bin\narrow_bf16_parity.exe" >nul
copy /Y "%BUILD_DIR%\cvec_parity.exe" "%RELEASE_DIR%\bin\cvec_parity.exe" >nul
xcopy /E /I /Y "%ENGINE_ROOT%\data\profiles\*" "%RELEASE_DIR%\data\profiles\" >nul
echo [OK] rtx50_sm120 release built at %RELEASE_DIR%
exit /b 0
