@echo off
call "E:\VS2022BT\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "PATH=E:\VS2022BT\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;E:\VS2022BT\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;%PATH%"
cmake -S "d:\Desktop\New folder (8)\Research_Portfolio_v12_Constructive\basalt_v12_engine" -B "d:\Desktop\New folder (8)\Research_Portfolio_v12_Constructive\basalt_v12_engine\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=120
if errorlevel 1 exit /b 2
cmake --build "d:\Desktop\New folder (8)\Research_Portfolio_v12_Constructive\basalt_v12_engine\build" --target basalt cvec_parity -j 8
exit /b %ERRORLEVEL%
