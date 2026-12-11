@echo off
chcp 65001 >nul
setlocal

title 鉴真 - 一键启动

rem 离线演示：若 vendor 中已有预下载权重，指向本地缓存，避免联网下载
if exist "%~dp0..\vendor\torch_cache" set "TORCH_HOME=%~dp0..\vendor\torch_cache"

rem 固定 torchvision 后端：timm 权重托管在 Hugging Face，断网时会卡在连接超时
set "JIANZHEN_BACKEND=torchvision"

echo ============================================
echo   鉴真 · AI 生成图像检测  一键启动
echo ============================================
echo.

echo [1/4] 检查端口占用情况...
netstat -ano | findstr /C:":8001 " | findstr /C:"LISTENING" >nul
if not errorlevel 1 (
    echo [错误] 端口 8001 已被占用，请先关闭占用该端口的进程后重试。
    goto :fail
)
netstat -ano | findstr /C:":8080 " | findstr /C:"LISTENING" >nul
if not errorlevel 1 (
    echo [错误] 端口 8080 已被占用，请先关闭占用该端口的进程后重试。
    goto :fail
)
echo       端口 8001 / 8080 均空闲。
echo.

rem 优先用项目自带虚拟环境，避免系统 python 指向应用商店占位程序
set "PYEXE=%~dp0..\ai\.venv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"

rem 推理服务默认要求模型可用：缺模型会直接启动失败，不再静默进入 mock。
rem 这里显式判断并把选择写在屏幕上——是否以 MOCK 演示模式运行，必须让人看见。
set "MODEL_FILE=%~dp0..\ai\models\detector.joblib"
if exist "%MODEL_FILE%" (
    set "JIANZHEN_REQUIRE_MODEL=1"
    echo [2/4] 启动 Python 推理服务（端口 8001，真实模型）...
) else (
    set "JIANZHEN_MOCK=1"
    echo [2/4] 启动 Python 推理服务（端口 8001，MOCK 演示模式）...
    echo       [警告] 未找到 ai\models\detector.joblib
    echo              本次以 MOCK 演示模式启动：判决结果是占位假数据，页面会打上 MOCK 水印。
    echo              需要真实检测时，请先放置模型包再重新运行本脚本。
)
start "ai" /d "%~dp0..\ai" cmd /k "%PYEXE%" -m uvicorn service.main:app --host 127.0.0.1 --port 8001
echo       已在新窗口启动，模型加载约需 20~30 秒，请稍候...
timeout /t 3 /nobreak >nul
echo.

echo [3/4] 检查 Web 端构建产物...
if not exist "%~dp0..\web\target\jianzhen-web-1.0.0.jar" (
    echo [错误] 未找到 web\target\jianzhen-web-1.0.0.jar
    echo         请先进入 web 目录执行：mvn -DskipTests package
    goto :fail
)
echo       构建产物存在。
echo.

echo [4/4] 启动 Java Web 服务（端口 8080）...
start "web" /d "%~dp0..\web" cmd /k java -jar target\jianzhen-web-1.0.0.jar
echo.

echo 启动完成，访问地址：http://127.0.0.1:8080
echo 提示：关闭两个新开的命令行窗口即可停止对应服务。
echo.
pause
exit /b 0

:fail
echo.
echo 启动已中止，请按上述提示处理后重试。
pause
exit /b 1
