@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo 未找到虚拟环境 .venv。
  echo 请先按「快速开始.md」第二节安装依赖，或直接运行：
  echo     python -m venv .venv
  echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

echo 启动 垃圾识别系统 ...
echo 浏览器访问： http://127.0.0.1:8000
echo 关闭本窗口即可停止服务。
echo.

start "" http://127.0.0.1:8000
.venv\Scripts\python.exe -m uvicorn main:app --app-dir app --host 127.0.0.1 --port 8000
pause
