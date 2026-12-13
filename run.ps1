# 一键启动：激活虚拟环境并运行 Web 服务
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$env:PYTHONPATH = Join-Path $root "app"
Write-Host "启动 垃圾识别系统  ->  http://127.0.0.1:8000" -ForegroundColor Green
& $py -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir (Join-Path $root "app")
