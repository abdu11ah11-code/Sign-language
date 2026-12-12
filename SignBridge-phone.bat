@echo off
REM SignBridge for phone and PC: the AI runs on this laptop, the phone uses its own camera.
REM First time only: winget install Cloudflare.cloudflared   (gives the phone a secure link)
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python -c "import uvicorn, websockets" 2>nul || python -m pip install "uvicorn>=0.30" "websockets>=12"
set PYTHONPATH=%~dp0src;%PYTHONPATH%
python -m sign_bridge.web.server --phone
pause
