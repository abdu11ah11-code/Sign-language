@echo off
REM SignBridge, the original desktop app (Streamlit).
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
set PYTHONPATH=%~dp0src;%PYTHONPATH%
python -c "from sign_bridge.main import run_app; run_app()"
pause
