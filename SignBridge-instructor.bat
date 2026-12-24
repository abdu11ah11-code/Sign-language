@echo off
REM signBRIDGE with the 3D instructor, on its own port (8599) so that it can run next to the other copy.
cd /d "%~dp0"
set "PY=python"
if exist "..\sign_bridge_v0.2_fixed\sign_bridge\.venv\Scripts\python.exe" set "PY=..\sign_bridge_v0.2_fixed\sign_bridge\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "PYTHONPATH=%~dp0src"
set "PYTHONDONTWRITEBYTECODE=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
echo Opening http://localhost:8599  (close this window to stop the app)
"%PY%" -m streamlit run src\sign_bridge\ui\app.py --server.port 8599 --server.address localhost
pause
