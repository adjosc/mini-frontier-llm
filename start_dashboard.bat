@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title mini-frontier-llm dashboard

if exist ".venv\Scripts\python.exe" goto have_venv

echo Looking for Python 3.10 or newer...
set "PY="
py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12" && goto found
py -3.13 -c "import sys" >nul 2>&1 && set "PY=py -3.13" && goto found
py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11" && goto found
py -3.14 -c "import sys" >nul 2>&1 && set "PY=py -3.14" && goto found
py -3.10 -c "import sys" >nul 2>&1 && set "PY=py -3.10" && goto found
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" >nul 2>&1 && set "PY=python" && goto found
echo.
echo Python 3.10 or newer was not found on this computer.
echo Install Python 3.12 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" in the installer, then double-click this file again.
pause
exit /b 1

:found
echo Using %PY%
echo Creating a virtual environment in .venv ...
%PY% -m venv .venv
if errorlevel 1 goto venv_failed

:have_venv
".venv\Scripts\python.exe" -c "import torch, numpy" >nul 2>&1
if not errorlevel 1 goto run
echo.
echo Installing PyTorch and NumPy. This happens once and downloads about 200 MB...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto install_failed

:run
echo.
echo Starting the dashboard at http://127.0.0.1:8765 - it opens in your browser.
echo Keep this window open while you use it. Close it to stop the server.
echo.
".venv\Scripts\python.exe" dashboard_server.py --open %*
echo.
echo The dashboard server stopped.
pause
exit /b 0

:venv_failed
echo Could not create the virtual environment. See the messages above.
pause
exit /b 1

:install_failed
echo Installing PyTorch failed. See the messages above. Check your internet connection and try again.
pause
exit /b 1
