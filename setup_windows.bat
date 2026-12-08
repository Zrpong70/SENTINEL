@echo off
setlocal
cd /d "%~dp0"
echo === SENTINEL Alpha 0.6 setup ===
py -3.12 --version
if errorlevel 1 (
  echo Python 3.12 not found. Install Python 3.12 x64 and enable Add Python to PATH.
  pause
  exit /b 1
)
if not exist .venv (
  py -3.12 -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Package installation failed. Check internet connection and Python version.
  pause
  exit /b 1
)
echo Setup complete. Run run_windows.bat
pause
