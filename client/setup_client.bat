@echo off
setlocal
set "PYTHONUTF8=1"
py -3.12 -V >nul 2>&1
if not errorlevel 1 goto py312
py -3.13 -V >nul 2>&1
if not errorlevel 1 goto py313
python -c "import sys; sys.exit(sys.version_info[:2] not in ((3,12),(3,13)))" >nul 2>&1
if errorlevel 1 (
  echo Install Python 3.12 or 3.13 for Windows x64 first.
  exit /b 1
)
python "%~dp0setup_client.py" %*
exit /b %errorlevel%
:py312
py -3.12 "%~dp0setup_client.py" %*
exit /b %errorlevel%
:py313
py -3.13 "%~dp0setup_client.py" %*
exit /b %errorlevel%
