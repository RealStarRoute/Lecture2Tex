@echo off
setlocal
if not defined LOCALAPPDATA set "LOCALAPPDATA=%USERPROFILE%\AppData\Local"
set "VENV_PYW=%LOCALAPPDATA%\Lecture2TeX\venv\Scripts\pythonw.exe"
set "VENV_PY=%LOCALAPPDATA%\Lecture2TeX\venv\Scripts\python.exe"
if exist "%VENV_PYW%" (
  start "" "%VENV_PYW%" "%~dp0launch_client.py" %*
  exit /b 0
)
if exist "%VENV_PY%" (
  "%VENV_PY%" "%~dp0launch_client.py" %*
  exit /b %errorlevel%
)
python -c "import webview" >nul 2>&1
if %errorlevel%==0 (
  where pythonw >nul 2>&1
  if %errorlevel%==0 (
    start "" pythonw "%~dp0launch_client.py" %*
    exit /b 0
  )
  python "%~dp0launch_client.py" %*
  exit /b %errorlevel%
)
echo [Lecture2TeX] Client environment not found. Please run client\setup_client.bat first.
pause
exit /b 1
