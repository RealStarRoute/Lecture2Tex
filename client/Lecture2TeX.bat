@echo off
setlocal
if not defined LOCALAPPDATA set "LOCALAPPDATA=%USERPROFILE%\AppData\Local"
set "CLIENT_PY=%LOCALAPPDATA%\Lecture2TeX\venv\Scripts\python.exe"
if not exist "%CLIENT_PY%" (
  echo Lecture2TeX setup is required. Run setup_client.bat.
  exit /b 1
)
"%CLIENT_PY%" "%~dp0launch_client.py" %*
exit /b %errorlevel%
