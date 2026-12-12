@echo off
setlocal
if not defined LOCALAPPDATA set "LOCALAPPDATA=%USERPROFILE%\AppData\Local"

set "NATIVE_PY=D:\venvs\scinote\Scripts\python.exe"
if not exist "%NATIVE_PY%" set "NATIVE_PY=%USERPROFILE%\venvs\scinote\Scripts\python.exe"
if defined L2T_PYTHON if exist "%L2T_PYTHON%" set "NATIVE_PY=%L2T_PYTHON%"
for %%I in ("%NATIVE_PY%") do set "NATIVE_PYW=%%~dpIpythonw.exe"
if exist "%~dp0..\tools\bin" set "PATH=%~dp0..\tools\bin;%PATH%"
if not defined HF_HOME if exist "D:\venvs\cache\huggingface" set "HF_HOME=D:\venvs\cache\huggingface"
if not defined ASR_PY if exist "D:\venvs\asr\Scripts\python.exe" set "ASR_PY=D:\venvs\asr\Scripts\python.exe"
if exist "%NATIVE_PY%" (
  "%NATIVE_PY%" -c "import webview" >nul 2>&1
  if not errorlevel 1 (
    if exist "%NATIVE_PYW%" (
      start "" "%NATIVE_PYW%" "%~dp0launch_client.py" %*
      exit /b 0
    )
    "%NATIVE_PY%" "%~dp0launch_client.py" %*
    exit /b %errorlevel%
  )
)

set "VENV_PYW=%LOCALAPPDATA%\Lecture2TeX\venv\Scripts\pythonw.exe"
set "VENV_PY=%LOCALAPPDATA%\Lecture2TeX\venv\Scripts\python.exe"

if not exist "%VENV_PY%" goto try_system
"%VENV_PY%" -c "import webview" >nul 2>&1
if errorlevel 1 goto try_system
if exist "%VENV_PYW%" (
  start "" "%VENV_PYW%" "%~dp0launch_client.py" %*
  exit /b 0
)
"%VENV_PY%" "%~dp0launch_client.py" %*
exit /b %errorlevel%

:try_system
python -c "import webview" >nul 2>&1
if errorlevel 1 goto missing
where pythonw >nul 2>&1
if not errorlevel 1 (
  start "" pythonw "%~dp0launch_client.py" %*
  exit /b 0
)
python "%~dp0launch_client.py" %*
exit /b %errorlevel%

:missing
echo [Lecture2TeX] pywebview is not installed. Please run client\setup_client.bat first.
pause
exit /b 1
