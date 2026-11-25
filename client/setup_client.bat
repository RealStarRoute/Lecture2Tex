@echo off
setlocal
if not defined LOCALAPPDATA set "LOCALAPPDATA=%USERPROFILE%\AppData\Local"
set "ENV_DIR=%LOCALAPPDATA%\Lecture2TeX\venv"
where py >nul 2>&1
if errorlevel 1 (
  echo Python launcher not found. Install Python 3.12 or 3.13 for Windows first.
  exit /b 1
)
if not exist "%ENV_DIR%\Scripts\python.exe" (
  py -3 -m venv "%ENV_DIR%"
  if errorlevel 1 exit /b 1
)
"%ENV_DIR%\Scripts\python.exe" -m pip install --timeout 90 --retries 3 pywebview requests
if errorlevel 1 exit /b 1
if /i "%~1"=="--audio" (
  "%ENV_DIR%\Scripts\python.exe" -m pip install --timeout 90 --retries 3 -r "%~dp0requirements.txt"
  if errorlevel 1 exit /b 1
) else (
  echo For audio transcription, also run setup_client.bat --audio.
)
if not exist "%~dp0bin\ffmpeg.exe" (
  where ffmpeg >nul 2>&1
  if errorlevel 1 echo FFmpeg is missing. Audio summary and video remux require FFmpeg on PATH or in client\bin.
)
where pdftotext >nul 2>&1
if errorlevel 1 echo Poppler is missing. Exam-point import needs pdftotext and pdftoppm on PATH.
echo Setup complete. Run Lecture2TeX.bat.
