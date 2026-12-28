@echo off
setlocal
cd /d "%~dp0"
"engine\python\python.exe" -B -X utf8 "tools\translate.py" %*
if errorlevel 1 (
  pause
  exit /b 1
)
endlocal
