@echo off
setlocal
cd /d "%~dp0"
set "GROK_HOME=%LOCALAPPDATA%\MangaColorizer\GrokState"
set "XAI_API_KEY="
set "GROK_API_KEY="
if not exist "engine\grok\bin\grok.exe" (
  echo Install Grok Build first. See AI_PROVIDERS.md
  pause
  exit /b 1
)
engine\grok\bin\grok.exe --no-auto-update login --oauth
if errorlevel 1 pause
