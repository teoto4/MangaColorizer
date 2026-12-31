@echo off
setlocal
set "GROK_HOME=%LOCALAPPDATA%\MangaColorizer\GrokState"
set "XAI_API_KEY="
set "GROK_API_KEY="
set "GROK_CLIENT=%~dp0engine\grok\bin\grok.exe"
if not exist "%GROK_CLIENT%" (
  echo Install Grok Build first. See AI_PROVIDERS.md
  pause
  exit /b 1
)
if not exist "%LOCALAPPDATA%\MangaColorizer\Chat" mkdir "%LOCALAPPDATA%\MangaColorizer\Chat"
cd /d "%LOCALAPPDATA%\MangaColorizer\Chat" || exit /b 1
echo Type /model to see models and /effort to adjust reasoning.
"%GROK_CLIENT%" --no-auto-update
if errorlevel 1 pause
