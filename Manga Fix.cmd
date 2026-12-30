@echo off
setlocal
cd /d "%~dp0"
engine\python\python.exe -B -u -X utf8 tools\fix_library.py
if errorlevel 1 pause
