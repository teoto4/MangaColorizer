@echo off
cd /d "%~dp0"
engine\python\python.exe -X utf8 engine\guide.py
if errorlevel 1 pause
