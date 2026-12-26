@echo off
cd /d "%~dp0"
engine\python\python.exe -X utf8 engine\guide.py --moss-plus
if errorlevel 1 pause
