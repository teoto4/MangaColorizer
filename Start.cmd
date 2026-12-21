@echo off
cd /d "%~dp0"
engine\python\python.exe -X utf8 engine\paint.py %*
if errorlevel 1 (
    echo Error - see Logs\flux.log or try engine\Fast.cmd
) else (
    echo Optional color corrections: open Fix.cmd
)
pause
