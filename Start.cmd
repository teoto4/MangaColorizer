@echo off
cd /d "%~dp0"
if not exist "engine\python\python.exe" (
    echo Runtime missing. See FIRST_START.md in the project folder.
    pause
    exit /b 1
)
if not "%~1"=="" goto automatic
engine\python\python.exe -B -u -X utf8 tools\moss_shelf.py
if errorlevel 1 pause
exit /b
:automatic
engine\python\python.exe -X utf8 engine\paint.py %*
if errorlevel 1 (
    echo Error - see Logs\flux.log or try engine\Fast.cmd
) else (
    echo Optional color corrections: open Fix.cmd
)
pause
