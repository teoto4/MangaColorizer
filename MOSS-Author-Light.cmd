@echo off
setlocal
cd /d "%~dp0"
title MOSS Author 02.7 - Light Preview
engine\python\python.exe -B -u -X utf8 tools\moss_book.py --pick --scan-light --garment-memory
if errorlevel 1 pause
