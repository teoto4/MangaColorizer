@echo off
setlocal
cd /d "%~dp0"
title MOSS Author 02.8 - Print Palette
engine\python\python.exe -B -u -X utf8 tools\moss_book.py --pick --scan-light --garment-memory --print-palette
if errorlevel 1 pause
