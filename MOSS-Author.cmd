@echo off
setlocal
cd /d "%~dp0"
title MOSS Author 02.3
engine\python\python.exe -B -u -X utf8 tools\moss_book.py --pick
if errorlevel 1 pause
