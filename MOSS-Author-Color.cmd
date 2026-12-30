@echo off
setlocal
cd /d "%~dp0"
title MangaColorizer - Original + Remake
if not "%~1"=="" goto cli
call Start.cmd
exit /b
:cli
engine\python\python.exe -B -u -X utf8 tools\moss_editions.py %*
exit /b %errorlevel%
