@echo off
setlocal
set "REVIEW=%~dp0Result\Review-01\Index.html"
if not exist "%REVIEW%" (
  echo Missing local review. See REVIEW_DESK.md to restore it.
  pause
  exit /b 1
)
start "" "%REVIEW%"
