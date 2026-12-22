@echo off
setlocal
pushd "%~dp0" || exit /b 1
where py >nul 2>nul
if errorlevel 1 (
  python app.py
) else (
  py -3 app.py
)
if errorlevel 1 pause
popd
