@echo off
setlocal
cd /d "%~dp0"
title Karaoke MIDI Player
if exist ".venv\Scripts\python.exe" goto install
echo Creating the player environment...
py -3.12 -m venv .venv
if errorlevel 1 python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
:install
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
set KARAOKE_BROWSER=1
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo Check the error above. Use 64-bit Python 3.12 with pip.
pause
exit /b 1
