@echo off
cd /d "%~dp0"
set PY=%USERPROFILE%\OotyHacks\.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
"%PY%" -m fireline.server
pause
