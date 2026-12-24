@echo off
rem Starts the dashboard. To use a certain Python, set PY to its full path first.
setlocal
pushd "%~dp0"
if not exist "fireline\server.py" (
  echo The other Fireline files are not here. Extract the WHOLE zip into a folder first,
  echo then open that folder and double-click run_fireline.bat again.
  pause
  exit /b 1
)
if defined PY set "PY=%PY:"=%"
set "GOOD="
set "BARE="
for %%p in ("%PY%" ".venv\Scripts\python.exe" "%USERPROFILE%\OotyHacks\.venv\Scripts\python.exe" "python" "py" "python3") do if not defined GOOD call "%%~p" -c "import sys,importlib.util as u;sys.exit(sys.version_info<(3,12) or None in [u.find_spec(m) for m in 'numpy pandas pyarrow scipy sklearn joblib torch'.split()])" >nul 2>nul && set "GOOD=%%~p"
if not defined GOOD for %%p in ("%PY%" "python" "py" "python3") do if not defined BARE call "%%~p" -c "import sys;sys.exit(sys.version_info<(3,12))" >nul 2>nul && set "BARE=%%~p"
if not defined GOOD if not defined BARE (
  echo Fireline needs Python 3.12 or newer, and none was found on this computer.
  echo 1. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  echo 2. Double-click run_fireline.bat again. It will say which packages to install.
  pause
  exit /b 1
)
if not defined GOOD set "GOOD=%BARE%"
call "%GOOD%" -m fireline.server %*
set "CODE=%ERRORLEVEL%"
pause
exit /b %CODE%
