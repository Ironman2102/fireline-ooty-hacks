@echo off
rem Rebuilds every result from the organisers' raw files. It replaces the files in data\clean, models, outputs, reports and web\data.
rem Takes well over an hour with an NVIDIA GPU and much longer without one. To use a certain Python, set PY to its full path first.
setlocal
pushd "%~dp0"
if not exist "fireline\server.py" (
  echo The other Fireline files are not here. Extract the WHOLE zip into a folder first,
  echo then open that folder and start run_all.bat again.
  pause
  exit /b 1
)
for %%f in ("17_nilgiris_weather\weather_daily.csv" "02_nasa_firms\modis_2021_India.csv" "02_nasa_firms\modis_2022_India.csv" "02_nasa_firms\modis_2023_India.csv" "02_nasa_firms\modis_2024_India.csv" "04_uci_algeria\Algerian_forest_fires_dataset_UPDATE.csv") do if not exist "..\datasets\%%~f" (
  echo A file is missing: datasets\%%~f
  echo The datasets folder of the zip must stay next to the fireline_commander folder. Extract the whole zip again.
  pause
  exit /b 1
)
if defined PY set "PY=%PY:"=%"
set "GOOD="
for %%p in ("%PY%" ".venv\Scripts\python.exe" "%USERPROFILE%\OotyHacks\.venv\Scripts\python.exe" "python" "py" "python3") do if not defined GOOD call "%%~p" -c "import sys,importlib.util as u;sys.exit(sys.version_info<(3,12) or None in [u.find_spec(m) for m in 'numpy pandas pyarrow scipy sklearn joblib torch lightgbm pytest'.split()])" >nul 2>nul && set "GOOD=%%~p"
if not defined GOOD (
  echo No Python 3.12 or newer with all the packages in requirements.txt was found.
  echo 1. Install Python from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  echo 2. In a command window in this folder: python -m pip install -r requirements.txt
  pause
  exit /b 1
)
set "PY=%GOOD%"
set "STOP=(echo Stopped: the step above failed. Later results were not rebuilt. & pause & exit /b 1)"
if not exist web\data mkdir web\data
call "%PY%" -m fireline.preprocess || %STOP%
call "%PY%" -m fireline.ignition || %STOP%
call "%PY%" -m fireline.risk || %STOP%
call "%PY%" -m fireline.blackout || %STOP%
rem The trained correction is saved in models\corrector.pt. Making its 1,360 training fires takes about 2 hours, so it is not repeated here.
call "%PY%" -m fireline.train_rule 12 || %STOP%
call "%PY%" -m fireline.compare prompt 12 || %STOP%
for %%c in (wind_reversal late_60min two_fires treatment_70pct everything_hard) do call "%PY%" -m fireline.compare %%c 8 || %STOP%
call "%PY%" -m fireline.compare new_places 24 || %STOP%
call "%PY%" -m fireline.limits || %STOP%
call "%PY%" -m fireline.stress 12 || %STOP%
call "%PY%" -m fireline.standby || %STOP%
rem The Adaption step needs internet, a key and credits, so it is not repeated here. Its results are saved in the adaption folder.
call "%PY%" -m fireline.message_model full || %STOP%
rem The app uses the model trained on both rounds of Adaption messages. The step above saves the first-round model, so put ours back.
copy /y models\messages_adaption_v2.joblib models\messages.joblib >nul || %STOP%
call "%PY%" -m fireline.story static || %STOP%
for %%s in (CAL01 BLIND01 BLIND02) do call "%PY%" -m fireline.story %%s || %STOP%
call "%PY%" -m fireline.register || %STOP%
call "%PY%" -m pytest -q tests || %STOP%
echo Every step finished.
pause
