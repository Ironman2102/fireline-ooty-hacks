@echo off
rem Rebuilds every result from the organisers' raw files. Set PY to your Python if needed.
cd /d "%~dp0"
if "%PY%"=="" set PY=%USERPROFILE%\OotyHacks\.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
"%PY%" -m fireline.preprocess || exit /b 1
"%PY%" -m fireline.ignition || exit /b 1
"%PY%" -m fireline.risk || exit /b 1
"%PY%" -m fireline.blackout || exit /b 1
rem The trained correction is saved in models\corrector.pt. Making its 1,360 training fires takes about 2 hours, so it is not repeated here.
"%PY%" -m fireline.train_rule 12 || exit /b 1
"%PY%" -m fireline.compare prompt 12 || exit /b 1
for %%c in (wind_reversal late_60min two_fires treatment_70pct everything_hard) do "%PY%" -m fireline.compare %%c 8 || exit /b 1
"%PY%" -m fireline.compare new_places 24 || exit /b 1
"%PY%" -m fireline.limits || exit /b 1
"%PY%" -m fireline.stress 12 || exit /b 1
"%PY%" -m fireline.standby || exit /b 1
rem The Adaption step needs internet, a key and credits, so it is not repeated here. Its results are saved in the adaption folder.
"%PY%" -m fireline.message_model full || exit /b 1
if not exist web\data mkdir web\data
"%PY%" -m fireline.story static || exit /b 1
for %%s in (CAL01 BLIND01 BLIND02) do "%PY%" -m fireline.story %%s || exit /b 1
"%PY%" -m fireline.register || exit /b 1
"%PY%" -m pytest -q tests
