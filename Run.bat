@echo off
setlocal EnableExtensions DisableDelayedExpansion
title PowerVerse
pushd "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
set "STAMP=.venv\powerverse-installed.txt"
set "CHECK=import sys, struct; sys.exit(0 if sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8 else 1)"
if not exist "main.py" goto missing
if not exist "requirements.txt" goto missing
if exist "%PY%" goto existing

echo Setting up PowerVerse for this folder...
py -3.12 -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto launcher
python -c "%CHECK%" >nul 2>&1
if errorlevel 1 goto needpython
python -m venv .venv
if errorlevel 1 goto setupfailed
goto install

:launcher
py -3.12 -m venv .venv
if errorlevel 1 goto setupfailed
goto install

:existing
"%PY%" -c "%CHECK%" >nul 2>&1
if errorlevel 1 goto wrongenv
if not exist "%STAMP%" goto install
"%SystemRoot%\System32\fc.exe" /b "requirements.txt" "%STAMP%" >nul 2>&1
if not errorlevel 1 goto startapp

:install
echo Installing required packages. The first download can take a few minutes.
"%PY%" -m pip install --disable-pip-version-check -r "requirements.txt"
if errorlevel 1 goto setupfailed
copy /y "requirements.txt" "%STAMP%" >nul
if errorlevel 1 goto setupfailed

:startapp
echo Opening the camera. Press I for the gesture guide or Q to quit.
"%PY%" "main.py" --camera 0
if errorlevel 1 goto appfailed
popd
exit /b 0

:missing
echo Extract the full project ZIP. Keep Run.bat beside main.py and requirements.txt.
goto failed

:needpython
echo PowerVerse needs 64-bit Python 3.12. Install it with the Python launcher.
echo Then double-click Run.bat again.
goto failed

:wrongenv
echo This folder's .venv does not have a working 64-bit Python 3.12.
echo Keep your files and try a freshly extracted copy of PowerVerse.
goto failed

:setupfailed
echo Setup did not finish. Check the error above and your internet connection.
echo Double-click Run.bat to retry.
goto failed

:appfailed
echo PowerVerse stopped. Check the error above and close other camera apps.
echo To test without a camera, run .venv\Scripts\python.exe main.py --demo

:failed
popd
pause
exit /b 1
