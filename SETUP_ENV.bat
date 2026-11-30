@echo off
rem Finds a 64-bit Python with the required libraries (.venv of this folder first). Set PYTHON_EXE to force one.
cd /d "%~dp0"
set "AERO_CHECK=import sys, numpy, pandas, scipy, joblib, openpyxl, sklearn, tensorflow, keras, greenlet; assert sys.maxsize > 2**32"
set "PYTHON_OK="
if defined PYTHON_EXE call :try "%PYTHON_EXE%"
if not defined PYTHON_OK if exist "%~dp0.venv\Scripts\python.exe" call :try "%~dp0.venv\Scripts\python.exe"
if not defined PYTHON_OK call :try "C:\ProgramData\Miniconda3\envs\vsppytools\python.exe"
if not defined PYTHON_OK call :try python
if not defined PYTHON_OK call :try py
if not defined PYTHON_OK (
    echo No 64-bit Python with the required libraries was found. Run INSTALL_ENV.bat or INSTALL_ENV_OFFLINE.bat, or set PYTHON_EXE.
    exit /b 1
)
set "PYTHON_EXE=%PYTHON_OK%"
echo Using Python: %PYTHON_EXE%
exit /b 0
:try
"%~1" -c "%AERO_CHECK%" >nul 2>nul
if not errorlevel 1 set "PYTHON_OK=%~1"
exit /b 0
