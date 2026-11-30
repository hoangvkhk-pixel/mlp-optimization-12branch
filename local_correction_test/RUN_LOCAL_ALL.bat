@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETUP_ENV.bat"
if errorlevel 1 goto failed
"%PYTHON_EXE%" run_local_refine.py
if errorlevel 1 goto failed
echo ALL DONE
if not defined NO_PAUSE pause
exit /b 0
:failed
echo FAILED. Call this file again to continue.
if not defined NO_PAUSE pause
exit /b 1
