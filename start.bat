@echo off
setlocal EnableExtensions
cd /d "%~dp0" || exit /b 1

set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [error] .venv was not found. Run initial_setting.bat first.
    pause
    exit /b 1
)

REM Keep temporary files inside the project folder.
if not exist ".runtime\temp" mkdir ".runtime\temp"
set "TEMP=%CD%\.runtime\temp"
set "TMP=%CD%\.runtime\temp"

"%PYTHON_EXE%" -X utf8 app\server.py
if errorlevel 1 pause
