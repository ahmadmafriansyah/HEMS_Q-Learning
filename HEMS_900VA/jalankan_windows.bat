@echo off
setlocal
cd /d "%~dp0"
set "HEMS_PYTHON=C:\Python\WPy64-3.13.12.0\python\python.exe"
if not exist "%HEMS_PYTHON%" (
    echo Python tidak ditemukan. Sesuaikan HEMS_PYTHON dengan lokasi WinPython Anda.
    pause
    exit /b 1
)
"%HEMS_PYTHON%" -m streamlit run "%~dp0app.py"
pause
