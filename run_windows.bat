@echo off
REM One-click launcher for Windows. Double-click this file.
cd /d "%~dp0"
if not exist venv (
  py -m venv venv
)
call venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
echo.
echo Installing Whisper (recommended; safe to ignore if this step fails)...
py -m pip install -r requirements-whisper.txt
echo.
py -m streamlit run app.py
pause
