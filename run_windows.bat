@echo off
REM No-exe option: installs once, then opens the app. Needs Python 3.10-3.12 from python.org.
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
  call .venv\Scripts\activate
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
python launcher.py
