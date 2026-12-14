@echo off
REM Builds dist\CPUVideoStudio\CPUVideoStudio.exe (Windows, Python 3.10-3.12)
python -m venv .venv || exit /b 1
call .venv\Scripts\activate || exit /b 1
python -m pip install --upgrade pip pyinstaller || exit /b 1
pip install torch --index-url https://download.pytorch.org/whl/cpu || exit /b 1
pip install -r requirements.txt || exit /b 1
pyinstaller --noconfirm --windowed --name CPUVideoStudio --collect-all diffusers --collect-all transformers --collect-all imageio_ffmpeg --collect-all accelerate --hidden-import engine --hidden-import app launcher.py || exit /b 1
echo Done: dist\CPUVideoStudio\CPUVideoStudio.exe
