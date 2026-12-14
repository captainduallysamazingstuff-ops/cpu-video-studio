@echo off
REM Builds dist\CPUVideoStudio\CPUVideoStudio.exe (Windows, Python 3.10-3.12)
python -m venv .venv || exit /b 1
call .venv\Scripts\activate || exit /b 1
python -m pip install --upgrade pip pyinstaller || exit /b 1
pip install torch --index-url https://download.pytorch.org/whl/cpu || exit /b 1
pip install -r requirements.txt || exit /b 1
pyinstaller --noconfirm --windowed --name CPUVideoStudio --collect-all diffusers --collect-all transformers --collect-all imageio_ffmpeg --collect-all accelerate --collect-all kernels --copy-metadata kernels --copy-metadata requests --copy-metadata tqdm --copy-metadata regex --copy-metadata packaging --copy-metadata filelock --copy-metadata numpy --copy-metadata tokenizers --copy-metadata safetensors --copy-metadata pyyaml --copy-metadata pillow --copy-metadata imageio --copy-metadata imageio-ffmpeg --copy-metadata psutil --recursive-copy-metadata diffusers --recursive-copy-metadata transformers --recursive-copy-metadata accelerate --recursive-copy-metadata huggingface_hub --recursive-copy-metadata torch --add-data unet_motion_config.json;. --hidden-import engine --hidden-import app launcher.py || exit /b 1
echo Done: dist\CPUVideoStudio\CPUVideoStudio.exe
