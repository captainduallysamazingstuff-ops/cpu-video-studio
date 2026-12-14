# CPU Video Studio

Pick a photo, describe the motion, get a short video. Runs on CPU only, with 8 GB RAM. No GPU.

## Windows
Download `CPUVideoStudio-Windows.zip` from the Releases page, extract it, run `CPUVideoStudio.exe`.
(Or install Python 3.10-3.12 and double-click `run_windows.bat`.)

1. Choose a photo.
2. Type what should move.
3. Click Make my video.

First run downloads about 7 GB of models and does a one-time setup (a few minutes; briefly uses about 6 GB, so close other programs). Videos are about 1 second, saved to `Videos\CPU Video Studio`. Each video takes a few minutes. "Faster, lower quality" uses a smaller size.

## How it fits in 8 GB
Text and photo encoders are loaded first, reduced to small vectors, and unloaded. Only then is the video model loaded (bfloat16, about 2.6 GB). Peak use is about 4 GB.

Models: epiCRealism + AnimateDiff-Lightning (4 step) + IP-Adapter.
