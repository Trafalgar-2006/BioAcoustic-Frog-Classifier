@echo off
title Phase 1 - GPU BioAcoustic Preprocessor

echo ============================================================
echo   PHASE 1 - GPU-Accelerated Frog Call Preprocessing
echo   Mohith Akshay Duggirala . 235819090 . MIT Bengaluru
echo ============================================================
echo.

:: Quick GPU sanity check before starting
echo [CHECK] Verifying GPU availability ...
C:\frogenv\Scripts\python.exe -c "import torch; cuda=torch.cuda.is_available(); print('  GPU:', torch.cuda.get_device_name(0) if cuda else 'NOT FOUND - will use CPU'); exit(0 if cuda else 1)"
if errorlevel 1 (
    echo.
    echo [WARN] CUDA not detected. Running on CPU - will be slower.
    echo        If you have an NVIDIA GPU, ensure CUDA drivers are up to date.
    echo.
    timeout /t 3 >nul
)

echo.
echo [START] Running Phase 1 preprocessing ...
echo         Resume mode ON - already processed files will be skipped.
echo.

C:\frogenv\Scripts\python.exe phase1_preprocess.py

echo.
if errorlevel 1 (
    echo [FAILED] Phase 1 encountered an error. Check output above.
) else (
    echo [DONE] Phase 1 complete! Check outputs/phase1_summary.csv
    echo        Next step: run run_phase2_train.bat
)
echo.
pause
