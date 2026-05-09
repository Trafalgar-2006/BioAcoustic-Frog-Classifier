@echo off
title BioAcoustic Classifier - Download Kaggle Dataset
echo.
echo  ============================================================
echo   Kaggle Anuran Dataset Downloader
echo   mehmetbayin/anuran-sound-frogs-or-toads-dataset
echo   Mohith Akshay 235819090  MIT Bengaluru
echo  ============================================================
echo.
echo  OPTIONS:
echo    Normal mode  - copies files to data\raw\  (run Phase 1 after)
echo    Direct mode  - also copies labelled files to data\processed\
echo.
echo  KAGGLE CREDENTIALS needed:
echo    1. Go to https://www.kaggle.com/settings
echo    2. API section - Create New Token - downloads kaggle.json
echo    3. Place kaggle.json at  C:\Users\%USERNAME%\.kaggle\kaggle.json
echo.
set /p mode="Download mode? [1=normal / 2=direct]: "

if "%mode%"=="2" (
    echo.
    echo  Running in DIRECT mode...
    C:\frogenv\Scripts\python.exe download_dataset.py --direct
) else (
    echo.
    echo  Running in NORMAL mode...
    C:\frogenv\Scripts\python.exe download_dataset.py
)
echo.
pause
