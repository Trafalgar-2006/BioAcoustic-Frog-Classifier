@echo off
title BioAcoustic Classifier - Predict
echo.
echo  ============================================================
echo   PHASE 2 - Species Prediction
echo   Mohith Akshay 235819090  MIT Bengaluru
echo  ============================================================
echo.
if "%~1"=="" (
    echo  Usage:
    echo    Drag and drop an audio file onto this .bat
    echo    OR run from terminal:
    echo    run_predict.bat path\to\recording.mp3
    echo    run_predict.bat data\raw\
    pause
    exit /b
)
C:\frogenv\Scripts\python.exe phase2_predict.py %*
echo.
pause
