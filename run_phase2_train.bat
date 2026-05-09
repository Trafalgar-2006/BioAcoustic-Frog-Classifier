@echo off
chcp 65001 >nul
title BioAcoustic Classifier - Phase 2 Training
echo.
echo  ============================================================
echo   PHASE 2 - CNN Training
echo   Mohith Akshay 235819090  MIT Bengaluru
echo  ============================================================
echo.
echo  Run Phase 1 first to generate data\processed\<species>\ folders.
echo.
set PYTHONUTF8=1
C:\frogenv\Scripts\python.exe phase2_train.py %*
echo.
pause
