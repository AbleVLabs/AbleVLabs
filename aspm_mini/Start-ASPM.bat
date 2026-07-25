@echo off
title AbleV Labs Security Scanner
cd /d "%~dp0"
echo.
echo   Starting the AbleV Labs Security Scanner...
echo   A browser window will open in a moment.
echo.
echo   Keep THIS window open while you use the scanner.
echo   Close it when you're done to stop.
echo.
python control_panel.py
echo.
echo   The scanner has stopped. You can close this window.
pause