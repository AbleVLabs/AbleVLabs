@echo off
title Paranoid Penguin - AbleV Labs
cd /d "%~dp0"
echo.
echo   PARANOID PENGUIN  -  by AbleV Labs
echo   "paranoid so you don't have to be"
echo.
echo   A browser window will open in a moment.
echo   Keep THIS window open while you use it. Close it to stop.
echo.
echo   TIP: for the disk-encryption and login checks, close this and
echo        RIGHT-CLICK this file -^> Run as administrator.
echo.
python control_panel.py
echo.
echo   Paranoid Penguin has stopped. You can close this window.
pause
