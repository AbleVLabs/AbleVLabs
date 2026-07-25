@echo off
title Paranoid Penguin - Remove Weekly Scan
schtasks /delete /f /tn "ParanoidPenguin Weekly Scan"
if %errorlevel%==0 (
  echo   The weekly automatic scan has been removed.
) else (
  echo   No weekly scan was scheduled ^(or it needs administrator to remove^).
)
echo.
pause
