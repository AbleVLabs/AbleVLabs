@echo off
title Paranoid Penguin - Schedule Weekly Scan
cd /d "%~dp0"
echo.
echo   This sets up a WEEKLY automatic security scan (Sundays at 9:00 AM)
echo   so your grade stays current without you remembering to run it.
echo.
echo   It uses Windows Task Scheduler. Nothing leaves your machine.
echo.
pause

schtasks /create /f /tn "ParanoidPenguin Weekly Scan" /sc weekly /d SUN /st 09:00 /tr "\"%~dp0run_weekly.bat\""

if %errorlevel%==0 (
  echo.
  echo   DONE. A scan will now run every Sunday at 9:00 AM.
  echo   To remove it later, run Unschedule-Weekly.bat.
) else (
  echo.
  echo   Could not create the task. Try running this file as administrator.
)
echo.
pause
