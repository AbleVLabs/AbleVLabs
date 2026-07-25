@echo off
REM Runs quietly in the background for the weekly scheduled task.
cd /d "%~dp0"
python run_me.py >> weekly_scan.log 2>&1
