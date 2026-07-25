@echo off
title Remove stale aspm_mini from the library repo
cd /d "%~dp0"

echo.
echo  ============================================================
echo   CLEANUP - remove the stale aspm_mini copy
echo  ============================================================
echo.
echo   This folder is a duplicate of Paranoid Penguin sitting
echo   inside your Python library repo. It is what leaked
echo   grade.json to GitHub.
echo.
echo   The real, patched Paranoid Penguin lives here:
echo       D:\Users\angie\Desktop\paranoid-penguin
echo.
echo   THIS WILL:
echo     1. Untrack  aspm_mini  from the AbleVLabs git repo
echo     2. DELETE   D:\AbleVLabs\aspm_mini  from your disk
echo        (including old scan results - you said that's fine)
echo     3. Commit and push the removal to GitHub
echo.
echo   Your PyPI package is NOT affected (aspm_mini was never
echo   shipped in the wheel).
echo.
echo  ------------------------------------------------------------
echo   Close this window now if you changed your mind.
echo  ------------------------------------------------------------
pause

echo.
echo [1/4] Untracking aspm_mini from git...
git rm -r --cached aspm_mini

echo.
echo [2/4] Deleting the folder from disk...
if exist "aspm_mini" rmdir /s /q "aspm_mini"

echo.
echo [3/4] Recording the change...
git add -A
git commit -m "Remove stale aspm_mini duplicate (project lives in its own folder)"

echo.
echo [4/4] Pushing to GitHub...
git push

echo.
echo  ============================================================
if exist "aspm_mini" (
  echo   NOTE: the folder is still on disk. Scroll up for the error.
) else (
  echo   DONE. aspm_mini is gone from the repo and from your disk.
  echo.
  echo   Your library repo now holds only: ablevlabs, tests, docs.
  echo   Paranoid Penguin lives on your Desktop, fully patched.
  echo.
  echo   You can delete this Cleanup-AspmMini.bat file now.
)
echo  ============================================================
echo.
pause
