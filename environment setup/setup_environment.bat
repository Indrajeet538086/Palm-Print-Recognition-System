@echo off
rem One-click setup (Windows). Needs any Python 3.8+ to start; it fetches 3.11 itself if needed.
cd /d "%~dp0"
where py >nul 2>nul && (py -3 setup_environment.py %* & goto :done)
where python >nul 2>nul && (python setup_environment.py %* & goto :done)
echo Python was not found. Install Python 3 from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) and run this file again.
:done
pause
