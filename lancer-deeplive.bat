@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
venv\Scripts\python.exe run.py --execution-provider cuda
pause
