@echo off
echo Starting Halluci Backend API...
cd /d "%~dp0\backend"
call python main.py
pause
