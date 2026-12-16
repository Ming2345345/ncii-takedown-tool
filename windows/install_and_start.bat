@echo off
rem Keep this file ASCII only; all messages are in windows\install_windows.ps1
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_windows.ps1"
if errorlevel 1 pause
