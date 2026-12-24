@echo off
setlocal
title MOSS-Image setup
set "PY="
set "COMFY="
for %%D in ("." ".." "..\.." "..\..\..") do call :look "%~dp0%%~D"
if defined PY goto run
if defined MOSS_SETUP_NO_PAUSE goto run
set /p "COMFY=Drag your ComfyUI folder here and press Enter: "
if not defined COMFY goto run
set "COMFY=%COMFY:"=%"
call :look "%COMFY%"
call :look "%COMFY%\.."
:run
if not defined PY set "PY=python"
if defined COMFY (
  "%PY%" "%~dp0install.py" --comfy "%COMFY%" %*
) else (
  "%PY%" "%~dp0install.py" %*
)
if errorlevel 9009 echo Python was not found. Move this folder into your ComfyUI folder and run install.bat again.
echo.
if not defined MOSS_SETUP_NO_PAUSE pause
exit /b

:look
for %%P in ("python_embeded" ".venv\Scripts" "venv\Scripts") do if not defined PY if exist "%~1\%%~P\python.exe" set "PY=%~1\%%~P\python.exe"
exit /b
