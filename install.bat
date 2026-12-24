@echo off
setlocal
title MOSS-Image setup
set "HERE=%~dp0"
set "PY="
for %%P in (
  "%HERE%python_embeded\python.exe"
  "%HERE%..\python_embeded\python.exe"
  "%HERE%..\..\..\python_embeded\python.exe"
  "%HERE%.venv\Scripts\python.exe"
  "%HERE%venv\Scripts\python.exe"
  "%HERE%..\..\.venv\Scripts\python.exe"
  "%HERE%..\..\venv\Scripts\python.exe"
) do if not defined PY if exist %%P set "PY=%%~P"
if not defined PY set "PY=python"
"%PY%" "%HERE%install.py" %*
echo.
if not defined MOSS_SETUP_NO_PAUSE pause
