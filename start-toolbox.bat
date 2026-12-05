@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0runtime\pythonw.exe" (
  set "TCL_LIBRARY=%~dp0runtime\tcl\tcl8.6"
  set "TK_LIBRARY=%~dp0runtime\tcl\tk8.6"
  start "" "%~dp0runtime\pythonw.exe" -B "%~dp0toolbox_app.py"
  exit /b 0
)
if exist "%~dp0.venv\Scripts\pythonw.exe" (
  start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0toolbox_app.py"
  exit /b 0
)
if exist "%~dp0..\tt_fish\.venv\Scripts\pythonw.exe" (
  start "" "%~dp0..\tt_fish\.venv\Scripts\pythonw.exe" "%~dp0toolbox_app.py"
  exit /b 0
)
echo Create .venv and install requirements.txt. See README.md.
pause
