@echo off
setlocal
set "OPENGAZE_PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%OPENGAZE_PYTHON%" (
  echo OpenGaze virtual environment was not found.
  echo Expected: %OPENGAZE_PYTHON%
  echo Create it with Python 3.11 or 3.12 and install the project first.
  exit /b 1
)

"%OPENGAZE_PYTHON%" -m eyetracker %*
exit /b %errorlevel%
