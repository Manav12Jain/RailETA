@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Create .venv with Python 3.11 and install the dependencies as shown in README.md.
  pause
  exit /b 1
)
for %%F in (data\processed\state.parquet models\point.txt models\lower.txt models\upper.txt models\metadata.json models\errors.npz reports\metrics.json) do (
  if not exist "%%F" (
    echo Missing %%F. Follow the rebuild steps in README.md first.
    pause
    exit /b 1
  )
)
if not defined STREAMLIT_SERVER_HEADLESS set "STREAMLIT_SERVER_HEADLESS=false"
"%PY%" -m streamlit run app\dashboard.py --server.address=127.0.0.1
if errorlevel 1 (
  pause
  exit /b 1
)
