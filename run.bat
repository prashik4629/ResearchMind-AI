@echo off
cd /d "%~dp0"
where uv >nul 2>&1
if errorlevel 1 (
  echo uv is not installed. See https://docs.astral.sh/uv/getting-started/installation/
  pause
  exit /b 1
)
if not exist .env (
  copy .env.example .env >nul
  echo Add your Groq API key in the .env file, save it, and close Notepad.
  notepad .env
)
uv run streamlit run streamlit_app.py
if errorlevel 1 pause
