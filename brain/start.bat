@echo off
cd /d "%~dp0"
echo Starting Pizza Agent Brain...
".venv\Scripts\python.exe" -m uvicorn app.main:app --host localhost --port 8000 --reload --reload-include ".env"
pause

