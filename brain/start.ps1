Set-Location $PSScriptRoot
Write-Host "Starting Pizza Agent Brain on http://localhost:8000..." -ForegroundColor Green
& ".\.venv\Scripts\python.exe" -m uvicorn app.main:app --host localhost --port 8000 --reload

