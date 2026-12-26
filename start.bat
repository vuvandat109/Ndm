@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
if not exist .venv\Scripts\python.exe goto error
if not exist .venv\ready-v4 (
 .venv\Scripts\python.exe -m pip install -r requirements.txt
 if errorlevel 1 goto error
 echo ok>.venv\ready-v4
)
.venv\Scripts\python.exe get_encoders.py
if errorlevel 1 goto error
start "" powershell -NoProfile -Command "for ($i=0;$i -lt 90;$i++) {try {Invoke-WebRequest http://127.0.0.1:8000 -UseBasicParsing -ErrorAction Stop | Out-Null; Start-Process http://127.0.0.1:8000; break} catch {Start-Sleep 1}}"
.venv\Scripts\python.exe app.py
pause
exit /b
:error
echo Install Python 3.12 x64 and check your network.
pause
