@echo off
setlocal
set "project=%~dp0"
if not exist "%project%dsp\Scripts\python.exe" set "project=%USERPROFILE%\PycharmProjects\multi-agent-search\"
cd /d "%project%" || goto failed
set "url=http://127.0.0.1:8765"
call :healthy && goto show
if not exist "dsp\Scripts\python.exe" goto failed
if not exist "outputs\w6" mkdir "outputs\w6"
start "Data Workbench" /b "dsp\Scripts\python.exe" -B showcase.py > "outputs\w6\showcase_server.log" 2>&1
for /L %%i in (1,1,30) do (
    call :healthy && goto show
    timeout /t 1 /nobreak >nul
)
:failed
echo Workbench unavailable. Check your project, port 8765 and outputs\w6\showcase_server.log.
pause
exit /b 1
:healthy
curl.exe --noproxy "*" -fsS --max-time 2 "%url%/health" 2>nul | findstr /x /c:"multi-agent-search/workbench-v2" >nul
exit /b %errorlevel%
:show
start "" "%url%/"
exit /b 0
