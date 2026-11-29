@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo === Capri Windows Installer ===

where uv >nul 2>&1
if errorlevel 1 (
    echo [1/4] Installing uv...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 (
        echo [Error] Failed to install uv.
        pause
        exit /b 1
    )
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
) else (
    echo [1/4] uv is already installed.
)

echo [2/4] Creating .venv with Python 3.12...
uv venv .venv --python 3.12 --clear
if errorlevel 1 (
    echo [Error] Failed to create .venv with Python 3.12.
    pause
    exit /b 1
)

echo [3/4] Installing dependencies from requirements.txt...
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 (
    echo [Error] Failed to install dependencies.
    pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo Created .env from .env.example. Remember to add your GEMINI_API_KEY!
    )
)

echo [4/4] Creating Desktop shortcut (Capri.lnk)...
set "APP_DIR=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$appDir = $env:APP_DIR.TrimEnd('\'); " ^
  "$ws = New-Object -ComObject WScript.Shell; " ^
  "$desktop = [Environment]::GetFolderPath('Desktop'); " ^
  "$sc = $ws.CreateShortcut((Join-Path $desktop 'Capri.lnk')); " ^
  "$sc.TargetPath = 'wscript.exe'; " ^
  "$sc.Arguments = '\"' + (Join-Path $appDir 'Capri.vbs') + '\"'; " ^
  "$sc.WorkingDirectory = $appDir; " ^
  "$sc.Description = 'Capri Desktop Voice Assistant'; " ^
  "$sc.Save()"

if errorlevel 1 (
    echo [Warning] Could not create Desktop shortcut. You can still launch Capri.vbs directly.
) else (
    echo Desktop shortcut created: Capri.lnk
)

echo.
echo Installation complete! Edit .env with your GEMINI_API_KEY, then double-click Capri on your Desktop.
pause
