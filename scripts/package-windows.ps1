# Package the Windows app: dist\MyVoice\ (portable folder) + dist\MyVoice-windows-x64.zip
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\package-windows.ps1 [-SkipBuild]
param([switch]$SkipBuild)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not $SkipBuild) {
    Push-Location myvoice
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    Pop-Location
}

$dist = Join-Path $root 'dist'
$app = Join-Path $dist 'MyVoice'
if (Test-Path $app) { Remove-Item $app -Recurse -Force }
New-Item -ItemType Directory -Force "$app\reference", "$app\engines" | Out-Null

Copy-Item myvoice\target\release\myvoice.exe $app
Copy-Item engines\cuda_worker.py "$app\engines"
Copy-Item reference\alt_1_669.wav, reference\alt_1_669.txt "$app\reference"
Copy-Item scripts\install-windows.ps1, scripts\uninstall-windows.ps1 $app
Copy-Item README.md, docs\PROGRESS.md $app

# Portable config: engine + models come from the VoiceStudio install on the target PC.
$cfg = Get-Content myvoice.json -Raw | ConvertFrom-Json
$cfg.native_exe = '%LOCALAPPDATA%\Programs\VoiceStudio\resources\bin\omnivoice-tts-windows-x86_64.exe'
$cfg.backend = 'auto'
$cfg | ConvertTo-Json | Set-Content "$app\myvoice.json" -Encoding ascii

$zip = Join-Path $dist 'MyVoice-windows-x64.zip'
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path "$app\*" -DestinationPath $zip
"packaged: $zip ($([math]::Round((Get-Item $zip).Length / 1MB, 2)) MB)"
