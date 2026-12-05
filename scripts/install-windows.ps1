# Install My Voice for the current user (no admin needed).
#   powershell -ExecutionPolicy Bypass -File install-windows.ps1 [-Phone]
# -Phone also adds a "My Voice (phone access)" shortcut that listens on Wi-Fi and opens a
#        firewall port (asks for admin once).
param([switch]$Phone)
$ErrorActionPreference = 'Stop'
$src = $PSScriptRoot
$dst = Join-Path $env:LOCALAPPDATA 'Programs\MyVoice'

Get-Process myvoice -ErrorAction SilentlyContinue | Stop-Process -Force
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item "$src\*" $dst -Recurse -Force
# keep an existing config (the user's settings) on upgrade
if (Test-Path "$dst\myvoice.json.user") { Copy-Item "$dst\myvoice.json.user" "$dst\myvoice.json" -Force }

$exe = Join-Path $dst 'myvoice.exe'
$voiceStudio = [Environment]::ExpandEnvironmentVariables('%LOCALAPPDATA%\Programs\VoiceStudio\resources\bin\omnivoice-tts-windows-x86_64.exe')
if (-not (Test-Path $voiceStudio)) {
    Write-Warning "VoiceStudio engine not found. Install VoiceStudio (https://github.com/debpalash/VoiceStudio/releases) and download its OmniVoice model first."
}

$shell = New-Object -ComObject WScript.Shell
function New-Shortcut([string]$path, [string]$arguments, [string]$desc) {
    $s = $shell.CreateShortcut($path)
    $s.TargetPath = $exe; $s.Arguments = $arguments; $s.WorkingDirectory = $dst
    $s.Description = $desc; $s.WindowStyle = 7   # start minimised: the app window is the browser
    $s.Save()
}
$startMenu = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
$desktop = [Environment]::GetFolderPath('Desktop')
New-Shortcut "$startMenu\My Voice.lnk" '' 'Text to speech in my own voice'
New-Shortcut "$desktop\My Voice.lnk" '' 'Text to speech in my own voice'

if ($Phone) {
    New-Shortcut "$startMenu\My Voice (phone access).lnk" 'serve --host 0.0.0.0 --open' 'My Voice, reachable from phones on this Wi-Fi'
    New-Shortcut "$desktop\My Voice (phone access).lnk" 'serve --host 0.0.0.0 --open' 'My Voice, reachable from phones on this Wi-Fi'
    $rule = "New-NetFirewallRule -DisplayName 'My Voice (port 5050)' -Direction Inbound -Protocol TCP -LocalPort 5050 -Profile Private -Action Allow"
    Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile', '-Command', $rule -Wait
}

"Installed to $dst"
"Start it from the Start menu or the desktop: 'My Voice'."
