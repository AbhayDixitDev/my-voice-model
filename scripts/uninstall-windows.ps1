# Remove My Voice (keeps nothing; generated audio in the install folder is deleted too).
$dst = Join-Path $env:LOCALAPPDATA 'Programs\MyVoice'
Get-Process myvoice, omnivoice-tts* -ErrorAction SilentlyContinue | Stop-Process -Force
$startMenu = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
$desktop = [Environment]::GetFolderPath('Desktop')
Remove-Item "$startMenu\My Voice*.lnk", "$desktop\My Voice*.lnk" -ErrorAction SilentlyContinue
Remove-Item $dst -Recurse -Force -ErrorAction SilentlyContinue
"My Voice removed. (Firewall rule 'My Voice (port 5050)', if added, can be removed in Windows Defender Firewall.)"
