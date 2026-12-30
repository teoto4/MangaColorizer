$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$target = (Resolve-Path -LiteralPath (Join-Path $root 'Manga Fix.cmd')).Path
$desktop = [Environment]::GetFolderPath('Desktop')
$file = Join-Path $desktop 'Manga Fix.lnk'
$icon = Join-Path $env:LOCALAPPDATA 'MangaColorizer\MangaColorizer.ico'
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($file)
if ((Test-Path -LiteralPath $file) -and $link.TargetPath -ne $target) {
    throw 'Manga Fix.lnk already points to another application.'
}
$link.TargetPath = $target
$link.WorkingDirectory = $root
$link.Description = 'Manga Fix 3.0 - Original + Remake'
if (Test-Path -LiteralPath $icon) { $link.IconLocation = "$icon,0" }
$link.WindowStyle = 7
$link.Save()
if ($shell.CreateShortcut($file).TargetPath -ne $target) { throw 'Shortcut verification failed.' }
Write-Output $file
