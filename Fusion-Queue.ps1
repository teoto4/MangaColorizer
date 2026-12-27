[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[a-zA-Z0-9_-]+(/[a-zA-Z0-9_-]+)*$')]
    [string]$Job,
    [ValidateSet('Status','Pause','Resume')]
    [string]$Action = 'Status'
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$logs = (Resolve-Path -LiteralPath (Join-Path $root 'Logs')).Path
$dir = (Resolve-Path -LiteralPath (Join-Path $logs $Job)).Path
if (-not $dir.StartsWith($logs + '\', [System.StringComparison]::OrdinalIgnoreCase)) {throw 'Expected a job in Logs'}
foreach ($file in @('assembly.json','pages.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $dir $file) -PathType Leaf)) {throw 'Uninitialized library'}
}
$stopFile = Join-Path $dir 'PAUSE'
$python = (Resolve-Path -LiteralPath (Join-Path $root 'engine\python\python.exe')).Path
$guard = [IO.File]::Open((Join-Path $dir 'launcher.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $escapedJob = [Regex]::Escape($Job)
    $pattern = 'tools[\\/]fusion_(donors|queue|library|shelf|finish|release|book)\.py"?\s+"?' + $escapedJob + '(?:"|\s|$)'
    $workers = @(Get-CimInstance -ClassName Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.ExecutablePath -eq $python -and ($_.CommandLine.Replace('\','/') -match $pattern)
    })
    $now = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    switch ($Action) {
        'Pause' {
            if (-not (Test-Path -LiteralPath $stopFile)) {
                New-Item -ItemType File -Path $stopFile -Value $now | Out-Null
            }
            Write-Output 'Pause requested. The current page will finish. No process was killed.'
        }
        'Resume' {
            if ($workers.Count) {throw 'Wait until all workers have finished this page before resuming.'}
            if (Test-Path -LiteralPath $stopFile) {
                Rename-Item -LiteralPath $stopFile -NewName ("paused-" + $now + ".txt")
            }
            $cmds = [ordered]@{
                'gpu' = "tools\fusion_queue.py $Job"
                'assemble' = "tools\fusion_library.py $Job assemble --watch"
                'reader' = "tools\fusion_shelf.py $Job --watch"
                'finish' = "tools\fusion_finish.py $Job --watch"
                'release' = "tools\fusion_book.py $Job --watch"
            }
            foreach ($stage in $cmds.Keys) {
                $stem = Join-Path $dir ($stage + '-' + $now)
                $proc = Start-Process -FilePath $python -WorkingDirectory $root -WindowStyle Hidden -PassThru -ArgumentList (
                    '-B -u -X utf8 ' + $cmds[$stage]
                ) -RedirectStandardOutput ($stem + '.log') -RedirectStandardError ($stem + '.err')
                Write-Output ("Started $stage, PID " + $proc.Id)
            }
        }
        'Status' {
            Write-Output ("Workers " + $workers.Count + ", pause requested " + (Test-Path -LiteralPath $stopFile))
            $progress = Join-Path $dir 'status.json'
            if (Test-Path -LiteralPath $progress) {Get-Content -Encoding utf8 -LiteralPath $progress}
            $edition = Join-Path $dir 'release.json'
            if (Test-Path -LiteralPath $edition) {
                Write-Output 'Final local checks'
                Get-Content -Encoding utf8 -LiteralPath $edition
            }
        }
    }
} finally {
    $guard.Dispose()
}
