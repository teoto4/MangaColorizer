# Optional model pack for Context. Run after Restore.ps1. No installer or admin rights.
param([switch]$VerifyOnly, [switch]$MossProbe, [switch]$Portraits, [switch]$Traits)
$ErrorActionPreference = 'Stop'
$pack = if ($MossProbe) { 'moss-probe' } else { 'context' }
if (($Portraits -and $MossProbe) -or ($Traits -and ($Portraits -or $MossProbe))) { throw 'Choose a single pack' }
$file = if ($Traits) { 'traits-weights.json' } elseif ($Portraits) { 'portrait-weights.json' } elseif ($MossProbe) { 'moss-probe.json' } else { 'context-weights.json' }
$root = Join-Path $PSScriptRoot "models/$pack"
$spec = Get-Content -LiteralPath (Join-Path $PSScriptRoot "Config/$file") -Raw | ConvertFrom-Json
$files = @($spec.PSObject.Properties | ForEach-Object { $_.Value })
if (-not $VerifyOnly) { [void][IO.Directory]::CreateDirectory($root) }
function Test-ContextWeightsFile($path, $entry) {
    return ((Get-Item -LiteralPath $path).Length -eq $entry.bytes -and
          (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -eq $entry.sha256)
}
foreach ($item in $files) {
    if ($item.name -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]+$' -or
        $item.sha256 -notmatch '^[0-9a-f]{64}$' -or
        $item.url -notmatch '^https://huggingface\.co/[^/]+/[^/]+/resolve/[a-f0-9]{40}/') {
        throw 'Invalid model manifest'
    }
    $path = Join-Path $root $item.name
    if (Test-Path -LiteralPath $path) {
        if (-not (Test-ContextWeightsFile $path $item)) { throw "File differs, preserved: $path" }
        Write-Output "Verified $($item.name)"
        continue
    }
    if ($VerifyOnly) { throw "Missing $path" }
    $tmp = "$path.partial"
    Write-Output "Fetching $($item.name)"
    & curl.exe --fail --location --proto '=https' --retry 3 --continue-at - --output $tmp $item.url
    if ($LASTEXITCODE -ne 0) { throw "Download stopped, re-run to continue: $tmp" }
    if (-not (Test-ContextWeightsFile $tmp $item)) { throw "Bad checksum: $tmp" }
    [IO.File]::Move($tmp, $path)
}
Write-Output "Verified pack $pack."
