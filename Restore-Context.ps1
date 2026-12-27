# Optional model pack for Context. Run after Restore.ps1. No installer or admin rights.
param([switch]$VerifyOnly, [switch]$Hands, [switch]$CastJudge, [switch]$MossProbe, [switch]$MossSecond, [switch]$Portraits, [switch]$Traits, [switch]$Surfaces, [switch]$Figures, [switch]$Lettering, [switch]$Pose)
$ErrorActionPreference = 'Stop'
$pack = if ($Pose) { 'pose' } elseif ($Lettering) { 'lettering' } elseif ($Hands) { 'hands' } elseif ($CastJudge) { 'cast-judge' } elseif ($MossProbe -or $MossSecond) { 'moss-probe' } elseif ($Surfaces) { 'surfaces' } elseif ($Figures) { 'figures' } else { 'context' }
if (@(@($Portraits, $Hands, $CastJudge, $MossProbe, $MossSecond, $Traits, $Surfaces, $Figures, $Lettering, $Pose) | Where-Object { $_.IsPresent }).Count -gt 1) { throw 'Choose a single pack' }
$file = if ($Pose) { 'pose-weights.json' } elseif ($Lettering) { 'lettering-weights.json' } elseif ($Hands) { 'hand-weights.json' } elseif ($CastJudge) { 'cast-judge.json' } elseif ($MossSecond) { 'moss-second.json' } elseif ($Figures) { 'figure-weights.json' } elseif ($Surfaces) { 'surface-weights.json' } elseif ($Traits) { 'traits-weights.json' } elseif ($Portraits) { 'portrait-weights.json' } elseif ($MossProbe) { 'moss-probe.json' } else { 'context-weights.json' }
$root = Join-Path $PSScriptRoot "models/$pack"
$spec = Get-Content -LiteralPath (Join-Path $PSScriptRoot "Config/$file") -Raw | ConvertFrom-Json
$files = @($spec.PSObject.Properties | ForEach-Object { $_.Value })
if (-not $VerifyOnly) { [void][IO.Directory]::CreateDirectory($root) }
function Test-ContextWeightsFile($path, $entry) {
    return ((Get-Item -LiteralPath $path).Length -eq $entry.bytes -and
          (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -eq $entry.sha256)
}
foreach ($item in $files) {
    $invalidUrl = if ($Lettering) {
        $item.url -cnotmatch '^https://raw\.githubusercontent\.com/letmutex/bubble-pop/[0-9a-f]{40}/(?:web-demo/assets/model\.onnx|LICENSE)$'
    } else {
        $item.url -notmatch '^https://huggingface\.co/[^/]+/[^/]+/resolve/[a-f0-9]{40}/'
    }
    if ($item.name -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]+$' -or
        $item.sha256 -notmatch '^[0-9a-f]{64}$' -or
        $invalidUrl) {
        throw 'Invalid model manifest'
    }
    $folder = $root
    if ($Surfaces) {
        if ($item.folder -cnotin @('reg', 'small', 'base') -or
            $item.name -cnotin @('model.safetensors', 'config.json')) { throw 'Invalid surfaces pack' }
        $folder = Join-Path $root $item.folder
        if (-not $VerifyOnly) { [void][IO.Directory]::CreateDirectory($folder) }
    }
    $path = Join-Path $folder $item.name
    if (Test-Path -LiteralPath $path) {
        if (-not (Test-ContextWeightsFile $path $item)) { throw "File differs, preserved: $path" }
        Write-Output "Verified $path"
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
