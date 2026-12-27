# Optional model pack for Context. Run after Restore.ps1. No installer or admin rights.
param([switch]$VerifyOnly, [switch]$Reader, [switch]$Hands, [switch]$CastJudge, [switch]$MossProbe, [switch]$MossSecond, [switch]$Portraits, [switch]$Traits, [switch]$Surfaces, [switch]$Figures, [switch]$Lettering, [switch]$Pose)
$ErrorActionPreference = 'Stop'
$pack = if ($Reader) { 'reader' } elseif ($Pose) { 'pose' } elseif ($Lettering) { 'lettering' } elseif ($Hands) { 'hands' } elseif ($CastJudge) { 'cast-judge' } elseif ($MossProbe -or $MossSecond) { 'moss-probe' } elseif ($Surfaces) { 'surfaces' } elseif ($Figures) { 'figures' } else { 'context' }
if (@(@($Reader, $Portraits, $Hands, $CastJudge, $MossProbe, $MossSecond, $Traits, $Surfaces, $Figures, $Lettering, $Pose) | Where-Object { $_.IsPresent }).Count -gt 1) { throw 'Choose a single pack' }
$file = if ($Reader) { 'reader-weights.json' } elseif ($Pose) { 'pose-weights.json' } elseif ($Lettering) { 'lettering-weights.json' } elseif ($Hands) { 'hand-weights.json' } elseif ($CastJudge) { 'cast-judge.json' } elseif ($MossSecond) { 'moss-second.json' } elseif ($Figures) { 'figure-weights.json' } elseif ($Surfaces) { 'surface-weights.json' } elseif ($Traits) { 'traits-weights.json' } elseif ($Portraits) { 'portrait-weights.json' } elseif ($MossProbe) { 'moss-probe.json' } else { 'context-weights.json' }
$root = Join-Path $PSScriptRoot "models/$pack"
if ($Reader) {
    $drive = [IO.Path]::GetPathRoot($PSScriptRoot)
    if ($drive -notmatch '^[A-Za-z]:\\$' -or
        [IO.DriveInfo]::new($drive).DriveType -notin @('Fixed', 'Removable')) {
        throw 'Reader requires a local disk'
    }
    for ($parent = [IO.Directory]::GetParent($PSScriptRoot); $parent; $parent = $parent.Parent) {
        if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected reader redirect' }
    }
    $specFile = Join-Path $PSScriptRoot "Config/$file"
    foreach ($entry in @($PSScriptRoot, (Join-Path $PSScriptRoot 'Config'), $specFile, (Join-Path $PSScriptRoot 'models'), $root)) {
        if ((Test-Path -LiteralPath $entry) -and ((Get-Item -Force -LiteralPath $entry).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'Unexpected reader redirect'
        }
    }
    if (Test-Path -LiteralPath $root) {
        $allowed = @('inference.onnx', 'inference.yml')
        if (-not $VerifyOnly) { $allowed += @('inference.onnx.partial', 'inference.yml.partial') }
        foreach ($existing in Get-ChildItem -LiteralPath $root -Force) {
            if ($existing.PSIsContainer -or $existing.Name -cnotin $allowed -or $existing.LinkType -or
                ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw 'Unexpected reader content'
            }
        }
    }
    # Keep the optional data pack pinned even if a manifest in the checkout was replaced.
    $specInfo = Get-Item -Force -LiteralPath $specFile
    if ($specInfo.PSIsContainer -or $specInfo.LinkType -or $specInfo.Length -gt 4096) { throw 'Unexpected reader manifest' }
    $raw = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($specFile)).Replace("`r`n", "`n")
    $hash = [Security.Cryptography.SHA256]::Create()
    try {
        $digest = [BitConverter]::ToString($hash.ComputeHash([Text.Encoding]::UTF8.GetBytes($raw))).Replace('-', '')
    } finally { $hash.Dispose() }
    if ($digest -ne 'ca252a8c1cb082327d114cef27bfd98155a220dc563d9a6925123479736bf9b1') {
        throw 'Reader manifest changed'
    }
}
$spec = if ($Reader) { $raw | ConvertFrom-Json } else {
    Get-Content -LiteralPath (Join-Path $PSScriptRoot "Config/$file") -Raw | ConvertFrom-Json
}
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
    if ($Reader) {
        foreach ($candidate in @($path, "$path.partial")) {
            if (Test-Path -LiteralPath $candidate) {
                $part = Get-Item -Force -LiteralPath $candidate
                if ($part.PSIsContainer -or $part.LinkType -or ($part.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    throw 'Unexpected reader file'
                }
            }
        }
    }
    if (Test-Path -LiteralPath $path) {
        if (-not (Test-ContextWeightsFile $path $item)) { throw "File differs, preserved: $path" }
        Write-Output "Verified $path"
        continue
    }
    if ($VerifyOnly) { throw "Missing $path" }
    $tmp = "$path.partial"
    Write-Output "Fetching $($item.name)"
    if ($Reader) {
        $curl = Join-Path ([Environment]::SystemDirectory) 'curl.exe'
        & $curl --disable --fail --location --proto '=https' --proto-redir '=https' --retry 3 --continue-at - --output $tmp $item.url
    } else {
        & curl.exe --fail --location --proto '=https' --retry 3 --continue-at - --output $tmp $item.url
    }
    if ($LASTEXITCODE -ne 0) { throw "Download stopped, re-run to continue: $tmp" }
    if (-not (Test-ContextWeightsFile $tmp $item)) { throw "Bad checksum: $tmp" }
    [IO.File]::Move($tmp, $path)
}
if ($Reader) {
    $verified = @(Get-ChildItem -LiteralPath $root -Force)
    if ($verified.Count -ne 2) { throw 'Unexpected reader content after verification' }
}
Write-Output "Verified pack $pack."
