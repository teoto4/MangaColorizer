# Windows x64. Explicit, optional, project-local installation. No PATH change.
$ErrorActionPreference = 'Stop'
$folder = Join-Path $PSScriptRoot 'engine\grok\bin'
$target = Join-Path $folder 'grok.exe'
$url = 'https://x.ai/cli/unified/agent-host-2.0.31-windows-x86_64.exe.gz'
$sha = '05e6f2b609831c107df3080af30abc94e72127b340158f7c35efe2a61218d872'

function Confirm-MangaGrokBuild([string]$Path) {
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $sha) {
        throw 'Unexpected Grok Build binary. Review the installed version or upstream release.'
    }
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    if ($signature.Status -ne 'Valid' -or $null -eq $signature.TimeStamperCertificate -or
        $signature.SignerCertificate.Subject -notmatch 'CN=X Corp\.' -or
        $signature.SignerCertificate.Subject -notmatch 'O=X Corp\.') {
        throw 'Missing or invalid X Corp. signature.'
    }
}

if (Test-Path -LiteralPath $target) {
    Confirm-MangaGrokBuild $target
    Write-Output 'Grok Build 2.0.31 verified. No changes.'
    return
}
[void][System.IO.Directory]::CreateDirectory($folder)
$temp = Join-Path $folder ([guid]::NewGuid().ToString('N'))
$source = "$temp.gz"
$staged = "$temp.exe"
try {
    curl.exe --fail --silent --show-error --location --proto '=https' --proto-redir '=https' --max-time 300 $url --output $source
    if ($LASTEXITCODE -ne 0) { throw 'Official download failed.' }
    $stream = [IO.File]::OpenRead($source)
    try {
        $gzip = [IO.Compression.GZipStream]::new($stream,[IO.Compression.CompressionMode]::Decompress)
        try {
            $output = [IO.File]::Open($staged,'CreateNew','Write')
            try { $gzip.CopyTo($output) } finally { $output.Dispose() }
        } finally { $gzip.Dispose() }
    } finally { $stream.Dispose() }
    Confirm-MangaGrokBuild $staged
    [IO.File]::Move($staged,$target)
    Write-Output 'Grok Build 2.0.31 installed. Launch Grok-Login.cmd to sign in.'
} finally {
    foreach ($file in @($source,$staged)) {
        if (Test-Path -LiteralPath $file -PathType Leaf) { Remove-Item -LiteralPath $file }
    }
}
